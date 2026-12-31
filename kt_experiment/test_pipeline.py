# -*- coding: utf-8 -*-
"""
test_pipeline.py — 跑正式實驗前的煙霧測試（v3）
==================================================
用法（在 kt_experiment/ 目錄下）：
    python test_pipeline.py            # 全部測試（需要 torch）
    python test_pipeline.py --fast     # 跳過小型訓練，只做語法/資料/洩漏檢查

檢查項目：
  0. 全專案 py_compile 語法檢查
  1. 資料層：真時間切分（A3）、skill offset 不相撞（A2）、巢狀遮蔽（B10）
  2. 模型層：5 個模型 forward 形狀正確
  3. 無洩漏檢查（A1 核心）：改動 corrects[t] 不得影響 preds[<=t]
  4. 視窗化 dataset（B7）：長序列切段後互動總數不變
  5. 小型訓練：每個模型 2 epochs 跑通（含 KAPS Stage 2）
全部通過才開始燒 GPU 時數。
"""

import argparse
import py_compile
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def step0_syntax():
    print("=" * 60)
    print("Step 0: 語法檢查")
    files = list(HERE.rglob("*.py"))
    files += list((HERE.parent / "annotation_pipeline").glob("*.py"))
    bad = []
    for f in files:
        if "__pycache__" in str(f):
            continue
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError as e:
            bad.append((f, e))
    for f, e in bad:
        print(f"  ❌ {f}: {e}")
    assert not bad, "syntax errors found"
    print(f"  ✅ {len(files)} files OK")


def step1_data(cfg):
    print("=" * 60)
    print("Step 1: 資料層")
    from utils.data_utils import (load_eedi_data, build_full_qmatrix,
                                  mask_qmatrix, prepare_data, FALLBACK_OFFSET)

    tr, vl, te = load_eedi_data(cfg.TRAIN_FILE, cfg.ANSWER_META_FILE)

    # [A3] 每位學生 train < val <= test 的時間順序
    for uid in tr['user_id'].drop_duplicates().head(10):
        a = tr[tr.user_id == uid]['timestamp'].max()
        b = vl[vl.user_id == uid]['timestamp'].min() if (vl.user_id == uid).any() else 1e18
        c = te[te.user_id == uid]['timestamp'].min() if (te.user_id == uid).any() else 1e18
        assert a < b <= c, f"chronological split broken for user {uid}"
    print("  ✅ [A3] 時間切分順序正確")

    full = build_full_qmatrix(cfg.QMATRIX_FILE, cfg.SUBJECT_META_FILE)
    assert max(full.values()) < FALLBACK_OFFSET
    print(f"  ✅ [B9] full Q-matrix: {len(full)} items, {len(set(full.values()))} skills")

    m25 = set(mask_qmatrix(full, 25, seed=42))
    m50 = set(mask_qmatrix(full, 50, seed=42))
    m75 = set(mask_qmatrix(full, 75, seed=42))
    assert m25 < m50 < m75, "masking not nested"
    assert set(mask_qmatrix(full, 50, seed=123)) != m50, "masks identical across seeds"
    print("  ✅ [B10] 巢狀遮蔽 + 跨 seed 變化")

    q50 = mask_qmatrix(full, 50, seed=42)
    sample = prepare_data(tr.head(50000), q50)
    masked   = sample[~sample.item_id.isin(q50)]
    unmasked = sample[sample.item_id.isin(q50)]
    assert (masked.skill_id >= FALLBACK_OFFSET).all()
    assert (unmasked.skill_id < FALLBACK_OFFSET).all()
    print("  ✅ [A2] skill 空間無相撞")
    return tr, vl, te, full


def _tiny_batch(num_items, num_skills, B=4, L=16, seed=0):
    import torch
    g = torch.Generator().manual_seed(seed)
    batch = {
        'item_ids'    : torch.randint(0, num_items, (B, L), generator=g),
        'skill_ids'   : torch.randint(0, num_skills, (B, L), generator=g),
        'bloom_levels': torch.randint(1, 8, (B, L), generator=g),  # 1..6 + 7=UNKNOWN
        'corrects'    : torch.randint(0, 2, (B, L), generator=g),
        'mask'        : torch.ones(B, L),
        'seq_len'     : torch.full((B,), L),
    }
    return batch


def step2_forward_shapes(cfg):
    print("=" * 60)
    print("Step 2: 模型 forward 形狀")
    import torch
    from models.base import create_model

    NUM_ITEMS, NUM_SKILLS = 948, 1000 + 948
    for name in cfg.MODELS:
        for use_bloom in (False, True):
            model = create_model(name, NUM_ITEMS, NUM_SKILLS,
                                 cfg.MODEL_CONFIGS[name].copy(), use_bloom=use_bloom)
            model.eval()
            batch = _tiny_batch(NUM_ITEMS, NUM_SKILLS)
            with torch.no_grad():
                out = model(batch)
            preds = out[0] if isinstance(out, tuple) else out
            assert preds.shape == (4, 16), f"{name} shape {preds.shape}"
            assert ((preds >= 0) & (preds <= 1)).all(), f"{name} preds not in [0,1]"
        print(f"  ✅ {name} (baseline + bloom)")


def step3_no_leakage(cfg):
    print("=" * 60)
    print("Step 3: [A1] 無洩漏檢查 — 改 corrects[t] 不得影響 preds[<=t]")
    import torch
    from models.base import create_model

    NUM_ITEMS, NUM_SKILLS = 948, 1000 + 948
    t_flip = 7   # 翻轉這個位置的答對與否
    for name in cfg.MODELS:
        model = create_model(name, NUM_ITEMS, NUM_SKILLS,
                             cfg.MODEL_CONFIGS[name].copy(), use_bloom=True)
        model.eval()
        b1 = _tiny_batch(NUM_ITEMS, NUM_SKILLS, seed=1)
        b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b1.items()}
        b2['corrects'][:, t_flip] = 1 - b2['corrects'][:, t_flip]

        with torch.no_grad():
            p1 = model(b1); p1 = p1[0] if isinstance(p1, tuple) else p1
            p2 = model(b2); p2 = p2[0] if isinstance(p2, tuple) else p2

        diff = (p1 - p2).abs()
        assert torch.allclose(diff[:, :t_flip + 1], torch.zeros_like(diff[:, :t_flip + 1]),
                              atol=1e-6), \
            f"{name}: preds[<= {t_flip}] changed when corrects[{t_flip}] flipped → LEAKAGE"
        assert diff[:, t_flip + 1:].sum() > 0, \
            f"{name}: future preds unaffected — history not used?"
        print(f"  ✅ {name} 無洩漏（且歷史有被使用）")


def step4_windowing():
    print("=" * 60)
    print("Step 4: [B7] 視窗化 dataset")
    import pandas as pd
    from models.base import KTDataset

    df = pd.DataFrame({
        'user_id'  : [1] * 450 + [2] * 30,
        'item_id'  : list(range(450)) + list(range(30)),
        'skill_id' : [5] * 480,
        'correct'  : [1, 0] * 240,
        'timestamp': list(range(450)) + list(range(30)),
        'bloom_level': [3] * 480,
    })
    ds = KTDataset(df, max_seq_len=200, use_bloom=True)
    # user1: 450 → 3 段(200/200/50)；user2: 30 → 1 段
    assert len(ds) == 4, f"expected 4 segments, got {len(ds)}"
    total = sum(ds[i]['mask'].sum().item() for i in range(len(ds)))
    assert total == 480, f"interactions lost: {total} != 480"
    print("  ✅ 切段正確、互動無遺漏")


def step5_tiny_training(cfg, tr, vl, te, full):
    print("=" * 60)
    print("Step 5: 小型訓練（每模型 2 epochs，資料取 200 名學生）")
    import tempfile
    import numpy as np, torch
    from utils.data_utils import mask_qmatrix, prepare_data
    from models.base import get_dataloaders, create_model
    from training.trainer import KTTrainer

    users = tr['user_id'].drop_duplicates().head(200)
    trs = prepare_data(tr[tr.user_id.isin(users)], mask_qmatrix(full, 50, 42))
    vls = prepare_data(vl[vl.user_id.isin(users)], mask_qmatrix(full, 50, 42))
    tes = prepare_data(te[te.user_id.isin(users)], mask_qmatrix(full, 50, 42))
    trs['bloom_level'] = 3; vls['bloom_level'] = 3; tes['bloom_level'] = 3

    NUM_ITEMS  = 948
    NUM_SKILLS = 1000 + 948

    with tempfile.TemporaryDirectory() as td:
        config = dict(cfg.TRAIN_CONFIG)
        config.update({'num_epochs': 2, 'patience': 5, 'checkpoint_dir': td})

        tl, vlo, tel = get_dataloaders(trs, vls, tes, batch_size=16,
                                       max_seq_len=100, use_bloom=True,
                                       num_workers=0)
        # 子集評分測試：拿一半的 item 當「有標籤」集合
        fake_labeled = set(range(0, NUM_ITEMS, 2))

        for name in cfg.MODELS:
            torch.manual_seed(0); np.random.seed(0)
            model   = create_model(name, NUM_ITEMS, NUM_SKILLS,
                                   cfg.MODEL_CONFIGS[name].copy(), use_bloom=True)
            trainer = KTTrainer(model, name, 'smoke', 50, 0, config)
            metrics = trainer.fit(tl, vlo, tel, labeled_items=fake_labeled)
            assert 0.0 < metrics['auc'] < 1.0
            assert 'auc_labeled' in metrics, f"{name}: labeled-subset metrics missing"
            print(f"  ✅ {name}: AUC {metrics['auc']:.4f} | "
                  f"labeled-subset AUC {metrics['auc_labeled']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip tiny training")
    args = ap.parse_args()

    import config as cfg

    step0_syntax()
    tr, vl, te, full = step1_data(cfg)
    step2_forward_shapes(cfg)
    step3_no_leakage(cfg)
    step4_windowing()
    if not args.fast:
        step5_tiny_training(cfg, tr, vl, te, full)

    print("=" * 60)
    print("🎉 ALL SMOKE TESTS PASSED — 可以開始正式實驗")
