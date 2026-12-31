# -*- coding: utf-8 -*-
"""
凍結第一階段、補訓練 KAPS 第二階段元件（R3 的補充實驗，不是原版 KAPS）。
規則見 07_補充計畫檔案/PLAN_KAPS補訓練.md 第 3、8 節。VM 版：加入 Bloom 條件，baseline 的做法不變。

  T0  都不訓練（原狀），重跑原本的第二階段
  T1  訓練 item_embed、problem_feature、hierarchical_cnn、ka_predictor、ps_predictor
  T2  只訓練 hierarchical_cnn、ka_predictor、ps_predictor

本程式只計算第一階段與 T0 的測試分數。T1、T2 只存每題預測值，
分數由 compare.py 在全部跑完後才計算（PLAN 4.3、8）。

用法：python train_stage2.py --runs eedi:baseline:100:42 --out 資料夾
已完成的會跳過（看 meta.json）。
"""
import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'original_frozen'))   # 只匯入原程式的唯讀複本

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score

import config as cfg
from models.base import KTDataset, create_model
from utils.bloom_utils import load_bloom_labels, merge_bloom_labels
from utils.data_utils import (build_full_qmatrix, build_xes_qmatrix, load_eedi_data,
                              load_xes_data, mask_qmatrix, prepare_data)

SPECS = {'eedi': (948, 1000), 'xes3g5m': (7652, 8000)}      # 題數、fallback_offset
STAGE2 = ['item_embed', 'problem_feature', 'hierarchical_cnn', 'ka_predictor', 'ps_predictor']
TRAINED = {'T0': [], 'T1': STAGE2, 'T2': STAGE2[2:]}
# 與 original_frozen/training/trainer.py 的 fit_kaps_stage2 相同（test_stage2.py 會驗證）
XGB = dict(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
           colsample_bytree=0.8, eval_metric='auc', n_jobs=-1)


# ── 路徑：先找打包後的位置，再找本機專案 ─────────────────────────────
def first(*paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(' / '.join(map(str, paths)))


def find_ckpt(ds, phase, pct, seed):
    sub = Path('dkvmn_kaps') / f'{ds}_{phase}_{pct}pct' / f'seed_{seed}' / 'best_model.pth'
    r = HERE.parent / 'experiment_result'
    return first(HERE / 'ckpt' / sub, r / 'checkpoints_vm1' / sub,
                 r / 'checkpoints_vm2_xes_reflective' / 'checkpoints' / sub,
                 r / 'checkpoints_vm3_eedi_bloom' / 'checkpoints' / sub)


def load_labels(ds, phase):
    """baseline 回傳 None。"""
    if phase == 'baseline':
        return None
    name = 'bloom_labels' if ds == 'eedi' else 'bloom_labels_xes'
    return load_bloom_labels(phase, first(HERE / 'data' / name,
                                          HERE.parent.parent / '04_資料集與Q-Matrix' / name))


def load_splits(ds):
    if ds == 'eedi':
        d = first(HERE / 'data' / 'eedi', HERE.parent / 'data' / 'data')
        m = d / 'metadata'
        return (load_eedi_data(d / 'train_data' / 'train_task_3_4.csv',
                               m / 'answer_metadata_task_3_4.csv'),
                build_full_qmatrix(m / 'question_metadata_task_3_4.csv',
                                   m / 'subject_metadata.csv'))
    d = first(HERE / 'data' / 'xes', HERE.parent.parent / '04_資料集與Q-Matrix')
    m = d / 'XES3G5M' / 'XES3G5M' / 'metadata'
    return (load_xes_data(d / 'XES3G5M_processed'),
            build_xes_qmatrix(m / 'questions.json', m / 'kc_routes_map.json'))


def train_cfg(ds):
    tc = dict(cfg.TRAIN_CONFIG)
    tc.update(cfg.DATASETS[ds].get('train_config_override', {}))
    return tc


# ── 資料與第一階段快取 ───────────────────────────────────────────────
def make_datasets(splits, full_q, pct, seed, fb, max_len, labels=None):
    """與 run_all_hyperstack.run_grid 相同：冷啟動 train／val／test，加暖啟動 test。"""
    if labels is not None:
        splits = [merge_bloom_labels(d.copy(), labels) for d in splits]
    q = mask_qmatrix(full_q, pct, seed=seed)
    tr, vl, te = (prepare_data(d, q, fallback_offset=fb) for d in splits)
    warm = pd.concat([tr.assign(_eval=0), vl.assign(_eval=0), te.assign(_eval=1)],
                     ignore_index=True)
    return {k: KTDataset(d, max_seq_len=max_len, use_bloom=labels is not None)
            for k, d in dict(train=tr, val=vl, cold=te, warm=warm).items()}


@torch.no_grad()
def cache_stage1(model, dataset, batch_size, device):
    """第一階段輸出。順序固定（不打亂），三個版本共用。"""
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    out = {k: [] for k in ('ks', 'p1', 'item_ids', 'bloom_levels', 'corrects', 'mask', 'eval_mask')}
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        p1, extra = model(batch)
        out['ks'].append(extra['knowledge_states'])
        out['p1'].append(p1)
        for k in ('item_ids', 'bloom_levels', 'corrects', 'mask', 'eval_mask'):
            out[k].append(batch[k])
    return {k: torch.cat(v) for k, v in out.items()}


def stage2_forward(model, ks, items, blooms, mask):
    """與原 forward() 的第二階段部分相同。bloom_embed 屬於第一階段，凍結。"""
    cnn = model.hierarchical_cnn(ks)
    ka = model.ka_predictor(cnn).squeeze(-1) * mask
    ps = model.ps_predictor(cnn).squeeze(-1) * mask
    x = model.item_embed(items)
    if model.use_bloom:
        x = torch.cat([x, model.bloom_embed(blooms)], -1)
    pf = model.problem_feature(x)
    return pf, ka, ps


def head_logits(model, head, c, i):
    ks = c['ks'][i]
    pf, ka, ps = stage2_forward(model, ks, c['item_ids'][i], c['bloom_levels'][i], c['mask'][i])
    return head(torch.cat([ks, pf, ka.unsqueeze(-1), ps.unsqueeze(-1)], -1)).squeeze(-1)


# ── 補訓練 ───────────────────────────────────────────────────────────
def sha_state(model, names, invert=False):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        if (k.split('.')[0] in names) != invert:
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train_stage2(base, variant, train, val, tc, seed, max_epochs=None):
    """只收訓練集與驗證集，看不到測試集。回傳（最佳模型, 紀錄, 檢查）。"""
    model = copy.deepcopy(base)
    names = TRAINED[variant]
    device = next(model.parameters()).device
    for k, p in model.named_parameters():
        p.requires_grad_(k.split('.')[0] in names)
    before = {n: sha_state(model, [n]) for n in STAGE2}
    frozen_before = sha_state(model, names, invert=True)

    torch.manual_seed(seed)
    head = nn.Linear(model.hidden_dim * 2 + 2, 1).to(device)     # 暫時的輸出層，用完丟掉
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.Adam(params, lr=tc['lr'], weight_decay=tc['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc['num_epochs'], eta_min=1e-5)
    order = torch.Generator().manual_seed(seed)
    bs, n = tc['batch_size'], len(train['ks'])
    vm = val['mask'] == 1
    vy = val['corrects'][vm].cpu().numpy()

    best, best_state, wait, hist, grads = 0.0, None, 0, [], {}
    for epoch in range(max_epochs or tc['num_epochs']):
        t0 = time.time()
        model.eval()
        for name in names:                        # 凍結的部分不開 dropout
            getattr(model, name).train()
        total, nb = 0.0, 0
        for idx in torch.randperm(n, generator=order).split(bs):
            idx = idx.to(device)
            m = train['mask'][idx]
            z = head_logits(model, head, train, idx)
            loss = nn.functional.binary_cross_entropy_with_logits(
                z, train['corrects'][idx].float(), reduction='none')
            loss = (loss * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            if not grads:
                grads = {f'{nm}.{k}': (0.0 if p.grad is None else float(p.grad.abs().sum()))
                         for nm in names for k, p in getattr(model, nm).named_parameters()}
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            total += loss.item()
            nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = torch.cat([head_logits(model, head, val, slice(i, i + bs))
                            for i in range(0, len(val['ks']), bs)])
        auc = float(roc_auc_score(vy, vp[vm].cpu().numpy()))
        hist.append(dict(epoch=epoch + 1, train_loss=total / nb, val_auc=auc, sec=time.time() - t0))
        print(f'    {variant} epoch {epoch+1:3d} loss {total/nb:.4f} val {auc:.4f} '
              f'{hist[-1]["sec"]:.1f}s' + (' *' if auc > best else ''), flush=True)
        if auc > best:
            best, wait = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= tc['patience']:
                break

    model.load_state_dict(best_state)
    model.eval()
    changed = {n: sha_state(model, [n]) != before[n] for n in STAGE2}
    checks = dict(
        all_grads_nonzero=all(g > 0 for g in grads.values()),
        only_intended_changed=all(changed[n] == (n in names) for n in STAGE2),
        frozen_unchanged=sha_state(model, names, invert=True) == frozen_before,
        no_leak=leak_free(model))
    return model, dict(history=hist, best_epoch=int(np.argmax([h['val_auc'] for h in hist])) + 1,
                       first_batch_grad_abs_sum=grads), checks


@torch.no_grad()
def leak_free(model, k=30, L=60, B=4):
    """改第 k 題的答案與之後的一切，第 k 題（含）以前的 XGBoost 輸入必須完全相同。"""
    model = copy.deepcopy(model).cpu().eval()     # 用 CPU：GPU 卷積可能有浮點誤差，會誤報
    dev, g = torch.device('cpu'), torch.Generator().manual_seed(0)
    rnd = lambda hi: torch.randint(0, hi, (B, L), generator=g).to(dev)
    a = dict(item_ids=rnd(model.num_items), skill_ids=rnd(500), corrects=rnd(2),
             bloom_levels=rnd(7) + 1 if model.use_bloom else torch.zeros(B, L, dtype=torch.long),
             mask=torch.ones(B, L, device=dev))
    b = {n: v.clone() for n, v in a.items()}
    b['corrects'][:, k] = 1 - b['corrects'][:, k]
    b['item_ids'][:, k + 1:] = (b['item_ids'][:, k + 1:] + 1) % model.num_items
    b['skill_ids'][:, k + 1:] += 1
    if model.use_bloom:
        b['bloom_levels'][:, k + 1:] = b['bloom_levels'][:, k + 1:] % 7 + 1
    b['corrects'][:, k + 1:] = 1 - b['corrects'][:, k + 1:]

    def feats(batch):
        p, e = model(batch)                       # 用原版 forward 檢查
        return torch.cat([e['knowledge_states'], e['problem_features'], e['ka_score'][..., None],
                          e['ps_score'][..., None], p[..., None]], -1)
    fa, fb = feats(a), feats(b)
    return bool(torch.equal(fa[:, :k + 1], fb[:, :k + 1]) and not torch.equal(fa[:, k + 1:], fb[:, k + 1:]))


# ── 第三步：與原本相同的 260 個特徵與 XGBoost ────────────────────────
@torch.no_grad()
def features(model, c, batch_size, use_eval_mask=False):
    """特徵順序同 _extract_kaps_features：ks, pf, ka, ps, p1, bloom（baseline 全為 0）。"""
    model.eval()
    xs = []
    for i in range(0, len(c['ks']), batch_size):
        ks, items, blooms, mask, p1 = (c[k][i:i + batch_size]
                                       for k in ('ks', 'item_ids', 'bloom_levels', 'mask', 'p1'))
        sel = mask == 1
        if use_eval_mask:
            sel &= c['eval_mask'][i:i + batch_size] == 1
        pf, ka, ps = stage2_forward(model, ks, items, blooms, mask)
        xs.append(torch.cat([ks[sel], pf[sel], ka[sel][:, None], ps[sel][:, None], p1[sel][:, None],
                             blooms[sel].float()[:, None]], -1).cpu().numpy())
    return np.concatenate(xs)


def picked(c, key, use_eval_mask=False):
    sel = c['mask'] == 1
    if use_eval_mask:
        sel = sel & (c['eval_mask'] == 1)
    return c[key][sel].cpu().numpy()


def xgb_predict(model, cache, batch_size, seed):
    from xgboost import XGBClassifier
    clf = XGBClassifier(random_state=seed, **XGB)
    clf.fit(features(model, cache['train'], batch_size), picked(cache['train'], 'corrects'))
    return {k: clf.predict_proba(features(model, cache[k], batch_size, k == 'warm'))[:, 1]
            for k in ('warm', 'cold')}


def metrics(y, p):
    return dict(auc=float(roc_auc_score(y, p)),
                accuracy=float(accuracy_score(y, (p > 0.5).astype(int))),
                rmse=float(np.sqrt(mean_squared_error(y, p))))


def load_model(ds, phase, pct, seed, device, path=None):
    """回傳（模型, 原始 checkpoint 的 SHA-256）。打包檔只含權重，SHA 由 pack_vm.py 記下。"""
    path = path or find_ckpt(ds, phase, pct, seed)
    ck = torch.load(path, map_location=device, weights_only=False)
    n, fb = SPECS[ds]
    model = create_model('dkvmn_kaps', n, fb + n, cfg.MODEL_CONFIGS['dkvmn_kaps'].copy(),
                         use_bloom=phase != 'baseline').to(device)
    model.load_state_dict(ck['model_state_dict'])
    return model, ck.get('source_sha256') or hashlib.sha256(path.read_bytes()).hexdigest()


# ── 單一 checkpoint ──────────────────────────────────────────────────
def run_one(ds, phase, pct, seed, splits, full_q, out, device, tiny=False, max_epochs=None, retrained=None):
    """retrained：重新訓練的（權重檔, 訓練資訊）；原本就有權重的為 None。"""
    rd = out / f'{ds}_{phase}_{pct}pct' / f'seed_{seed}'
    if (rd / 'meta.json').exists():
        print(f'跳過（已完成）：{rd}', flush=True)
        return
    rd.mkdir(parents=True, exist_ok=True)
    print(f'== {ds} {phase} {pct}% seed {seed}', flush=True)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start, sec = time.time(), {}

    def lap(name, t=[start]):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        sec[name] = round(time.time() - t[0], 1)
        t[0] = time.time()

    tc = train_cfg(ds)
    fb = SPECS[ds][1]
    base, ck_sha = load_model(ds, phase, pct, seed, device, retrained and retrained[0])
    sets = make_datasets(splits, full_q, pct, seed, fb, tc['max_seq_len'], load_labels(ds, phase))
    bs = tc['batch_size']
    cache = {k: cache_stage1(base, d, bs, device) for k, d in sets.items()}
    lap('cache')

    preds = {}
    for k in ('warm', 'cold'):
        preds[f'y_{k}'] = picked(cache[k], 'corrects', k == 'warm').astype(np.int8)
        preds[f'item_{k}'] = picked(cache[k], 'item_ids', k == 'warm').astype(np.int16)
        preds[f'S1_{k}'] = picked(cache[k], 'p1', k == 'warm')
    checks, logs = {}, {}
    for v in ('T0', 'T1', 'T2'):
        model = base
        if v != 'T0':
            model, logs[v], checks[v] = train_stage2(base, v, cache['train'], cache['val'], tc, seed,
                                                     max_epochs)
            torch.save({k: t.cpu() for k, t in model.state_dict().items()
                        if k.split('.')[0] in STAGE2}, rd / f'{v}_stage2.pth')
            lap(f'{v}_train')
        for k, p in xgb_predict(model, cache, bs, seed).items():
            preds[f'{v}_{k}'] = p
        lap(f'{v}_xgb')
    np.savez_compressed(rd / 'predictions.npz', **preds)
    if retrained:                                                # 重新訓練的第一階段也留一份
        torch.save({'model_state_dict': {k: t.cpu() for k, t in base.state_dict().items()}},
                   rd / 'stage1_retrained.pth')
    lap('save')

    import sklearn
    import xgboost
    meta = dict(
        dataset=ds, phase=phase, completeness=pct, seed=seed, tiny=tiny, max_epochs=max_epochs,
        checkpoint_sha256=ck_sha, retrained=retrained[1] if retrained else None,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        split_sizes=[len(d) for d in splits],
        test_metrics={v: {k: metrics(preds[f'y_{k}'], preds[f'{v}_{k}']) for k in ('warm', 'cold')}
                      for v in ('S1', 'T0')},                    # T1、T2 不在這裡計分
        checks=checks, training=logs, seconds=sec, total_seconds=round(time.time() - start, 1),
        config={k: tc[k] for k in ('batch_size', 'max_seq_len', 'num_epochs', 'patience', 'lr',
                                   'weight_decay')},
        env=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                 xgboost=xgboost.__version__, sklearn=sklearn.__version__, cpus=os.cpu_count(),
                 device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                 peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)
                 if device.type == 'cuda' else None))
    tmp = rd / 'meta.json.tmp'                                   # 最後才寫，當完成標記
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    tmp.replace(rd / 'meta.json')
    print(f'完成 {meta["total_seconds"]/60:.1f} 分 {sec}', flush=True)


def load_dataset(ds, tiny_users=None):
    splits, q = load_splits(ds)
    if tiny_users:
        keep = np.sort(splits[0]['user_id'].unique())[:tiny_users]
        splits = tuple(d[d['user_id'].isin(keep)].reset_index(drop=True) for d in splits)
    return splits, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True, help='例如 eedi:baseline:100:42，逗號分隔')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tiny-users', type=int, help='只供測試流程：只取前 N 位學生')
    ap.add_argument('--tiny-epochs', type=int, help='只供測試流程')
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaded = {}
    for run in a.runs.split(','):
        ds, phase, pct, seed = run.split(':')
        if ds not in loaded:
            loaded = {ds: load_dataset(ds, a.tiny_users)}
        run_one(ds, phase, int(pct), int(seed), *loaded[ds], a.out, device,
                bool(a.tiny_users or a.tiny_epochs), a.tiny_epochs)


if __name__ == '__main__':
    main()
