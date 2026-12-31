# -*- coding: utf-8 -*-
"""
run_ablation.py — item_embed 消融實驗（獨立腳本，不改任何現有代碼）
=====================================================================

目的（論文 Q1 機制驗證）：
  AKT / GIKT / LPKT 之所以對 Q-matrix completeness「看似不敏感」，是因為它們
  用了 item_embed（題目身分後門）。本實驗把 item_embed 歸零並凍結
  （no_item_embed=True），證明「關掉 item 後門後，這些模型也會隨 completeness
  崩壞」→ 完整度效應真的來自 skill 通道，而非模型較穩健。

作法（完全獨立、零侵入）：
  - import KT3 的模型與資料工具（唯讀），不修改 base.py / run_all_hyperstack.py。
  - 建好模型後、建 optimizer 前，從外部 model.item_embed.weight 歸零 + 凍結。
  - 每個模型跑「item_embed 開 vs 關」兩組 × 完整度 grid，寫自己的 CSV。
  - 評估用暖啟動（方案A），與 KT3 主實驗一致。

不影響任何既有實驗：獨立 CSV（ablation_results.csv）、獨立 checkpoint phase 名。

用法：
  python run_ablation.py --platform hyperstack --stages eedi_ablation,xes_ablation
  python run_ablation.py --platform local --smoke      # 2 epochs 流程驗證
"""
import argparse
import csv as csv_mod
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--platform', default='hyperstack', choices=['hyperstack', 'local'])
parser.add_argument('--smoke', action='store_true', help='每格 2 epochs 快速驗證')
parser.add_argument('--stages', default='eedi_ablation,xes_ablation',
                    help='逗號分隔：eedi_ablation,xes_ablation')
args = parser.parse_args()

os.environ['KT_PLATFORM'] = args.platform
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch

import config as cfg
from models.base import get_dataloaders, create_model, KTDataset, evaluate
from training.trainer import KTTrainer
from utils.data_utils import (load_eedi_data, load_xes_data, build_full_qmatrix,
                              build_xes_qmatrix, mask_qmatrix, prepare_data)

# 只跑「有 item_embed」的 attention / graph / process 模型
ABLATION_MODELS = ['akt', 'gikt', 'lpkt']

TRAIN_CONFIG = dict(cfg.TRAIN_CONFIG)
if args.smoke:
    TRAIN_CONFIG['num_epochs'] = 2
    TRAIN_CONFIG['patience'] = 5
    print('⚠️  SMOKE MODE: 2 epochs/格，僅驗證流程')

cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
Path(TRAIN_CONFIG['checkpoint_dir']).mkdir(parents=True, exist_ok=True)

RESULTS_FILE = cfg.RESULTS_DIR / 'ablation_results.csv'
COLS = ['dataset', 'model', 'no_item_embed', 'completeness', 'seed',
        'test_auc', 'test_accuracy', 'test_rmse']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def apply_no_item_embed(model):
    """歸零並凍結 item_embed（務必在建 optimizer 前呼叫）。
    對沒有 item_embed 的模型無作用（安全）。"""
    if hasattr(model, 'item_embed'):
        with torch.no_grad():
            model.item_embed.weight.zero_()
        model.item_embed.weight.requires_grad_(False)
    return model


def load_done():
    done = set()
    if RESULTS_FILE.exists() and RESULTS_FILE.stat().st_size > 0:
        try:
            df = pd.read_csv(RESULTS_FILE)
            for _, r in df.iterrows():
                done.add((r['dataset'], r['model'], int(r['no_item_embed']),
                          int(r['completeness']), int(r['seed'])))
        except Exception:
            pass
    return done


def warm_test(trainer, tr, vl, te, tc):
    """方案A 暖啟動 test（AKT/GIKT/LPKT 無 KAPS Stage-2，直接回 Stage-1 暖啟動）"""
    tr_w = tr.copy(); tr_w['_eval'] = 0
    vl_w = vl.copy(); vl_w['_eval'] = 0
    te_w = te.copy(); te_w['_eval'] = 1
    warm_df = pd.concat([tr_w, vl_w, te_w], ignore_index=True)
    warm_loader = torch.utils.data.DataLoader(
        KTDataset(warm_df, max_seq_len=tc['max_seq_len'], use_bloom=False),
        batch_size=tc['batch_size'], shuffle=False, num_workers=2)
    best = trainer.checkpoint.load_checkpoint('best')
    if best:
        trainer.model.load_state_dict(best['model_state_dict'])
    return evaluate(trainer.model, warm_loader, trainer.device)


def run_grid(dataset, splits, full_q, num_items, fb_offset):
    train_df, val_df, test_df = splits
    num_skills = fb_offset + num_items
    tc = dict(TRAIN_CONFIG)
    tc.update(cfg.DATASETS.get(dataset, {}).get('train_config_override', {}))

    done = load_done()
    new_file = not RESULTS_FILE.exists() or RESULTS_FILE.stat().st_size == 0
    f = open(RESULTS_FILE, 'a', newline='', encoding='utf-8')
    writer = csv_mod.DictWriter(f, fieldnames=COLS, extrasaction='ignore')
    if new_file:
        writer.writeheader()

    total = len(ABLATION_MODELS) * 2 * len(cfg.MASKING_LEVELS) * len(cfg.SEEDS)
    idx = 0
    for model_name in ABLATION_MODELS:
        for no_item in (False, True):
            for pct in cfg.MASKING_LEVELS:
                for seed in cfg.SEEDS:
                    idx += 1
                    key = (dataset, model_name, int(no_item), pct, seed)
                    if key in done:
                        continue
                    tag = 'NOitem' if no_item else 'item'
                    t0 = time.time()
                    print(f'[{dataset}] ({idx}/{total}) {model_name}|{tag}|{pct}%|s{seed}',
                          flush=True)
                    torch.manual_seed(seed); np.random.seed(seed)

                    qmat = mask_qmatrix(full_q, pct, seed=seed)
                    tr = prepare_data(train_df.copy(), qmat, fallback_offset=fb_offset)
                    vl = prepare_data(val_df.copy(),   qmat, fallback_offset=fb_offset)
                    te = prepare_data(test_df.copy(),  qmat, fallback_offset=fb_offset)

                    tl, vlo, tel = get_dataloaders(
                        tr, vl, te, batch_size=tc['batch_size'],
                        max_seq_len=tc['max_seq_len'], use_bloom=False)

                    model = create_model(model_name, num_items, num_skills,
                                         cfg.MODEL_CONFIGS[model_name].copy(),
                                         use_bloom=False)
                    if no_item:
                        apply_no_item_embed(model)   # 凍結必須在建 trainer(optimizer) 前

                    phase = f'{dataset}_ablation_{tag}'   # checkpoint 用 phase 區隔，不撞名
                    trainer = KTTrainer(model, model_name, phase, pct, seed, tc)
                    trainer.fit(tl, vlo, tel)
                    m = warm_test(trainer, tr, vl, te, tc)

                    writer.writerow({
                        'dataset': dataset, 'model': model_name,
                        'no_item_embed': int(no_item), 'completeness': pct, 'seed': seed,
                        'test_auc': round(m.get('auc', 0), 4),
                        'test_accuracy': round(m.get('accuracy', 0), 4),
                        'test_rmse': round(m.get('rmse', 0), 4)})
                    f.flush()
                    print(f'    done {(time.time()-t0)/60:.1f}min | '
                          f'AUC {round(m.get("auc",0),4)}', flush=True)
    f.close()


def main():
    want = set(args.stages.split(','))
    print(f'Platform={args.platform} | Device={DEVICE} | Models={ABLATION_MODELS}')
    print(f'Results → {RESULTS_FILE}')

    if 'eedi_ablation' in want:
        if Path(cfg.TRAIN_FILE).exists() and Path(cfg.ANSWER_META_FILE).exists():
            print('\n===== Eedi ablation =====', flush=True)
            splits = load_eedi_data(cfg.TRAIN_FILE, cfg.ANSWER_META_FILE)
            q = build_full_qmatrix(cfg.QMATRIX_FILE, cfg.SUBJECT_META_FILE)
            run_grid('eedi', splits, q, 948, 1000)
        else:
            print('⏭️  缺 Eedi 資料，跳過 eedi_ablation')

    if 'xes_ablation' in want:
        xcfg = cfg.DATASETS['xes3g5m']
        if Path(xcfg['processed_dir'], 'train.csv').exists():
            print('\n===== XES3G5M ablation =====', flush=True)
            splits = load_xes_data(xcfg['processed_dir'])
            q = build_xes_qmatrix(xcfg['questions_file'], xcfg['kc_map_file'])
            run_grid('xes3g5m', splits, q, 7652, 8000)
        else:
            print('⏭️  缺 XES 資料，跳過 xes_ablation')

    print('\n✅ ablation done')


if __name__ == '__main__':
    main()
