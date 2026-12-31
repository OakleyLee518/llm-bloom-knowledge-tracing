# -*- coding: utf-8 -*-
"""
run_kaps_cold.py — KAPS 冷啟動驗證（重用現有 checkpoint，不重訓，只重跑冷啟動評估）
=====================================================================

目的：驗證 KAPS 在「冷啟動」下的完整度敏感度，對照暖啟動主結果，並拆解
      Stage-1（純 skill 記憶）vs Stage-2（含 item 特徵的 XGBoost）：
        Stage-1 隨完整度上升、Stage-2 平/降 → 證明是 Stage-2 的 item 特徵在稀釋。
      同時佐證「原本 KAPS 不如預期，是暖啟動的個人歷史稀釋了完整度效應」。

作法（省時間、不重訓）：
  載入 baseline run 已訓好的 KAPS best checkpoint（phase='{dataset}_baseline'），
  用冷啟動重評估：
      cold Stage-1 = evaluate(model, test_loader)（冷）
      cold Stage-2 = fit_kaps_stage2(train_loader, test_loader)（冷，不給 warm_test_loader）
  baseline only（use_bloom=False），跨完整度 × seeds，寫 kaps_cold_results.csv。

用法：
  python run_kaps_cold.py --platform hyperstack --datasets eedi
  python run_kaps_cold.py --platform hyperstack --datasets eedi,xes3g5m
"""
import argparse
import csv as csv_mod
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--platform', default='hyperstack', choices=['hyperstack', 'local'])
parser.add_argument('--datasets', default='eedi', help='逗號分隔：eedi,xes3g5m')
args = parser.parse_args()

os.environ['KT_PLATFORM'] = args.platform
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch

import config as cfg
from models.base import get_dataloaders, create_model, evaluate
from training.trainer import KTTrainer
from utils.data_utils import (load_eedi_data, load_xes_data, build_full_qmatrix,
                              build_xes_qmatrix, mask_qmatrix, prepare_data)

MODEL = 'dkvmn_kaps'
TRAIN_CONFIG = dict(cfg.TRAIN_CONFIG)
cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_FILE = cfg.RESULTS_DIR / 'kaps_cold_results.csv'
COLS = ['dataset', 'model', 'completeness', 'seed',
        'cold_stage1_auc', 'cold_stage1_acc', 'cold_stage1_rmse',
        'cold_stage2_auc', 'cold_stage2_acc', 'cold_stage2_rmse']

DATASET_SPECS = {
    'eedi':    dict(num_items=948,  fb=1000),
    'xes3g5m': dict(num_items=7652, fb=8000),
}


def load_done():
    done = set()
    if RESULTS_FILE.exists() and RESULTS_FILE.stat().st_size > 0:
        try:
            df = pd.read_csv(RESULTS_FILE)
            for _, r in df.iterrows():
                done.add((r['dataset'], int(r['completeness']), int(r['seed'])))
        except Exception:
            pass
    return done


def load_splits(dataset):
    if dataset == 'eedi':
        splits = load_eedi_data(cfg.TRAIN_FILE, cfg.ANSWER_META_FILE)
        q = build_full_qmatrix(cfg.QMATRIX_FILE, cfg.SUBJECT_META_FILE)
    else:
        xc = cfg.DATASETS['xes3g5m']
        splits = load_xes_data(xc['processed_dir'])
        q = build_xes_qmatrix(xc['questions_file'], xc['kc_map_file'])
    return splits, q


def run(dataset):
    spec = DATASET_SPECS[dataset]
    num_items, fb = spec['num_items'], spec['fb']
    num_skills = fb + num_items
    tc = dict(TRAIN_CONFIG)
    tc.update(cfg.DATASETS.get(dataset, {}).get('train_config_override', {}))

    (train_df, val_df, test_df), full_q = load_splits(dataset)
    done = load_done()
    new_file = not RESULTS_FILE.exists() or RESULTS_FILE.stat().st_size == 0
    f = open(RESULTS_FILE, 'a', newline='', encoding='utf-8')
    writer = csv_mod.DictWriter(f, fieldnames=COLS, extrasaction='ignore')
    if new_file:
        writer.writeheader()

    for pct in cfg.MASKING_LEVELS:
        for seed in cfg.SEEDS:
            if (dataset, pct, seed) in done:
                continue
            torch.manual_seed(seed); np.random.seed(seed)
            qmat = mask_qmatrix(full_q, pct, seed=seed)
            tr = prepare_data(train_df.copy(), qmat, fallback_offset=fb)
            vl = prepare_data(val_df.copy(),   qmat, fallback_offset=fb)
            te = prepare_data(test_df.copy(),  qmat, fallback_offset=fb)

            tl, vlo, tel = get_dataloaders(
                tr, vl, te, batch_size=tc['batch_size'],
                max_seq_len=tc['max_seq_len'], use_bloom=False)

            model = create_model(MODEL, num_items, num_skills,
                                 cfg.MODEL_CONFIGS[MODEL].copy(), use_bloom=False)
            # 找 baseline run 訓好的 checkpoint（phase 命名與 run_all 一致：'{ds}_baseline'）
            trainer = KTTrainer(model, MODEL, f'{dataset}_baseline', pct, seed, tc)
            ckpt = trainer.checkpoint.load_checkpoint('best')
            if ckpt is None:
                print(f'⏭️ 缺 checkpoint: {dataset}|{pct}%|s{seed}（baseline 還沒跑到這格）',
                      flush=True)
                continue
            trainer.model.load_state_dict(ckpt['model_state_dict'])

            t0 = time.time()
            # 冷啟動 Stage-1（純 NN、skill 記憶）
            m1 = evaluate(trainer.model, tel, trainer.device)
            # 冷啟動 Stage-2（XGBoost，含 item 特徵；不給 warm_test_loader = 冷）
            try:
                s2 = trainer.fit_kaps_stage2(tl, tel)
            except Exception as e:
                print(f'  ⚠️ Stage-2 失敗（{e}）→ 只記 Stage-1')
                s2 = {}

            writer.writerow({
                'dataset': dataset, 'model': MODEL, 'completeness': pct, 'seed': seed,
                'cold_stage1_auc': round(m1['auc'], 4),
                'cold_stage1_acc': round(m1['accuracy'], 4),
                'cold_stage1_rmse': round(m1['rmse'], 4),
                'cold_stage2_auc': round(s2.get('auc', 0), 4),
                'cold_stage2_acc': round(s2.get('accuracy', 0), 4),
                'cold_stage2_rmse': round(s2.get('rmse', 0), 4)})
            f.flush()
            print(f'[{dataset}] {pct}%|s{seed} | cold S1 {round(m1["auc"],4)} | '
                  f'cold S2 {round(s2.get("auc",0),4)} | {(time.time()-t0)/60:.1f}min',
                  flush=True)
    f.close()


def main():
    print(f'Platform={args.platform} | Model={MODEL} | Results={RESULTS_FILE}')
    for ds in args.datasets.split(','):
        ds = ds.strip()
        if ds not in DATASET_SPECS:
            print(f'未知 dataset: {ds}（支援 eedi, xes3g5m）'); continue
        print(f'\n===== KAPS 冷啟動驗證: {ds} =====', flush=True)
        run(ds)
    print('\n✅ KAPS cold done')


if __name__ == '__main__':
    main()
