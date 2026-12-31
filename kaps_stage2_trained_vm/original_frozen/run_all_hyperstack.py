# -*- coding: utf-8 -*-
"""
run_all_hyperstack.py — 一鍵跑全部 KT3 實驗（Hyperstack / 本機皆可）
=====================================================================

用法（Hyperstack）：
    cd /workspace/kt3_experiment
    nohup python run_all_hyperstack.py > run_all.log 2>&1 &
    tail -f run_all.log        # 看進度

用法（本機測試）：
    python run_all_hyperstack.py --platform local --smoke   # 每格 2 epochs 快速驗證

執行順序（自動偵測前置條件，缺就跳過並提示）：
  Stage 1  eedi_baseline   ← 最優先：PAKDD 對照判斷包（5 架構 × 5 完整度 × 3 seeds）
  Stage 2  xes_baseline    （需 XES 資料）
  Stage 3  eedi_bloom      direct+reflective（需 bloom_labels/*.csv）
  Stage 4  xes_bloom       （需 bloom_labels_xes/*.csv）

評估協定：暖啟動 test（run_grid 內建，train+val+test 當前文脈絡，只在 test 位置計分）

全部寫入與 notebook 相同的結果檔（all_results.csv），
斷點續跑：已完成的組合自動跳過，中斷後重新執行同一指令即可。

Hyperstack 上傳布局（建議）：
  /workspace/kt3_experiment/   ← 知識追蹤3/05_實驗程式碼/kt_experiment 整包（含本腳本）
  /workspace/data/             ← Eedi data/data 的內容（train_data/ metadata/ images/）
  /workspace/xes_data/         ← XES3G5M_processed/ 與 XES3G5M/（可後補）
  /workspace/bloom_labels/     ← Eedi majority CSV（標註完後補上傳，重跑本腳本即可）
  /workspace/bloom_labels_xes/ ← XES majority CSV（同上）
"""

import argparse
import csv as csv_mod
import os
import sys
import time
from pathlib import Path

# ── CLI ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--platform', default='hyperstack', choices=['hyperstack', 'local'])
parser.add_argument('--smoke', action='store_true', help='每格 2 epochs 快速驗證')
parser.add_argument('--stages', default='auto',
                    help='逗號分隔：eedi_baseline,xes_baseline,eedi_bloom,xes_bloom,'
                         'xes_bloom_direct,xes_bloom_reflective；auto=依前置條件全跑')
args = parser.parse_args()

os.environ['KT_PLATFORM'] = args.platform
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch

import config as cfg
from models.base import get_dataloaders, create_model, KTDataset
from training.trainer import KTTrainer
from utils.data_utils import (load_eedi_data, load_xes_data, build_full_qmatrix,
                              build_xes_qmatrix, mask_qmatrix, prepare_data)
from utils.bloom_utils import load_bloom_labels, merge_bloom_labels

TRAIN_CONFIG = dict(cfg.TRAIN_CONFIG)
if args.smoke:
    TRAIN_CONFIG['num_epochs'] = 2
    TRAIN_CONFIG['patience'] = 5
    print('⚠️  SMOKE MODE: 2 epochs/run，僅供流程驗證')

cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
Path(TRAIN_CONFIG['checkpoint_dir']).mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Platform={args.platform} | Device={DEVICE} | Results={cfg.RESULTS_FILE}')


# ── 共用：格網執行器（與 notebook Cell 6 同邏輯）─────────────────────────
RESULT_COLS = cfg.RESULTS_COLS + [
    'stage1_auc', 'stage1_accuracy', 'stage1_rmse',
    'test_auc_labeled', 'test_accuracy_labeled', 'test_rmse_labeled',
    'labeled_coverage',
]


def load_done(results_file):
    done = set()
    if results_file.exists() and results_file.stat().st_size > 0:
        try:
            df = pd.read_csv(results_file)
            if 'dataset' not in df.columns:
                df['dataset'] = 'eedi'
            for _, r in df.iterrows():
                done.add((r['dataset'], r['model'], r['phase'],
                          int(r['completeness']), int(r['seed'])))
        except Exception:
            pass
    return done


def run_grid(dataset, phases, splits, full_qmatrix, num_items, fb_offset,
             bloom_labels, labeled_arg, models=None, masking=None, seeds=None):
    """splits = (train_df, val_df, test_df)（未 merge/未 prepare 的底版）"""
    train_df, val_df, test_df = splits
    models  = models or cfg.MODELS
    masking = masking or cfg.MASKING_LEVELS
    seeds   = seeds or cfg.SEEDS
    num_skills = fb_offset + num_items

    # per-dataset training config override（例如 XES 用更大的 batch）
    ds_cfg = cfg.DATASETS.get(dataset, {})
    tc = dict(TRAIN_CONFIG)
    tc.update(ds_cfg.get('train_config_override', {}))

    done = load_done(cfg.RESULTS_FILE)
    new_file = not cfg.RESULTS_FILE.exists() or cfg.RESULTS_FILE.stat().st_size == 0
    f = open(cfg.RESULTS_FILE, 'a', newline='', encoding='utf-8')
    writer = csv_mod.DictWriter(f, fieldnames=RESULT_COLS, extrasaction='ignore')
    if new_file:
        writer.writeheader()

    total = len(models) * len(phases) * len(masking) * len(seeds)
    idx = 0
    for model_name in models:
      for phase in phases:
        for pct in masking:
          for seed in seeds:
            idx += 1
            key = (dataset, model_name, phase, pct, seed)
            if key in done:
                continue
            t0 = time.time()
            print(f'[{dataset}] ({idx}/{total}) {model_name}|{phase}|{pct}%|s{seed}',
                  flush=True)

            torch.manual_seed(seed); np.random.seed(seed)

            use_bloom = (phase != 'baseline')
            if use_bloom:
                tr = merge_bloom_labels(train_df.copy(), bloom_labels[phase])
                vl = merge_bloom_labels(val_df.copy(),   bloom_labels[phase])
                te = merge_bloom_labels(test_df.copy(),  bloom_labels[phase])
            else:
                tr, vl, te = train_df.copy(), val_df.copy(), test_df.copy()

            qmat = mask_qmatrix(full_qmatrix, pct, seed=seed)
            tr = prepare_data(tr, qmat, fallback_offset=fb_offset)
            vl = prepare_data(vl, qmat, fallback_offset=fb_offset)
            te = prepare_data(te, qmat, fallback_offset=fb_offset)

            tl, vlo, tel = get_dataloaders(
                tr, vl, te,
                batch_size=tc['batch_size'],
                max_seq_len=tc['max_seq_len'],
                use_bloom=use_bloom)

            model = create_model(model_name, num_items, num_skills,
                                 cfg.MODEL_CONFIGS[model_name].copy(),
                                 use_bloom=use_bloom)
            trainer = KTTrainer(model, model_name, f'{dataset}_{phase}',
                                pct, seed, tc)
            m = trainer.fit(tl, vlo, tel, labeled_items=labeled_arg)

            # ── 方案 A 暖啟動 test 評估 ───────────────────────
            # concat(train+val+test) 當前文脈絡，只在 test 位置計分
            # 訓練/early stopping 已用冷啟動 val 完成，此處僅影響最終 test 指標
            tr_warm = tr.copy(); tr_warm['_eval'] = 0
            vl_warm = vl.copy(); vl_warm['_eval'] = 0
            te_warm = te.copy(); te_warm['_eval'] = 1
            warm_df = pd.concat([tr_warm, vl_warm, te_warm], ignore_index=True)
            warm_ds = KTDataset(warm_df, max_seq_len=tc['max_seq_len'],
                                use_bloom=use_bloom)
            warm_loader = torch.utils.data.DataLoader(
                warm_ds, batch_size=tc['batch_size'], shuffle=False,
                num_workers=2)

            # 載回 best model（trainer.fit 已載過，但確保一致）
            best_ckpt = trainer.checkpoint.load_checkpoint('best')
            if best_ckpt:
                trainer.model.load_state_dict(best_ckpt['model_state_dict'])
            from models.base import evaluate
            m_warm = evaluate(trainer.model, warm_loader, trainer.device,
                              labeled_items=labeled_arg)
            print(f"  🔥 Warm Test → AUC: {m_warm['auc']:.4f} | "
                  f"Acc: {m_warm['accuracy']:.4f} | RMSE: {m_warm['rmse']:.4f}")

            # 採用暖啟動指標作為正式結果
            if model_name == 'dkvmn_kaps':
                # KAPS: Stage-1 暖啟動 + Stage-2 XGBoost 也用暖啟動 test 特徵
                m['stage1_auc']      = m_warm['auc']
                m['stage1_accuracy'] = m_warm['accuracy']
                m['stage1_rmse']     = m_warm['rmse']
                try:
                    s2_warm = trainer.fit_kaps_stage2(
                        tl, tel,  # train_loader=冷, test_loader=冷(fallback)
                        warm_test_loader=warm_loader,
                        labeled_items=labeled_arg)
                    print(f"  🔥 Warm Stage-2 → AUC: {s2_warm['auc']:.4f} | "
                          f"Acc: {s2_warm['accuracy']:.4f} | RMSE: {s2_warm['rmse']:.4f}")
                    # 暖啟動 Stage-2 作為主結果
                    m['auc']      = s2_warm['auc']
                    m['accuracy'] = s2_warm['accuracy']
                    m['rmse']     = s2_warm['rmse']
                    for k in ['auc_labeled', 'accuracy_labeled',
                              'rmse_labeled', 'labeled_coverage']:
                        if k in s2_warm:
                            m[k] = s2_warm[k]
                except Exception as e:
                    print(f"  ⚠️ Warm Stage-2 failed ({e}) — keeping cold Stage-2")
            else:
                m.update(m_warm)

            row = {'dataset': dataset, 'model': model_name, 'phase': phase,
                   'completeness': pct, 'seed': seed,
                   'test_auc': round(m.get('auc', 0), 4),
                   'test_accuracy': round(m.get('accuracy', 0), 4),
                   'test_rmse': round(m.get('rmse', 0), 4)}
            for src, dst in [('stage1_auc', 'stage1_auc'),
                             ('stage1_accuracy', 'stage1_accuracy'),
                             ('stage1_rmse', 'stage1_rmse'),
                             ('auc_labeled', 'test_auc_labeled'),
                             ('accuracy_labeled', 'test_accuracy_labeled'),
                             ('rmse_labeled', 'test_rmse_labeled'),
                             ('labeled_coverage', 'labeled_coverage')]:
                if src in m:
                    row[dst] = round(m[src], 4)
            writer.writerow(row)
            f.flush()
            print(f'    done in {(time.time()-t0)/60:.1f} min | AUC {row["test_auc"]}',
                  flush=True)
    f.close()


# ── 前置條件偵測 ───────────────────────────────────────────────────────
def eedi_ready():
    return Path(cfg.TRAIN_FILE).exists() and Path(cfg.ANSWER_META_FILE).exists()

def xes_ready():
    return Path(cfg.DATASETS['xes3g5m']['processed_dir'], 'train.csv').exists()

def bloom_ready(ds):
    d = Path(cfg.DATASETS[ds]['bloom_label_dir'])
    return (d / 'direct_majority.csv').exists() and (d / 'reflective_majority.csv').exists()


# ── Stage 執行 ─────────────────────────────────────────────────────────
want = None if args.stages == 'auto' else set(args.stages.split(','))

def wanted(s):
    return want is None or s in want

summary = []

# 資料載入（各載一次，多 stage 共用）
eedi_splits = xes_splits = None
eedi_q = xes_q = None

# Stage 1/3: Eedi
if (wanted('eedi_baseline') or wanted('eedi_bloom')) and eedi_ready():
    print('\n===== 載入 Eedi =====', flush=True)
    eedi_splits = load_eedi_data(cfg.TRAIN_FILE, cfg.ANSWER_META_FILE)
    eedi_q = build_full_qmatrix(cfg.QMATRIX_FILE, cfg.SUBJECT_META_FILE)

if wanted('eedi_baseline'):
    if eedi_splits:
        print('\n########## Stage 1: eedi_baseline（PAKDD 判斷包）##########', flush=True)
        run_grid('eedi', ['baseline'], eedi_splits, eedi_q,
                 948, 1000, {}, None)
        summary.append('eedi_baseline ✅')
    else:
        summary.append('eedi_baseline ⏭️ 缺 Eedi 資料')

if wanted('xes_baseline'):
    if xes_ready():
        print('\n########## Stage 2: xes_baseline ##########', flush=True)
        xes_splits = load_xes_data(cfg.DATASETS['xes3g5m']['processed_dir'])
        xes_q = build_xes_qmatrix(cfg.DATASETS['xes3g5m']['questions_file'],
                                  cfg.DATASETS['xes3g5m']['kc_map_file'])
        run_grid('xes3g5m', ['baseline'], xes_splits, xes_q,
                 7652, 8000, {}, None)
        summary.append('xes_baseline ✅')
    else:
        summary.append('xes_baseline ⏭️ 缺 XES 資料')

if wanted('eedi_bloom'):
    if eedi_splits and bloom_ready('eedi'):
        print('\n########## Stage 3: eedi direct+reflective ##########', flush=True)
        bl = {ph: load_bloom_labels(ph, cfg.DATASETS['eedi']['bloom_label_dir'])
              for ph in ['direct', 'reflective']}
        labeled = set()
        for b in bl.values():
            labeled |= set(b['item_id'].astype(int))
        run_grid('eedi', ['direct', 'reflective'], eedi_splits, eedi_q,
                 948, 1000, bl, labeled)
        summary.append('eedi_bloom ✅')
    else:
        summary.append('eedi_bloom ⏭️ 缺 bloom_labels（標註完成後補上傳再跑一次本腳本）')

if wanted('xes_bloom') or wanted('xes_bloom_direct') or wanted('xes_bloom_reflective'):
    if xes_ready() and bloom_ready('xes3g5m'):
        phases = []
        if wanted('xes_bloom'): phases = ['direct', 'reflective']
        if wanted('xes_bloom_direct'): phases.append('direct')
        if wanted('xes_bloom_reflective'): phases.append('reflective')
        phases = list(dict.fromkeys(phases))  # 去重並保留順序

        print(f'\n########## Stage 4: xes {phases} ##########', flush=True)
        if xes_splits is None:
            xes_splits = load_xes_data(cfg.DATASETS['xes3g5m']['processed_dir'])
            xes_q = build_xes_qmatrix(cfg.DATASETS['xes3g5m']['questions_file'],
                                      cfg.DATASETS['xes3g5m']['kc_map_file'])
        bl = {ph: load_bloom_labels(ph, cfg.DATASETS['xes3g5m']['bloom_label_dir'])
              for ph in phases}
        labeled = set()
        for b in bl.values():
            labeled |= set(b['item_id'].astype(int))
        run_grid('xes3g5m', phases, xes_splits, xes_q,
                 7652, 8000, bl, labeled)
        summary.append(f'xes_bloom {phases} ✅')
    else:
        summary.append('xes_bloom ⏭️ 缺 XES 資料或 bloom_labels_xes')

print('\n' + '=' * 60)
print('全部 Stage 結果：')
for s in summary:
    print(' ', s)
print('提示：補上缺的資料/標籤後，重新執行本腳本即可自動續跑。')
