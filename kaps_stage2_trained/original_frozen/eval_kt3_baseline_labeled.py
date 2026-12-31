"""
KT3 (Cogent R3, reviewer #14): 重新評估 XES3G5M baseline 的「已標註子集」指標。
不重新訓練：載入既有 best_model.pth，照 run_all_hyperstack.py 的 run_grid
同一流程做暖啟動 test 評估，額外傳入 labeled_items（direct ∪ reflective 標註題目）。
全部題目的 test_auc 會一起輸出，用來和原 xes_baseline.csv 核對權重是否正確。
"""
import argparse, csv, os, sys, time
from pathlib import Path

os.environ.setdefault('KT_PLATFORM', 'hyperstack')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch

import config as cfg
from models.base import get_dataloaders, create_model, KTDataset, evaluate
from training.trainer import KTTrainer
from utils.data_utils import load_xes_data, build_xes_qmatrix, mask_qmatrix, prepare_data
from utils.bloom_utils import load_bloom_labels

ap = argparse.ArgumentParser()
ap.add_argument('--models', default='dkvmn,akt,gikt,lpkt,dkvmn_kaps')
ap.add_argument('--ckpt_dir', required=True)
ap.add_argument('--out', required=True)
args = ap.parse_args()

COLS = ['model', 'completeness', 'seed', 'test_auc', 'test_accuracy', 'test_rmse',
        'stage1_auc', 'test_auc_labeled', 'test_accuracy_labeled', 'test_rmse_labeled',
        'labeled_coverage']

ds = cfg.DATASETS['xes3g5m']
tc = dict(cfg.TRAIN_CONFIG)
tc.update(ds.get('train_config_override', {}))
tc['checkpoint_dir'] = args.ckpt_dir

out = Path(args.out)
done = set()
if out.exists() and out.stat().st_size > 0:
    for r in csv.DictReader(open(out, encoding='utf-8')):
        done.add((r['model'], int(r['completeness']), int(r['seed'])))
f = open(out, 'a', newline='', encoding='utf-8')
w = csv.DictWriter(f, fieldnames=COLS)
if not done and (not out.exists() or out.stat().st_size == 0):
    w.writeheader(); f.flush()

print('loading XES3G5M ...', flush=True)
train_df, val_df, test_df = load_xes_data(ds['processed_dir'])
full_q = build_xes_qmatrix(ds['questions_file'], ds['kc_map_file'])
labeled = set()
for ph in ['direct', 'reflective']:
    labeled |= set(load_bloom_labels(ph, ds['bloom_label_dir'])['item_id'].astype(int))
print(f'labeled items: {len(labeled)}', flush=True)

NUM_ITEMS, FB = 7652, 8000
for model_name in args.models.split(','):
    for pct in cfg.MASKING_LEVELS:
        for seed in cfg.SEEDS:
            if (model_name, pct, seed) in done:
                continue
            t0 = time.time()
            torch.manual_seed(seed); np.random.seed(seed)
            qmat = mask_qmatrix(full_q, pct, seed=seed)
            tr = prepare_data(train_df.copy(), qmat, fallback_offset=FB)
            vl = prepare_data(val_df.copy(), qmat, fallback_offset=FB)
            te = prepare_data(test_df.copy(), qmat, fallback_offset=FB)
            tl, vlo, tel = get_dataloaders(tr, vl, te, batch_size=tc['batch_size'],
                                           max_seq_len=tc['max_seq_len'], use_bloom=False)
            model = create_model(model_name, NUM_ITEMS, FB + NUM_ITEMS,
                                 cfg.MODEL_CONFIGS[model_name].copy(), use_bloom=False)
            trainer = KTTrainer(model, model_name, 'xes3g5m_baseline', pct, seed, tc)
            ck = trainer.checkpoint.load_checkpoint('best')
            if not ck:
                print(f'!! missing checkpoint {model_name} {pct} {seed}', flush=True)
                continue
            trainer.model.load_state_dict(ck['model_state_dict'])

            a = tr.copy(); a['_eval'] = 0
            b = vl.copy(); b['_eval'] = 0
            c = te.copy(); c['_eval'] = 1
            warm_ds = KTDataset(pd.concat([a, b, c], ignore_index=True),
                                max_seq_len=tc['max_seq_len'], use_bloom=False)
            warm_loader = torch.utils.data.DataLoader(warm_ds, batch_size=tc['batch_size'],
                                                      shuffle=False, num_workers=2)
            m = evaluate(trainer.model, warm_loader, trainer.device, labeled_items=labeled)
            row = {'model': model_name, 'completeness': pct, 'seed': seed}
            if model_name == 'dkvmn_kaps':
                row['stage1_auc'] = round(m['auc'], 4)
                m = trainer.fit_kaps_stage2(tl, tel, warm_test_loader=warm_loader,
                                            labeled_items=labeled)
            row.update({'test_auc': round(m['auc'], 4),
                        'test_accuracy': round(m['accuracy'], 4),
                        'test_rmse': round(m['rmse'], 4),
                        'test_auc_labeled': round(m.get('auc_labeled', float('nan')), 4),
                        'test_accuracy_labeled': round(m.get('accuracy_labeled', float('nan')), 4),
                        'test_rmse_labeled': round(m.get('rmse_labeled', float('nan')), 4),
                        'labeled_coverage': round(m.get('labeled_coverage', float('nan')), 4)})
            w.writerow(row); f.flush()
            print(f'{model_name}|{pct}%|s{seed} AUC {row["test_auc"]} '
                  f'labeled {row["test_auc_labeled"]} ({(time.time()-t0)/60:.1f} min)', flush=True)
f.close()
print('ALL DONE', flush=True)
