# -*- coding: utf-8 -*-
"""
獨立重算（不使用 compare.py 的函式）並整理新舊對照表，不改任何原檔。
  python make_replacement_table.py
輸出到 results_kaps_stage2_trained：kaps_new_vs_old.csv（90 列）、kaps_new_vs_old_mean.csv（三個 seed 平均）
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'results_kaps_stage2_trained'
SRC = HERE.parent / 'experiment_result'
K = ['dataset', 'phase', 'completeness', 'seed']


def auc(y, p):                                    # 用平均名次計算，同分算一半
    _, inv, n = np.unique(p, return_inverse=True, return_counts=True)
    rank = (np.cumsum(n) - (n - 1) / 2)[inv]
    pos = y == 1
    a, b = pos.sum(), (~pos).sum()
    return (rank[pos].sum() - a * (a + 1) / 2) / (a * b)


s = pd.read_csv(OUT / 'all_scores.csv')
worst, rows = 0, []
for r in s.itertuples():
    z = np.load(OUT / f'{r.dataset}_{r.phase}_{r.completeness}pct' / f'seed_{r.seed}' / 'predictions.npz')
    for v in ('S1', 'T0', 'T1', 'T2'):
        for t in ('warm', 'cold'):
            y, p = z[f'y_{t}'], z[f'{v}_{t}'].astype('float64')
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 and set(np.unique(y)) == {0, 1}
            m = dict(auc=auc(y, p), accuracy=((p > .5) == y).mean(), rmse=np.sqrt(((p - y) ** 2).mean()))
            for k, x in m.items():
                worst = max(worst, abs(x - getattr(r, f'{v}_{t}_{k}')))
print(f'獨立重算 {len(s)} 組 × 4 版 × 2 測試 × 3 指標，與 all_scores.csv 最大差 {worst:.2e}')
assert len(s) == 90 and worst < 1e-6

old = pd.read_csv(SRC / 'all_results_master.csv').query("model == 'dkvmn_kaps'")
cold = pd.concat([pd.read_csv(SRC / f'{d}_kaps_cold_results.csv') for d in ('eedi', 'xes')]).assign(phase='baseline')
print('冷啟動原檔欄位：', list(cold.columns), len(cold))
g = pd.read_csv(OUT / 'gates.csv')[K + ['重新訓練']]
t = s.merge(old[K + ['test_auc', 'test_accuracy', 'test_rmse']], on=K, validate='1:1').merge(g, on=K, validate='1:1')
assert len(t) == 90
new = t[K].copy()
new['第一階段'] = np.where(t['重新訓練'], '重新訓練', 'R3 原本的權重')
new['T0重現檢查'] = t['T0重現檢查']
for m in ('auc', 'accuracy', 'rmse'):
    new[f'舊_warm_{m}'] = t[f'test_{m}']
    new[f'新_warm_{m}'] = t[f'T1_warm_{m}']
for m in ('auc', 'accuracy', 'rmse'):
    new[f'新_cold_{m}'] = t[f'T1_cold_{m}']
new = new.sort_values(K)
new.round(4).to_csv(OUT / 'kaps_new_vs_old.csv', index=False, encoding='utf-8-sig')
num = [c for c in new if c.startswith(('舊_', '新_'))]
mean = new.groupby(K[:3])[num].mean().reset_index()
mean.insert(3, '重新訓練的組數', new.groupby(K[:3])['第一階段'].apply(lambda x: (x == '重新訓練').sum()).values)
mean.round(4).to_csv(OUT / 'kaps_new_vs_old_mean.csv', index=False, encoding='utf-8-sig')
print(mean[K[:3] + ['重新訓練的組數', '舊_warm_auc', '新_warm_auc', '新_cold_auc']].round(4).to_string(index=False))
print(new.groupby(['dataset', 'phase'])[['舊_warm_auc', '新_warm_auc']].mean().round(4))
d = new['新_warm_auc'] - new['舊_warm_auc']
print('90 組中變高：', (d > 0).sum(), '最小', d.min().round(4), '最大', d.max().round(4))
