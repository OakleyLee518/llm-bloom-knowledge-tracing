# -*- coding: utf-8 -*-
"""
照 PLAN_KAPS補訓練.md 第 5 節判定。在看到任何補訓練結果之前寫好。

  python compare.py --gates     只做 5.2 節的檢查（試跑用；不計算 T1、T2 的測試分數）
  python compare.py             30 個都完成且檢查通過，才計算 T1、T2 並判定
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_squared_error, roc_auc_score

HERE = Path(__file__).resolve().parent
DATASETS, PCTS, SEEDS = ('eedi', 'xes3g5m'), (0, 25, 50, 75, 100), (42, 123, 456)
METRICS = ('auc', 'accuracy', 'rmse')
KEY = ['dataset', 'completeness', 'seed']
SPLITS = {'eedi': [972617, 205055, 205055], 'xes3g5m': [3901350, 823917, 823917]}

T0_TOL = 0.005                              # 5.2
CHANGE, SAME, MIN_DIR = 0.005, 0.002, 12    # 5.4
C2_FLAT, D_DIFF = 0.005, 0.005              # 5.5
C4_FLAT = 0.010                             # 5.6
EPS = 1e-9                                  # 避免 0.005 這種邊界被浮點誤差影響


# ── 判定規則（純函式，test_stage2.py 有測邊界）──────────────────────
def level_verdict(diff):
    """5.4：15 組 T1−T0 的 AUC。"""
    diff = np.asarray(diff, float)
    mean = diff.mean()
    same_dir = int((np.sign(diff) == np.sign(mean)).sum())
    if abs(mean) >= CHANGE - EPS and same_dir >= MIN_DIR:
        return '有變（變好）' if mean > 0 else '有變（變差）'
    return '沒變' if abs(mean) < SAME - EPS else '不確定'


def trend(d, flat):
    return '上升' if d >= flat - EPS else '下降' if d <= -flat + EPS else '持平'


def c1_verdict(t1, s1):
    n = int((np.asarray(t1) > np.asarray(s1)).sum())
    return ('結論有變' if n < MIN_DIR else '結論沒變'), n


def c2_verdict(d_t1, d_t0):
    moved = trend(d_t1, C2_FLAT) != trend(d_t0, C2_FLAT) and abs(d_t1 - d_t0) >= D_DIFF - EPS
    return '結論有變' if moved else '結論沒變'


def c3_verdict(new_ranks, old_ranks):
    n = int((np.asarray(new_ranks) != np.asarray(old_ranks)).sum())
    return ('結論有變' if n >= 3 else '結論沒變'), n


def c4_line(d_t1, d_t0, expected):
    """5.6：一條線。expected 是現有結果的類別；T0 對不上就無法判定。"""
    if trend(d_t0, C4_FLAT) != expected:
        return '無法判定'
    if trend(d_t1, C4_FLAT) == trend(d_t0, C4_FLAT):
        return '沒變'
    return '有變' if abs(d_t1 - d_t0) >= D_DIFF - EPS else '不確定'


def c4_overall(lines):
    for v in ('無法判定', '有變', '不確定'):
        if v in lines:
            return v
    return '沒變'


# ── 讀檔 ─────────────────────────────────────────────────────────────
def load_meta(out):
    ms = [(p.parent, json.loads(p.read_text(encoding='utf-8')))
          for p in sorted(out.glob('*_baseline_*pct/seed_*/meta.json'))]
    bad = [str(d) for d, m in ms if m['tiny']]
    if bad:
        sys.exit(f'含有測試流程的輸出，不能用來比較：{bad}')
    return ms


def reference():
    warm = pd.read_csv(HERE / 'ref' / 'all_results_master.csv')
    warm = warm[warm.phase == 'baseline']
    kaps = warm[warm.model == 'dkvmn_kaps'].rename(columns={
        **{f'test_{m}': f'T0_warm_{m}' for m in METRICS}, **{f'stage1_{m}': f'S1_warm_{m}' for m in METRICS}})
    cold = pd.concat([pd.read_csv(HERE / 'ref' / f'{d}_kaps_cold_results.csv') for d in ('eedi', 'xes')])
    cold = cold.rename(columns={f'cold_stage{i}_{a}': f'{v}_cold_{m}' for i, v in ((1, 'S1'), (2, 'T0'))
                                for a, m in zip(('auc', 'acc', 'rmse'), METRICS)})
    cols = [f'{v}_{k}_{m}' for v in ('S1', 'T0') for k in ('warm', 'cold') for m in METRICS]
    ref = kaps.merge(cold, on=KEY, validate='1:1')[KEY + cols].set_index(KEY)
    assert len(ref) == 30 and ref.notna().all().all()
    return ref, warm[warm.model != 'dkvmn_kaps']


def gates(ms, ref):
    """5.2。回傳 DataFrame：每個 checkpoint 一列。"""
    rows = []
    for _, m in ms:
        k = (m['dataset'], m['completeness'], m['seed'])
        r, t = ref.loc[k], m['test_metrics']
        row = dict(zip(KEY, k))
        for w in ('warm', 'cold'):
            row[f'第一階段相同_{w}'] = all(round(t['S1'][w][x], 4) == round(r[f'S1_{w}_{x}'], 4)
                                        for x in METRICS)
            row[f'T0差_{w}'] = round(t['T0'][w]['auc'] - r[f'T0_{w}_auc'], 4)
            row[f'T0可接受_{w}'] = abs(t['T0'][w]['auc'] - r[f'T0_{w}_auc']) <= T0_TOL + EPS
        row['切分相同'] = m['split_sizes'] == SPLITS[m['dataset']]
        row['訓練檢查'] = set(m['checks']) == {'T1', 'T2'} and all(
            v for c in m['checks'].values() for v in c.values())
        row['main_ok'] = all(row[c] for c in ('第一階段相同_warm', 'T0可接受_warm', '切分相同', '訓練檢查'))
        row['cold_ok'] = row['第一階段相同_cold'] and row['T0可接受_cold']
        rows.append(row)
    return pd.DataFrame(rows)


def score(ms):
    rows = []
    for d, m in ms:
        z = np.load(d / 'predictions.npz')
        row = {k: m[k] for k in KEY}
        for v in ('S1', 'T0', 'T1', 'T2'):
            for w in ('warm', 'cold'):
                y, p = z[f'y_{w}'], z[f'{v}_{w}']
                row[f'{v}_{w}_auc'] = roc_auc_score(y, p)
                row[f'{v}_{w}_accuracy'] = accuracy_score(y, (p > 0.5).astype(int))
                row[f'{v}_{w}_rmse'] = float(np.sqrt(mean_squared_error(y, p)))
        rows.append(row)
    return pd.DataFrame(rows)


# ── 報告 ─────────────────────────────────────────────────────────────
def table(df):
    f = lambda x: f'{x:.4f}' if isinstance(x, (float, np.floating)) else str(x)
    return '\n'.join(['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
                     + ['| ' + ' | '.join(f(x) for x in r) + ' |' for r in df.itertuples(index=False)])


def report(s, ref, others, cold_ok):
    L = ['# 比較結果（compare.py 自動產生）', '',
         '這是「凍結第一階段、補訓練第二階段」的變體，**不是原版 KAPS**。規則見 PLAN 第 5 節。', '']
    s = s.sort_values(KEY).reset_index(drop=True)
    r = ref.reset_index()
    for ds in DATASETS:
        x = s[s.dataset == ds].reset_index(drop=True)
        g = x.groupby('completeness').mean(numeric_only=True)
        D = lambda c: g.loc[100, c] - g.loc[0, c]
        L += [f'## {ds}', '', f'**分數（5.4）：{level_verdict(x.T1_warm_auc - x.T0_warm_auc)}**', '']

        rows, rr = [], r[r.dataset == ds].sort_values(KEY).reset_index(drop=True)
        for w in ('warm', 'cold'):
            for m in METRICS:
                col = lambda v: x[f'{v}_{w}_{m}']
                for name, d in (('T1 − T0', col('T1') - col('T0')), ('T1 − 原 CSV', col('T1') - rr[f'T0_{w}_{m}']),
                                ('T1 − 第一階段', col('T1') - col('S1')), ('T2 − T0', col('T2') - col('T0')),
                                ('T1 − T2', col('T1') - col('T2'))):
                    rows.append({'測試': {'warm': '暖', 'cold': '冷'}[w], '指標': m, '比較': name, '平均': d.mean(),
                                 '最小': d.min(), '最大': d.max(), '大於 0': f'{int((d > 0).sum())}/{len(d)}'})
        L += [table(pd.DataFrame(rows)), '', 'RMSE 越小越好。', '']

        v, n = c1_verdict(x.T1_warm_auc, x.S1_warm_auc)
        L.append(f'- **C1 {v}**：T1 高於第一階段 {n}/15')
        a, b = D('T1_warm_auc'), D('T0_warm_auc')
        L.append(f'- **C2 {c2_verdict(a, b)}**：100%−0%，T1 {a:+.4f}（{trend(a, C2_FLAT)}），'
                 f'T0 {b:+.4f}（{trend(b, C2_FLAT)}）')
        o = others[others.dataset == ds].groupby(['completeness', 'model']).test_auc.mean().unstack()
        rank = lambda c: [int((o.loc[p] > g.loc[p, c]).sum()) + 1 for p in PCTS]
        new, old = rank('T1_warm_auc'), rank('T0_warm_auc')
        v, n = c3_verdict(new, old)
        L.append(f'- **C3 {v}**：名次 T1 {new}，T0 {old}（只有 KAPS 補訓練，僅供參考）')

        # C4：第一階段凍結，T1 與 T0 的第一階段相同
        e2 = '持平' if ds == 'eedi' else '下降'
        e1 = '上升' if ds == 'eedi' else '下降'
        lines = {'冷啟動第一階段（凍結，不會變）': c4_line(D('S1_cold_auc'), D('S1_cold_auc'), e1),
                 '冷啟動第二階段': c4_line(D('T1_cold_auc'), D('T0_cold_auc'), e2)}
        if ds == 'xes3g5m':
            lines['暖啟動第二階段'] = c4_line(D('T1_warm_auc'), D('T0_warm_auc'), '下降')
        if cold_ok:
            L.append(f'- **C4 {c4_overall(lines.values())}**：' + '；'.join(f'{k}：{v}' for k, v in lines.items()))
        else:
            L.append('- **C4 不解讀**：冷啟動檢查沒有通過')
        rows = []
        for c in ['S1_cold_auc', 'T0_cold_auc', 'T1_cold_auc', 'T2_cold_auc', 'S1_warm_auc', 'T0_warm_auc',
                  'T1_warm_auc', 'T2_warm_auc']:
            pv = x.pivot(index='seed', columns='completeness', values=c)
            rows.append({'線': c, **{f'{p}%': g.loc[p, c] for p in PCTS}, '100%−0%': D(c),
                         'C4 類別': trend(D(c), C4_FLAT),
                         '各 seed（42／123／456）': '／'.join(f'{pv.loc[q, 100] - pv.loc[q, 0]:+.4f}' for q in SEEDS)})
        L += ['', table(pd.DataFrame(rows)), '']
    L += ['## 全部 30 組', '', table(s[KEY + [f'{v}_{w}_auc' for w in ('warm', 'cold')
                                           for v in ('S1', 'T0', 'T1', 'T2')]]), '',
          '所有指標在 `all_scores.csv`。', '']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=HERE.parent / 'results_kaps_stage2_trained')
    ap.add_argument('--gates', action='store_true')
    a = ap.parse_args()
    for line in (HERE / 'ref' / 'SHA256SUMS.txt').read_text().split('\n'):
        if line:
            h, f = line.split(maxsplit=1)
            assert hashlib.sha256((HERE / 'ref' / f.lstrip('*')).read_bytes()).hexdigest() == h, f
    ms = load_meta(a.out)
    if not ms:
        sys.exit('沒有完成的結果')
    ref, others = reference()
    g = gates(ms, ref)
    print(g.T.to_string(header=False))
    print(f'\n檢查通過：主要 {g.main_ok.sum()}/{len(g)}，冷啟動 {g.cold_ok.sum()}/{len(g)}')
    if a.gates:
        print('合計分鐘：', round(sum(m['total_seconds'] for _, m in ms) / 60, 1))
        return
    want = {(d, p, s) for d in DATASETS for p in PCTS for s in SEEDS}
    if {tuple(m[k] for k in KEY) for _, m in ms} != want:
        sys.exit(f'只完成 {len(ms)}/30，不計算 T1、T2 的分數')
    if not g.main_ok.all():
        sys.exit('檢查沒有全部通過，不解讀 T1')
    s = score(ms)
    s.to_csv(a.out / 'all_scores.csv', index=False)
    g.to_csv(a.out / 'gates.csv', index=False, encoding='utf-8-sig')
    (a.out / 'COMPARE.md').write_text(report(s, ref, others, bool(g.cold_ok.all())), encoding='utf-8')
    print('寫入', a.out / 'COMPARE.md')


if __name__ == '__main__':
    main()
