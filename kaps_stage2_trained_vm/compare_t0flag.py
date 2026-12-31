# -*- coding: utf-8 -*-
"""
PLAN 8.8：有 Bloom 組別只因 T0 重現檢查沒過（暖啟動 AUC 差 > 0.005）時用的計分程式。
在看到任何 T1、T2 的測試分數之前寫好。判定函式、門檻、報告全部沿用 compare.py，沒有改。

與 compare.py 只有三個不同：
1. 只因 T0 沒過的 Bloom 組別照樣計分，並在報告開頭與表格標示。
2. 這些組別所在的 Bloom 判定（B1、B2），含它與不含它各算一次。
3. baseline 沒過，或任何其他檢查沒過，仍然拒絕計分。

  python compare_t0flag.py --out 資料夾
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

import compare as C

OTHER = ['第一階段相同_warm', '切分相同', '訓練檢查']
CELL = ['dataset', 'completeness', 'seed']


def keys(df):
    return [tuple(k) for k in df[C.KEY].itertuples(index=False)]


def flagged(g):
    """回傳只因 T0 沒過的組別；有其他問題就結束。"""
    bad = g[~g.main_ok]
    if (bad.phase == 'baseline').any() or bad['重新訓練'].any() or not bad[OTHER].all().all():
        sys.exit('有 T0 以外的檢查沒過，或 baseline 沒過，不計分\n' + bad.T.to_string())
    assert not bad['T0可接受_warm'].any()
    return bad


def judge(full, ds, ph):
    x = full[(full.dataset == ds) & (full.phase == ph)].set_index(CELL)
    if not len(x):
        return {'組數': 0, 'B1': '無法計算', 'T1 − T0': '', 'B2': '無法計算', 'Bloom 效果 T1': '', 'Bloom 效果 T0': ''}
    b = full[full.phase == 'baseline'].set_index(CELL).loc[x.index]
    e = {v: x[f'{v}_warm_auc'] - b[f'{v}_warm_auc'] for v in ('T0', 'T1')}
    d = x.T1_warm_auc - x.T0_warm_auc
    return {'組數': len(x), 'B1': C.b1_verdict(d), 'T1 − T0': f'{d.mean():+.4f}', 'B2': C.b2_verdict(e['T1'], e['T0']),
            'Bloom 效果 T1': f'{e["T1"].mean():+.4f}（{C.b2_class(e["T1"])}）',
            'Bloom 效果 T0': f'{e["T0"].mean():+.4f}（{C.b2_class(e["T0"])}）'}


def sensitivity(s, bad, retrain_ok):
    """每個受影響的 Bloom 組：含、不含 T0 沒過的組別。"""
    drop, again = set(keys(bad)), [k in C.MISSING for k in keys(s)]
    sets = {'主要（R3 原本的權重）': s[[not a for a in again]]}
    if any(again) and retrain_ok:               # 8.6：重新訓練的沒過時，補充分析本來就不判定
        sets['補充（加入重新訓練的）'] = s
    rows = []
    for ds, ph in sorted({k[:2] for k in drop}):
        for name, full in sets.items():
            if ds != 'eedi' and name.startswith('補充'):
                continue
            for how, f in (('包含', full), ('排除', full[[k not in drop for k in keys(full)]])):
                rows.append({'組別': f'{ds} {ph}', '分析': name, 'T0 沒過的': how, **judge(f, ds, ph)})
    r = pd.DataFrame(rows)
    same = [(*k, '相同' if x.B1.nunique() == 1 and x.B2.nunique() == 1 else '**不同**')
            for k, x in r.groupby(['組別', '分析'], sort=False)]
    return r, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only79', action='store_true')
    a = ap.parse_args()
    for line in (C.HERE / 'ref' / 'SHA256SUMS.txt').read_text().split('\n'):
        if line:
            h, f = line.split(maxsplit=1)
            assert hashlib.sha256((C.HERE / 'ref' / f.lstrip('*')).read_bytes()).hexdigest() == h, f
    ms = C.load_meta(a.out)
    key = lambda m: tuple(m[k] for k in C.KEY)
    if a.only79:
        ms = [x for x in ms if key(x[1]) not in C.MISSING]
    want = set(C.RUNS) if a.only79 else set(C.RUNS) | C.MISSING
    if {key(m) for _, m in ms} != want:
        sys.exit(f'只完成 {len(ms)}/{len(want)}，不計算 T1、T2 的分數')
    ref, others = C.reference()
    g = C.gates(ms, ref)
    bad = flagged(g)
    if not len(bad):
        sys.exit('T0 檢查全部通過，請用 compare.py')
    s = C.score(ms)
    retrain_ok = not a.only79 and bool(g[g['重新訓練']].retrain_ok.all())
    sens, same = sensitivity(s, bad, retrain_ok)
    n = int((~g['重新訓練']).sum())
    head = [
        '# 重要：原始重現檢查沒有全部通過', '',
        f'- PLAN 5.2、8.2 原本規定：任何一組 T0（重跑舊版）與原 CSV 的暖啟動 AUC 差超過 0.005，就不解讀 T1。',
        f'- 結果：{n} 組中有 **{len(bad)} 組沒有通過**（見下表）。其他檢查全部通過；baseline 30 組全部通過。',
        '- 使用者在 2026-12-07、**計算任何 T1、T2 測試分數之前**，決定仍然計分，並加做包含與排除的比較（PLAN 8.7、8.8）。',
        '- 判定門檻與計算方式沒有改。C1–C4 只用 baseline，不受這些組別影響。', '',
        C.table(bad[C.KEY + ['T0差_warm']].rename(columns={'T0差_warm': 'T0 − 原 CSV'})), '',
        '# 敏感度分析：包含與排除 T0 沒過的組別', '',
        '「包含」是原定的計算方式，也就是下面第二、三部分的數字。', '', C.table(sens), '',
        *(f'- {k}，{name}：包含與排除的判定{v}' for k, name, v in same), '']
    body = C.report(s, ref, others, bool(g.cold_ok.all()), g)
    s['T0重現檢查'] = ['沒過' if k in set(keys(bad)) else '通過' for k in keys(s)]
    s.loc[[k in C.MISSING for k in keys(s)], 'T0重現檢查'] = '重新訓練（PLAN 8.6）'
    s.to_csv(a.out / 'all_scores.csv', index=False, encoding='utf-8-sig')
    g.to_csv(a.out / 'gates.csv', index=False, encoding='utf-8-sig')
    sens.to_csv(a.out / 'sensitivity.csv', index=False, encoding='utf-8-sig')
    (a.out / 'COMPARE.md').write_text('\n'.join(head) + '\n' + body, encoding='utf-8')
    print('寫入', a.out / 'COMPARE.md')


if __name__ == '__main__':
    main()
