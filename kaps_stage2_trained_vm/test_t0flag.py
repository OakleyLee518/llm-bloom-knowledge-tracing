# -*- coding: utf-8 -*-
"""compare_t0flag.py：只用假資料。"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import compare as C
import compare_t0flag as F
import pool
import test_stage2 as TS

ref = C.reference()[0]
X, E, B = ('xes3g5m', 'direct', 25, 123), ('eedi', 'direct', 25, 42), ('xes3g5m', 'baseline', 25, 123)


def make(tmp, edits, runs=None):
    TS.fake_results(tmp, runs or C.RUNS + C.RETRAIN, ref)
    for k, (v, d) in edits.items():
        m = pool.run_dir(tmp, k) / 'meta.json'
        x = json.loads(m.read_text(encoding='utf-8'))
        if v == 'leak':
            x['checks']['T1']['no_leak'] = False
        else:
            x['test_metrics'][v]['warm']['auc'] += d
        m.write_text(json.dumps(x), encoding='utf-8')


def run(tmp, script='compare_t0flag.py', *args):
    return subprocess.run([sys.executable, '-X', 'utf8', str(C.HERE / script), '--out', str(tmp), *args],
                          capture_output=True, text=True, encoding='utf-8')


def test_flagged_is_scored_marked_and_both_ways(tmp_path):
    make(tmp_path, {X: ('T0', .0055), E: ('T0', -.006)})
    assert run(tmp_path, 'compare.py').returncode != 0 and not (tmp_path / 'COMPARE.md').exists()   # 原規定仍拒絕
    r = run(tmp_path)
    assert r.returncode == 0, r.stderr
    t = (tmp_path / 'COMPARE.md').read_text(encoding='utf-8')
    assert t.startswith('# 重要：原始重現檢查沒有全部通過') and '**2 組沒有通過**' in t and 'nan' not in t
    s = pd.read_csv(tmp_path / 'all_scores.csv')
    assert len(s) == 90 and s.T1_warm_auc.notna().all() and (s['T0重現檢查'] == '沒過').sum() == 2
    n = pd.read_csv(tmp_path / 'sensitivity.csv')
    assert n[['組別', 'T0 沒過的', '組數']].values.tolist() == [
        ['eedi direct', '包含', 9], ['eedi direct', '排除', 8], ['eedi direct', '包含', 15], ['eedi direct', '排除', 14],
        ['xes3g5m direct', '包含', 15], ['xes3g5m direct', '排除', 14]]
    # 主體報告與 compare.py 自己產生的完全相同
    ms = C.load_meta(tmp_path)
    g = C.gates(ms, ref)
    assert t.endswith(C.report(C.score(ms), ref, C.reference()[1], True, g))
    # 排除後的平均，用另一種寫法核對
    x = s[(s.dataset == 'xes3g5m') & (s.phase == 'direct') & ~((s.completeness == 25) & (s.seed == 123))]
    assert len(x) == 14 and f'{(x.T1_warm_auc - x.T0_warm_auc).mean():+.4f}' == f"{float(n.iloc[5]['T1 − T0']):+.4f}"


@pytest.mark.parametrize('edits', [
    {}, {B: ('T0', .006)}, {X: ('S1', .001)}, {X: ('leak', 0)}, {X: ('T0', .006), E: ('leak', 0)}])
def test_refuses_everything_else(tmp_path, edits):
    make(tmp_path, edits)
    assert run(tmp_path).returncode != 0 and not (tmp_path / 'all_scores.csv').exists()


def test_refuses_unfinished(tmp_path):
    make(tmp_path, {X: ('T0', .006)}, (C.RUNS + C.RETRAIN)[:89])
    assert run(tmp_path).returncode != 0 and not (tmp_path / 'all_scores.csv').exists()
    assert run(tmp_path, 'compare_t0flag.py', '--only79').returncode == 0        # 11 個沒做完（PLAN 8.6）


def test_verdict_difference_is_shown():
    """排除後判定改變時，要寫「不同」。"""
    rows = [dict(zip(C.KEY, k), S1_warm_auc=.7, T0_warm_auc=.7, T1_warm_auc=.7 + (.03 if k == X else .0005 if k[1] == 'direct' else 0))
            for k in C.RUNS if k[0] == 'xes3g5m' and k[1] != 'reflective']
    s = pd.DataFrame(rows)
    r, same = F.sensitivity(s, s[[k == X for k in F.keys(s)]], True)
    assert list(r.B1) == ['不確定', '沒變'] and same[0][-1] == '**不同**'
