# -*- coding: utf-8 -*-
"""python -m pytest test_stage2.py -v　（用真實 checkpoint 與少數學生；不看 T1、T2 的測試分數）"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import compare as C
import train_stage2 as T
from training.trainer import KTTrainer          # original_frozen 的原版程式

HERE = Path(__file__).resolve().parent
CPU = torch.device('cpu')


def available(ds):
    try:
        T.find_ckpt(ds, 100, 42)
        return True
    except FileNotFoundError:
        return False


@pytest.fixture(scope='module', params=[
    pytest.param(d, marks=pytest.mark.skipif(not available(d), reason='這份打包沒有此資料集')) for d in T.SPECS])
def env(request):
    """真實權重 + 前 80 位學生。"""
    ds = request.param
    splits, q = T.load_splits(ds)
    assert [len(d) for d in splits] == C.SPLITS[ds]                  # 切分與舊 log 相同
    users = np.sort(splits[0]['user_id'].unique())[:80]
    small = tuple(d[d['user_id'].isin(users)].reset_index(drop=True) for d in splits)
    n, fb = T.SPECS[ds]
    m = T.create_model('dkvmn_kaps', n, fb + n, T.cfg.MODEL_CONFIGS['dkvmn_kaps'].copy(), use_bloom=False)
    m.load_state_dict(torch.load(T.find_ckpt(ds, 100, 42), map_location=CPU, weights_only=False)['model_state_dict'])
    tc = T.train_cfg(ds)
    tc['batch_size'] = 16                                            # 資料少，只為了多幾步
    sets = T.make_datasets(small, q, 100, 42, fb, tc['max_seq_len'])
    cache = {k: T.cache_stage1(m, d, 16, CPU) for k, d in sets.items()}
    return dict(ds=ds, model=m, tc=tc, sets=sets, cache=cache)


@pytest.fixture(scope='module', params=['T1', 'T2'])
def trained(request, env):
    model, log, checks = T.train_stage2(env['model'], request.param, env['cache']['train'],
                                        env['cache']['val'], env['tc'], 42, max_epochs=3)
    return request.param, model, log, checks


# ── 原程式沒變 ───────────────────────────────────────────────────────
def test_frozen_copy_matches():
    lines = (HERE / 'original_frozen' / 'SHA256SUMS.txt').read_text().split('\n')
    roots = [HERE / 'original_frozen'] + [p for p in [HERE.parent / 'kt_experiment'] if p.exists()]
    for line in filter(None, lines):
        h, f = line.split(maxsplit=1)
        for r in roots:
            assert hashlib.sha256((r / f.lstrip('*')).read_bytes()).hexdigest() == h, (r, f)


def test_training_rules():
    for ds, bs in (('eedi', 64), ('xes3g5m', 256)):
        tc = T.train_cfg(ds)
        assert [tc[k] for k in ('batch_size', 'max_seq_len', 'num_epochs', 'patience', 'lr', 'weight_decay')] \
            == [bs, 200, 100, 10, 1.4e-3, 1e-5]


# ── 快取與原版 forward 相同 ──────────────────────────────────────────
def test_stage2_forward_equals_original(env):
    m, c = env['model'].eval(), env['cache']['train']
    batch = next(iter(torch.utils.data.DataLoader(env['sets']['train'], batch_size=16)))
    with torch.no_grad():
        p, e = m(batch)
        pf, ka, ps = T.stage2_forward(m, c['ks'][:16], c['item_ids'][:16], c['mask'][:16])
    for a, b in ((p, c['p1'][:16]), (e['knowledge_states'], c['ks'][:16]), (e['problem_features'], pf),
                 (e['ka_score'], ka), (e['ps_score'], ps)):
        assert torch.equal(a, b)


# ── 訓練 ─────────────────────────────────────────────────────────────
def test_every_parameter_has_gradient(trained):
    v, _, log, checks = trained
    g = log['first_batch_grad_abs_sum']
    assert {k.split('.')[0] for k in g} == set(T.TRAINED[v])
    assert all(x > 0 for x in g.values()), g
    assert checks['all_grads_nonzero']


def test_only_intended_parts_change(env, trained):
    v, model, _, checks = trained
    old, new = env['model'].state_dict(), model.state_dict()
    for k in old:
        same = torch.equal(old[k], new[k])
        if k.split('.')[0] in T.TRAINED[v]:
            assert not same, f'{k} 沒有被訓練'
        else:
            assert same, f'{k} 不應該改變'
    assert checks['only_intended_changed'] and checks['frozen_unchanged']


def test_no_leak_after_training(trained):
    assert trained[3]['no_leak'] and T.leak_free(trained[1])


def test_leak_check_can_fail(env):
    """把 CNN 改成看得到未來，檢查必須抓到。"""
    import copy
    m = copy.deepcopy(env['model'])
    cnn = m.hierarchical_cnn
    orig = cnn.forward
    cnn.forward = lambda x: orig(torch.roll(x, -1, dims=1))
    assert not T.leak_free(m)


def test_training_is_reproducible(env):
    a, b = (T.train_stage2(env['model'], 'T1', env['cache']['train'], env['cache']['val'], env['tc'], 42, 1)[0]
            for _ in range(2))
    assert T.sha_state(a, T.STAGE2) == T.sha_state(b, T.STAGE2)


def test_loss_goes_down(trained):
    h = trained[2]['history']
    assert h[-1]['train_loss'] < h[0]['train_loss']


# ── XGBoost 與原版 fit_kaps_stage2 相同 ──────────────────────────────
@pytest.mark.parametrize('kind', ['warm', 'cold'])
def test_xgb_equals_original(env, kind):
    tr = KTTrainer.__new__(KTTrainer)            # 不呼叫 __init__，避免在 checkpoint 資料夾建資料夾
    tr.model, tr.device, tr.seed = env['model'], CPU, 42
    ld = {k: torch.utils.data.DataLoader(d, batch_size=16, shuffle=False) for k, d in env['sets'].items()}
    old = tr.fit_kaps_stage2(ld['train'], ld['cold'], warm_test_loader=ld['warm'] if kind == 'warm' else None)
    p = T.xgb_predict(env['model'], env['cache'], 16, 42)[kind]
    new = T.metrics(T.picked(env['cache'][kind], 'corrects', kind == 'warm'), p)
    for k in ('auc', 'accuracy', 'rmse'):
        assert new[k] == pytest.approx(old[k], abs=1e-7), (k, new, old)


def test_feature_count(env):
    assert T.features(env['model'], env['cache']['cold'], 16).shape[1] == 260


def test_warm_and_cold_score_same_answers(env):
    """暖、冷啟動計分的是同一批作答。"""
    a = T.picked(env['cache']['warm'], 'corrects', True), T.picked(env['cache']['warm'], 'item_ids', True)
    b = T.picked(env['cache']['cold'], 'corrects'), T.picked(env['cache']['cold'], 'item_ids')
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


# ── compare.py 的規則 ────────────────────────────────────────────────
def test_level_rules():
    f = C.level_verdict
    assert f([0.005] * 15) == '有變（變好）' and f([-0.005] * 15) == '有變（變差）'
    assert f([0.0049] * 15) == '不確定' and f([0.002] * 15) == '不確定' and f([0.0019] * 15) == '沒變'
    assert f([0.010] * 12 + [-0.001] * 3) == '有變（變好）'
    assert f([0.010] * 11 + [-0.001] * 4) == '不確定'


def test_conclusion_rules():
    assert C.c1_verdict([1] * 12 + [0] * 3, [0.5] * 15) == ('結論沒變', 12)
    assert C.c1_verdict([1] * 11 + [0] * 4, [0.5] * 15) == ('結論有變', 11)
    assert C.c2_verdict(0.006, -0.0038) == '結論有變'
    assert C.c2_verdict(-0.0052, -0.0038) == '結論沒變'              # 跨過門檻但幾乎沒動
    assert C.c2_verdict(-0.010, -0.0218) == '結論沒變'
    assert C.c3_verdict([3, 3, 3, 4, 4], [4] * 5)[0] == '結論有變'
    assert C.c3_verdict([3, 3, 4, 4, 4], [4] * 5)[0] == '結論沒變'


def test_c4_rules():
    f = C.c4_line
    assert f(-0.0040, -0.0056, '持平') == '沒變'
    assert f(0.0120, -0.0056, '持平') == '有變'                      # 第二階段變成上升
    assert f(-0.0110, -0.0056, '持平') == '有變'                     # 變成下降，差 0.0054
    assert f(-0.0101, -0.0056, '持平') == '不確定'                   # 變成下降，差 0.0045
    assert f(-0.0040, -0.0286, '下降') == '有變'
    assert f(-0.0040, -0.0120, '持平') == '無法判定'                 # T0 就對不上
    assert C.trend(0.010, C.C4_FLAT) == '上升' and C.trend(-0.010, C.C4_FLAT) == '下降'
    assert C.c4_overall(['沒變', '不確定', '有變']) == '有變' and C.c4_overall(['沒變', '不確定']) == '不確定'
    assert C.c4_overall(['沒變', '無法判定', '有變']) == '無法判定' and C.c4_overall(['沒變', '沒變']) == '沒變'


def test_reference_matches_plan():
    """PLAN 5.5、5.6 寫的現有數字與類別。"""
    ref, others = C.reference()
    g = ref.groupby(['dataset', 'completeness']).mean()
    D = lambda ds, c: g.loc[(ds, 100), c] - g.loc[(ds, 0), c]
    for ds, c, want, cat in (('eedi', 'S1_cold_auc', .0211, '上升'), ('eedi', 'T0_cold_auc', -.0056, '持平'),
                             ('xes3g5m', 'S1_cold_auc', -.0270, '下降'), ('xes3g5m', 'T0_cold_auc', -.0286, '下降'),
                             ('xes3g5m', 'T0_warm_auc', -.0218, '下降'), ('eedi', 'T0_warm_auc', -.0038, '持平')):
        assert D(ds, c) == pytest.approx(want, abs=6e-5) and C.trend(D(ds, c), C.C4_FLAT) == cat
    for ds in C.DATASETS:
        o = others[others.dataset == ds].groupby(['completeness', 'model']).test_auc.mean().unstack()
        assert [int((o.loc[p] > g.loc[(ds, p), 'T0_warm_auc']).sum()) + 1 for p in C.PCTS] == [4] * 5


# ── compare.py 整體流程（假資料）────────────────────────────────────
def fake_results(out, runs, ref, ok=True):
    """假的預測值；meta 的 S1、T0 直接抄舊 CSV。"""
    rng = np.random.default_rng(0)
    for k in runs:
        d = out / f'{k[0]}_baseline_{k[1]}pct' / f'seed_{k[2]}'
        d.mkdir(parents=True)
        y = rng.integers(0, 2, 400).astype(np.int8)
        z = {f'y_{w}': y for w in ('warm', 'cold')}
        z.update({f'{v}_{w}': np.clip(y * .2 + rng.random(400) * .8, 0, 1).astype(np.float32)
                  for v in ('S1', 'T0', 'T1', 'T2') for w in ('warm', 'cold')})
        np.savez_compressed(d / 'predictions.npz', **z)
        tm = {v: {w: {m: float(ref.loc[k][f'{v}_{w}_{m}']) for m in C.METRICS} for w in ('warm', 'cold')}
              for v in ('S1', 'T0')}
        if not ok:
            tm['S1']['warm']['auc'] += 0.0002
        ck = dict(all_grads_nonzero=True, only_intended_changed=True, frozen_unchanged=True, no_leak=True)
        (d / 'meta.json').write_text(json.dumps(dict(
            dataset=k[0], completeness=k[1], seed=k[2], tiny=False, split_sizes=C.SPLITS[k[0]],
            test_metrics=tm, checks={'T1': ck, 'T2': ck}, total_seconds=1)), encoding='utf-8')


def run_compare(out, *args):
    return subprocess.run([sys.executable, '-X', 'utf8', str(HERE / 'compare.py'), '--out', str(out), *args],
                          capture_output=True, text=True, encoding='utf-8')


def test_compare_end_to_end(tmp_path):
    ref, _ = C.reference()
    runs = [tuple(k) for k in ref.index]
    fake_results(tmp_path / 'full', runs, ref)
    r = run_compare(tmp_path / 'full')
    assert r.returncode == 0, r.stderr
    text = (tmp_path / 'full' / 'COMPARE.md').read_text(encoding='utf-8')
    assert all(text.count(f'**{c} ') == 2 for c in ('C1', 'C2', 'C3', 'C4')) and 'nan' not in text


def test_compare_refuses_early_or_failed(tmp_path):
    ref, _ = C.reference()
    runs = [tuple(k) for k in ref.index]
    fake_results(tmp_path / 'part', runs[:29], ref)
    fake_results(tmp_path / 'bad', runs, ref, ok=False)
    for name in ('part', 'bad'):
        assert run_compare(tmp_path / name).returncode != 0
        assert not (tmp_path / name / 'COMPARE.md').exists() and not (tmp_path / name / 'all_scores.csv').exists()
        assert run_compare(tmp_path / name, '--gates').returncode == 0
