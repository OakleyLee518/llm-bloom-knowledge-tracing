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
DATA = {}


@pytest.fixture(scope='module', params=[(d, p) for d in T.SPECS for p in C.PHASES], ids=lambda x: '-'.join(x))
def env(request):
    """真實權重 + 前 80 位學生。完整度用 75%（六種條件本機都有）。"""
    ds, phase = request.param
    if ds not in DATA:
        DATA.clear()
        splits, q = T.load_splits(ds)
        assert [len(d) for d in splits] == C.SPLITS[ds]              # 切分與舊 log 相同
        DATA[ds] = splits, q
    splits, q = DATA[ds]
    users = np.sort(splits[0]['user_id'].unique())[:80]
    small = tuple(d[d['user_id'].isin(users)].reset_index(drop=True) for d in splits)
    m, _ = T.load_model(ds, phase, 75, 42, CPU)
    tc = T.train_cfg(ds)
    tc['batch_size'] = 16                                            # 資料少，只為了多幾步
    sets = T.make_datasets(small, q, 75, 42, T.SPECS[ds][1], tc['max_seq_len'], T.load_labels(ds, phase))
    cache = {k: T.cache_stage1(m, d, 16, CPU) for k, d in sets.items()}
    if phase != 'baseline':
        assert len(cache['train']['bloom_levels'][cache['train']['mask'] == 1].unique()) > 1
    return dict(ds=ds, phase=phase, model=m, tc=tc, sets=sets, cache=cache)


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
        pf, ka, ps = T.stage2_forward(m, *(c[k][:16] for k in ('ks', 'item_ids', 'bloom_levels', 'mask')))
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


def test_b_rules():
    """8.3、8.4。n＝15 時 B1 必須與 5.4 完全相同。"""
    rng = np.random.default_rng(0)
    for _ in range(3000):
        d = rng.normal(rng.uniform(-.01, .01), rng.choice([.001, .004, .01]), 15)
        assert C.b1_verdict(d) == C.level_verdict(d)
    assert [C.need(n) for n in (9, 10, 15)] == [8, 8, 12]
    assert C.b1_verdict([.01] * 8 + [-.001]) == '有變（變好）' and C.b1_verdict([.01] * 7 + [-.001] * 2) == '不確定'
    f = C.b2_verdict
    assert f([.001] * 15, [.0005] * 15) == '沒變' and f([.008] * 15, [.001] * 15) == '有變'
    assert f([.003] * 15, [.001] * 15) == '不確定' and f([-.006] * 15, [.001] * 15) == '有變'


def test_run_list():
    """79 個＝本機有權重的全部。"""
    assert len(C.RUNS) == len(set(C.RUNS)) == 79 and not set(C.RUNS) & C.MISSING and len(C.MISSING) == 11
    assert sum(r[1] == 'baseline' for r in C.RUNS) == 30
    assert all(T.find_ckpt(*r).exists() for r in C.RUNS)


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
    ref = ref.xs('baseline', level='phase')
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
        d = out / f'{k[0]}_{k[1]}_{k[2]}pct' / f'seed_{k[3]}'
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
            dataset=k[0], phase=k[1], completeness=k[2], seed=k[3], tiny=False, retrained={'seconds': 1} if k in C.MISSING else None, split_sizes=C.SPLITS[k[0]],
            test_metrics=tm, checks={'T1': ck, 'T2': ck}, total_seconds=1)), encoding='utf-8')


def run_compare(out, *args):
    return subprocess.run([sys.executable, '-X', 'utf8', str(HERE / 'compare.py'), '--out', str(out), *args],
                          capture_output=True, text=True, encoding='utf-8')


def test_compare_end_to_end(tmp_path):
    ref, _ = C.reference()
    runs = C.RUNS + C.RETRAIN
    fake_results(tmp_path / 'full', runs, ref)
    r = run_compare(tmp_path / 'full')
    assert r.returncode == 0, r.stderr
    text = (tmp_path / 'full' / 'COMPARE.md').read_text(encoding='utf-8')
    assert all(text.count(f'**{c} ') == 2 for c in ('C1', 'C2', 'C3', 'C4')) and 'nan' not in text
    assert all(text.count(f'**{c} ') == 6 for c in ('B1', 'B2')) and '不判定' not in text


def test_compare_refuses_early_or_failed(tmp_path):
    ref, _ = C.reference()
    runs = C.RUNS + C.RETRAIN
    fake_results(tmp_path / 'part', runs[:89], ref)
    fake_results(tmp_path / 'bad', runs, ref, ok=False)
    for name in ('part', 'bad'):
        assert run_compare(tmp_path / name).returncode != 0
        assert not (tmp_path / name / 'COMPARE.md').exists() and not (tmp_path / name / 'all_scores.csv').exists()
        assert run_compare(tmp_path / name, '--gates').returncode == (0 if name == 'part' else 3)


def test_compare_only79_and_retrain_gate(tmp_path):
    ref, _ = C.reference()
    fake_results(tmp_path / 'r', C.RUNS + C.RETRAIN[:10], ref)
    assert run_compare(tmp_path / 'r').returncode != 0                    # 缺 1 個：預設不計分
    assert run_compare(tmp_path / 'r', '--only79').returncode == 0
    a = (tmp_path / 'r' / 'COMPARE.md').read_text(encoding='utf-8')
    assert '補充分析沒有做' in a and len(__import__('pandas').read_csv(tmp_path / 'r' / 'all_scores.csv')) == 79
    fake_results(tmp_path / 'r', C.RETRAIN[10:], ref)
    f = tmp_path / 'r' / 'eedi_direct_0pct' / 'seed_42' / 'meta.json'
    m = json.loads(f.read_text(encoding='utf-8'))
    m['test_metrics']['S1']['warm']['auc'] += 0.006                       # 重新訓練差太多
    f.write_text(json.dumps(m), encoding='utf-8')
    assert run_compare(tmp_path / 'r').returncode == 0
    b = (tmp_path / 'r' / 'COMPARE.md').read_text(encoding='utf-8')
    assert b.count('不判定**') == 4
    cut = lambda t: t[:t.index('# 三、')]
    assert cut(a) == cut(b)                                               # 主要分析完全不受 11 個影響


def test_retrain_uses_original_procedure(tmp_path):
    """少數學生、2 epoch：與直接照 run_grid 的步驟跑原版 KTTrainer 完全相同，而且能接到第二階段。"""
    import pandas as pd
    import retrain_stage1 as R
    from models.base import get_dataloaders
    from utils.bloom_utils import merge_bloom_labels
    splits, q = T.load_splits('eedi')
    users = np.sort(splits[0]['user_id'].unique())[:60]
    small = tuple(d[d['user_id'].isin(users)].reset_index(drop=True) for d in splits)
    run = C.RETRAIN[0]
    path, info = R.retrain(*run, small, q, tmp_path / 'a', num_epochs=2)
    assert R.retrain(*run, small, q, tmp_path / 'a', num_epochs=2)[1] == info        # 不會重複訓練
    ds, ph, pct, seed = run
    torch.manual_seed(seed); np.random.seed(seed)
    lab = T.load_labels(ds, ph)
    tr, vl, te = (T.prepare_data(merge_bloom_labels(d.copy(), lab), T.mask_qmatrix(q, pct, seed=seed),
                                 fallback_offset=1000) for d in small)
    tc = dict(T.train_cfg(ds), checkpoint_dir=str(tmp_path / 'b'), num_epochs=2)
    tl, vlo, _ = get_dataloaders(tr, vl, te, batch_size=64, max_seq_len=200, use_bloom=True)
    t = KTTrainer(T.create_model('dkvmn_kaps', 948, 1948, T.cfg.MODEL_CONFIGS['dkvmn_kaps'].copy(), use_bloom=True),
                  'dkvmn_kaps', f'{ds}_{ph}', pct, seed, tc)
    t.fit(tl, vlo)
    load = lambda p: torch.load(p, weights_only=False)['model_state_dict']
    a, b = load(path), load(tmp_path / 'b' / path.relative_to(tmp_path / 'a'))
    assert all(torch.equal(a[k], b[k]) for k in b)
    T.run_one(*run, small, q, tmp_path / 'out', CPU, tiny=True, max_epochs=1, retrained=(path, info))
    d = tmp_path / 'out' / 'eedi_direct_0pct' / 'seed_42'
    assert json.loads((d / 'meta.json').read_text(encoding='utf-8'))['retrained'] == info
    assert all(torch.equal(load(d / 'stage1_retrained.pth')[k], a[k]) for k in a)
