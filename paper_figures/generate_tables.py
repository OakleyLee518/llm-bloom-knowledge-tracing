# -*- coding: utf-8 -*-
"""
generate_tables.py — KT3 論文修訂版表格產生器
=====================================================================
Baseline/Direct/Reflective 的效果量太小（<0.02 AUC），折線圖看不出趨勢，
改用表格呈現 mean±std 跟 Δ（相對 baseline 的變化量）。

按照 4.1（Baseline）/ 4.3（Bloom 的 Direct/Reflective 效果）的章節分工，
Baseline 跟 Direct/Reflective 拆成兩組獨立的表格，各自放在對應章節，
不共用同一張表：

  Table 1  Eedi-2020  Baseline AUC by 完整度              → 4.1
  Table 2  XES3G5M    Baseline AUC by 完整度              → 4.1
  Table 3  Eedi-2020  Direct/Reflective AUC by 完整度（含Δ）→ 4.3
  Table 4  XES3G5M    Direct/Reflective AUC by 完整度（含Δ）→ 4.3
  Table 5  Eedi-2020  Direct/Reflective Accuracy+RMSE 摘要 → 4.3
  Table 6  XES3G5M    Direct/Reflective Accuracy+RMSE 摘要 → 4.3

輸出：本資料夾下的 table1_eedi_baseline.tex ~ table6_xes_accrmse.tex
"""

from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE.parent.parent / '05_實驗程式碼' / 'experiment_result'
OUT_DIR = HERE

MODELS = ['akt', 'dkvmn', 'dkvmn_kaps', 'gikt', 'lpkt']
MODEL_LABEL = {'akt': 'AKT', 'dkvmn': 'DKVMN', 'dkvmn_kaps': 'DKVMN-KAPS',
               'gikt': 'GIKT', 'lpkt': 'LPKT'}
COMPLETENESS = [0, 25, 50, 75, 100]


def load(dataset, phase):
    return pd.read_csv(RESULT_DIR / f'{dataset}_{phase}.csv')


def fmt_delta(v):
    sign = '+' if v >= 0 else ''
    return f'{sign}{v:.4f}'


# ── 4.1 用：純 Baseline 表（不含 Bloom）───────────────────────────────
def table_baseline_only(dataset, table_num, caption, label):
    base = load(dataset, 'baseline')

    lines = [r'\begin{table}[htbp]', r'\centering',
             f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             r'\begin{tabular}{llccc}', r'\toprule',
             r'Model & Completeness & AUC & Accuracy & RMSE \\', r'\midrule']
    prev_model = None
    for model in MODELS:
        for pct in COMPLETENESS:
            sub = base[(base.model == model) & (base.completeness == pct)]
            if prev_model is not None and model != prev_model:
                lines.append(r'\addlinespace')
            prev_model = model
            auc_m, auc_s = sub.test_auc.mean(), sub.test_auc.std()
            acc_m = sub.test_accuracy.mean()
            rmse_m = sub.test_rmse.mean()
            lines.append(f'{MODEL_LABEL[model]} & {pct}\\% & '
                        f'{auc_m:.4f} $\\pm$ {auc_s:.4f} & {acc_m:.4f} & {rmse_m:.4f} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']

    fname = OUT_DIR / f'table{table_num}_{dataset}_baseline.tex'
    fname.write_text('\n'.join(lines), encoding='utf-8')
    print('saved', fname.name)


# ── 4.3 用：Direct/Reflective AUC（相對 Baseline 的 Δ，不重複顯示 Baseline 欄）──
def table_bloom_auc(dataset, table_num, caption, label):
    base = load(dataset, 'baseline')
    direct = load(dataset, 'direct')
    reflective = load(dataset, 'reflective')

    lines = [r'\begin{table}[htbp]', r'\centering',
             f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             r'\begin{tabular}{llcc}', r'\toprule',
             r'Model & Completeness & Direct AUC ($\Delta$ vs.\ Baseline) & '
             r'Reflective AUC ($\Delta$ vs.\ Baseline) \\', r'\midrule']
    prev_model = None
    for model in MODELS:
        for pct in COMPLETENESS:
            b = base[(base.model == model) & (base.completeness == pct)]['test_auc'].mean()
            d = direct[(direct.model == model) & (direct.completeness == pct)]['test_auc'].mean()
            r = reflective[(reflective.model == model) & (reflective.completeness == pct)]['test_auc'].mean()
            if prev_model is not None and model != prev_model:
                lines.append(r'\addlinespace')
            prev_model = model
            d_delta, r_delta = d - b, r - b
            d_str = f'{d:.4f} ({fmt_delta(d_delta)})'
            r_str = f'{r:.4f} ({fmt_delta(r_delta)})'
            if d_delta > 0:
                d_str = r'\textbf{' + d_str + '}'
            if r_delta > 0:
                r_str = r'\textbf{' + r_str + '}'
            lines.append(f'{MODEL_LABEL[model]} & {pct}\\% & {d_str} & {r_str} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']

    fname = OUT_DIR / f'table{table_num}_{dataset}_bloom_auc.tex'
    fname.write_text('\n'.join(lines), encoding='utf-8')
    print('saved', fname.name)


# ── 4.3 用：Direct/Reflective Accuracy+RMSE 摘要（跨完整度平均，含Δ）──────
def table_bloom_accrmse(dataset, table_num, caption, label):
    base = load(dataset, 'baseline')
    direct = load(dataset, 'direct')
    reflective = load(dataset, 'reflective')

    lines = [r'\begin{table}[htbp]', r'\centering',
             f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             r'\begin{tabular}{lcccc}', r'\toprule',
             r'Model & Direct Acc ($\Delta$) & Reflective Acc ($\Delta$) & '
             r'Direct RMSE ($\Delta$) & Reflective RMSE ($\Delta$) \\', r'\midrule']
    for model in MODELS:
        b = base[base.model == model]
        d = direct[direct.model == model]
        r = reflective[reflective.model == model]
        b_acc, d_acc, r_acc = b.test_accuracy.mean(), d.test_accuracy.mean(), r.test_accuracy.mean()
        b_rmse, d_rmse, r_rmse = b.test_rmse.mean(), d.test_rmse.mean(), r.test_rmse.mean()
        row = (f'{MODEL_LABEL[model]} & '
              f'{d_acc:.4f} ({fmt_delta(d_acc - b_acc)}) & '
              f'{r_acc:.4f} ({fmt_delta(r_acc - b_acc)}) & '
              f'{d_rmse:.4f} ({fmt_delta(d_rmse - b_rmse)}) & '
              f'{r_rmse:.4f} ({fmt_delta(r_rmse - b_rmse)}) \\\\')
        lines.append(row)
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']

    fname = OUT_DIR / f'table{table_num}_{dataset}_bloom_accrmse.tex'
    fname.write_text('\n'.join(lines), encoding='utf-8')
    print('saved', fname.name)


if __name__ == '__main__':
    # 4.1：純 Baseline
    table_baseline_only('eedi', 1, 'Baseline Performance by Q-Matrix Completeness (Eedi-2020)',
                        'tab:eedi_baseline')
    table_baseline_only('xes', 2, 'Baseline Performance by Q-Matrix Completeness (XES3G5M)',
                        'tab:xes_baseline')

    # 4.3：Bloom（Direct/Reflective）AUC，相對 Baseline 的 Δ
    table_bloom_auc('eedi', 3, 'Effect of Bloom Annotation on AUC by Q-Matrix Completeness '
                    '(Eedi-2020)', 'tab:eedi_bloom_auc')
    table_bloom_auc('xes', 4, 'Effect of Bloom Annotation on AUC by Q-Matrix Completeness '
                    '(XES3G5M)', 'tab:xes_bloom_auc')

    # 4.3：Bloom（Direct/Reflective）Accuracy + RMSE 摘要
    table_bloom_accrmse('eedi', 5, 'Effect of Bloom Annotation on Accuracy and RMSE, Averaged '
                        'over Q-Matrix Completeness (Eedi-2020)', 'tab:eedi_bloom_accrmse')
    table_bloom_accrmse('xes', 6, 'Effect of Bloom Annotation on Accuracy and RMSE, Averaged '
                        'over Q-Matrix Completeness (XES3G5M)', 'tab:xes_bloom_accrmse')

    print('\nAll tables generated in', OUT_DIR)
