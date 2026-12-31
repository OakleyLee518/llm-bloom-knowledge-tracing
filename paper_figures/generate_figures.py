# -*- coding: utf-8 -*-
"""
generate_figures.py — KT3 論文修訂版圖表產生器（消融 + KAPS 冷啟動）
=====================================================================
原本 Fig12-19（Baseline/Direct/Reflective 效能比較，Eedi+XES）改成表格了
（見 ../tables/generate_tables.py）——因為 Bloom 的效果量太小（<0.02 AUC），
5 條線疊在一起看不出趨勢，表格的 mean±std/Δ 更能呈現「小但穩定」的故事。

這支腳本只留下真的有明顯視覺趨勢、值得畫圖的兩組實驗：
  Fig12-14  消融實驗（item embedding 開/關 × 完整度）AUC/Acc/RMSE
  Fig15-17  KAPS 冷啟動（cold stage1/stage2 vs warm baseline）AUC/Acc/RMSE

用法：
    python generate_figures.py

輸出：本資料夾（06_論文撰寫/figures/）下的 fig12_*.png ~ fig17_*.png
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE.parent.parent / '05_實驗程式碼' / 'experiment_result'
OUT_DIR = HERE

# 審稿人反饋：原圖字太小，這版整體字級大幅調高（base 9→13→16→18）
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.size': 18,
    'axes.titlesize': 20,
    'axes.labelsize': 18,
    'xtick.labelsize': 17,
    'ytick.labelsize': 17,
    'legend.fontsize': 16,
    'figure.titlesize': 22,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.edgecolor': '#444444',
    'axes.linewidth': 1.0,
    'lines.linewidth': 1.8,
    'lines.markersize': 7,
})

MODEL_LABEL = {'akt': 'AKT', 'dkvmn': 'DKVMN', 'dkvmn_kaps': 'DKVMN_KAPS',
               'gikt': 'GIKT', 'lpkt': 'LPKT'}
MODEL_COLOR = {'akt': '#1f77b4', 'dkvmn': '#2ca02c', 'dkvmn_kaps': '#8c564b',
               'gikt': '#17becf', 'lpkt': '#aec7e8'}

METRIC_COL = {'auc': 'test_auc', 'accuracy': 'test_accuracy', 'rmse': 'test_rmse'}
METRIC_LABEL = {'auc': 'AUC', 'accuracy': 'Accuracy', 'rmse': 'RMSE'}
DATASET_LABEL = {'eedi': 'Eedi', 'xes': 'XES3G5M'}

ABLATION_MODELS = ['akt', 'gikt', 'lpkt']
EMBED_STYLE = {
    0: dict(linestyle='-', marker='o', label_suffix='w/ Item Embedding'),
    1: dict(linestyle='--', marker='x', label_suffix='w/o Item Embedding (Ablation)'),
}


def fig_ablation(metric, fig_num):
    col = METRIC_COL[metric]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.1), sharex=True, sharey='row')
    handles, labels = None, None
    for row, dataset in enumerate(['eedi', 'xes']):
        df = pd.read_csv(RESULT_DIR / f'{dataset}_ablation_results.csv')
        for col_i, model in enumerate(ABLATION_MODELS):
            ax = axes[row, col_i]
            sub_model = df[df['model'] == model]
            for embed_flag, style in EMBED_STYLE.items():
                sub = sub_model[sub_model['no_item_embed'] == embed_flag]
                ag = sub.groupby('completeness')[col].agg(['mean', 'std']).reset_index()
                ax.errorbar(ag['completeness'], ag['mean'], yerr=ag['std'].fillna(0),
                            linestyle=style['linestyle'], marker=style['marker'],
                            color=MODEL_COLOR[model], markersize=5, capsize=3,
                            linewidth=1.4, label=style['label_suffix'])
            ax.set_xticks([0, 25, 50, 75, 100])
            if row == 1:
                ax.set_xlabel('Q-Matrix Completeness (%)')
            if col_i == 0:
                ax.set_ylabel(f'{DATASET_LABEL[dataset]}\n{METRIC_LABEL[metric]}')
            if row == 0:
                ax.set_title(MODEL_LABEL[model], fontsize=19.5)
            if row == 0 and col_i == 0:
                handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout()
    # 圖例貼齊子圖正上方（不預留大塊留白），字級跟座標軸刻度同一量級，不要比圖表本身還醒目
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.0),
               ncol=2, fontsize=14, frameon=False)
    name = f'fig{fig_num}_ablation_{metric}.png'
    fig.savefig(OUT_DIR / name, bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


COLD_LINES = {
    'cold_stage1': dict(color='#8c564b', linestyle='-', marker='^', label='Cold Stage-1 (skill memory only)'),
    'cold_stage2': dict(color='#d62728', linestyle='--', marker='s', label='Cold Stage-2 (KAPS XGBoost)'),
    'warm': dict(color='#1f77b4', linestyle=':', marker='o', label='Warm-Start Baseline (main experiment)'),
}


def fig_kaps_cold(metric, fig_num):
    stage_col = {'auc': 'auc', 'accuracy': 'acc', 'rmse': 'rmse'}[metric]
    warm_col = METRIC_COL[metric]
    # 圖放大、字級對齊 fig2 的比例（title 19.5 / legend 21），
    # 圖例移到整張圖最上方，避免蓋住左邊子圖的資料線
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    handles, labels = None, None
    for ax, dataset in zip(axes, ['eedi', 'xes']):
        cold = pd.read_csv(RESULT_DIR / f'{dataset}_kaps_cold_results.csv')
        warm = pd.read_csv(RESULT_DIR / f'{dataset}_baseline.csv')
        warm = warm[warm['model'] == 'dkvmn_kaps']

        for stage_key, col_name in [('cold_stage1', f'cold_stage1_{stage_col}'),
                                     ('cold_stage2', f'cold_stage2_{stage_col}')]:
            ag = cold.groupby('completeness')[col_name].agg(['mean', 'std']).reset_index()
            style = COLD_LINES[stage_key]
            ax.errorbar(ag['completeness'], ag['mean'], yerr=ag['std'].fillna(0),
                        color=style['color'], linestyle=style['linestyle'],
                        marker=style['marker'], markersize=5, capsize=3,
                        linewidth=1.4, label=style['label'])

        ag_warm = warm.groupby('completeness')[warm_col].agg(['mean', 'std']).reset_index()
        style = COLD_LINES['warm']
        ax.errorbar(ag_warm['completeness'], ag_warm['mean'], yerr=ag_warm['std'].fillna(0),
                    color=style['color'], linestyle=style['linestyle'],
                    marker=style['marker'], markersize=5, capsize=3,
                    linewidth=1.4, label=style['label'])

        ax.set_xlabel('Q-Matrix Completeness (%)')
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(f'{DATASET_LABEL[dataset]} (DKVMN-KAPS)', fontsize=19.5)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    axes[0].set_ylabel(METRIC_LABEL[metric])
    fig.tight_layout()
    # 圖例貼齊子圖正上方、橫排三欄（不再直排），字級跟座標軸刻度同一量級
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 1.0),
               ncol=3, fontsize=13, frameon=False)
    name = f'fig{fig_num}_kaps_cold_{metric}.png'
    fig.savefig(OUT_DIR / name, bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


if __name__ == '__main__':
    # Fig12-14: 消融實驗 (item embedding on/off)
    fig_ablation('auc', 12)
    fig_ablation('accuracy', 13)
    fig_ablation('rmse', 14)

    # Fig15-17: KAPS 冷啟動實驗 (cold stage1/stage2 vs warm baseline)
    fig_kaps_cold('auc', 15)
    fig_kaps_cold('accuracy', 16)
    fig_kaps_cold('rmse', 17)

    print('\nAll figures generated in', OUT_DIR)
