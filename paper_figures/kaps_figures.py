# -*- coding: utf-8 -*-
"""K59：用補訓練版（T1）重畫 Figure 14–16（fig15–fig17_kaps_cold_*.jpg）。
樣式照抄 06_論文撰寫/figures/generate_figures.py 的 fig_kaps_cold；只換資料來源與第二條線的圖例。
舊圖先存成 figures/*_R2.jpg（與 fig01_workflow_R2.jpg 的做法相同）。
用法（在 manuscript_R3/ 下）：python Fable_final_audit/scripts/kaps_figures.py
"""
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MS = os.path.normpath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(MS, "figures")
RES = os.path.normpath(os.path.join(MS, "..", "..", "05_實驗程式碼", "results_kaps_stage2_trained"))

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 18, 'axes.titlesize': 20, 'axes.labelsize': 18,
    'xtick.labelsize': 17, 'ytick.labelsize': 17, 'legend.fontsize': 16, 'figure.titlesize': 22,
    'axes.grid': True, 'grid.alpha': 0.3, 'axes.edgecolor': '#444444', 'axes.linewidth': 1.0,
    'lines.linewidth': 1.8, 'lines.markersize': 7})
LABEL = {'auc': 'AUC', 'accuracy': 'Accuracy', 'rmse': 'RMSE'}
LINES = [
    ('S1_cold_', dict(color='#8c564b', linestyle='-', marker='^', label='Cold Stage-1 (skill memory only)')),
    ('T1_cold_', dict(color='#d62728', linestyle='--', marker='s', label='Cold Stage-2 (KAPS XGBoost)')),
    ('T1_warm_', dict(color='#1f77b4', linestyle=':', marker='o', label='Warm-Start Stage-2 (main experiment)')),
]


def main():
    S = pd.read_csv(os.path.join(RES, "all_scores.csv"), encoding="utf-8-sig")
    S = S[S.phase == "baseline"]
    for metric, num in (("auc", 15), ("accuracy", 16), ("rmse", 17)):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
        for ax, (ds, title) in zip(axes, (("eedi", "Eedi"), ("xes3g5m", "XES3G5M"))):
            for col, st in LINES:
                ag = S[S.dataset == ds].groupby('completeness')[col + metric].agg(['mean', 'std']).reset_index()
                assert len(ag) == 5
                ax.errorbar(ag['completeness'], ag['mean'], yerr=ag['std'], markersize=5, capsize=3, linewidth=1.4, **st)
            ax.set_xlabel('Q-Matrix Completeness (%)')
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_title('%s (DKVMN-KAPS)' % title, fontsize=19.5)
        axes[0].set_ylabel(LABEL[metric])
        fig.tight_layout()
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=13, frameon=False)
        dst = os.path.join(FIG, "fig%d_kaps_cold_%s.jpg" % (num, metric))
        old = dst[:-4] + "_R2.jpg"
        if not os.path.exists(old):
            shutil.copy2(dst, old)
        tmp = dst[:-4] + "_tmp.png"
        fig.savefig(tmp, bbox_inches='tight')
        plt.close(fig)
        im = Image.open(tmp).convert("RGB")
        im.save(dst, quality=95, dpi=(300, 300))
        im.close()
        os.remove(tmp)
        print("saved", os.path.basename(dst), Image.open(dst).size)


if __name__ == "__main__":
    main()
