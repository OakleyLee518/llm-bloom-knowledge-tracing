# -*- coding: utf-8 -*-
"""
generate_llm_figures.py — KT3 論文修訂版圖表產生器（Fig 1-11：LLM 標註分析）
=====================================================================
這次標註是重新跑過的（3 模型：GPT-4o / Gemini Flash / Claude Sonnet，
direct + reflective 各 3 runs），且 Claude 這次自洽率反而最高、也被納入
reflective 多數決 —— 跟原論文「排除 Claude」的敘述不同，圖表照新資料呈現。

資料來源：
  05_實驗程式碼/annotation_results/{direct,reflective}/{model}_run{1,2,3}/batch_*.json
  04_資料集與Q-Matrix/bloom_labels/{direct,reflective}_majority.csv

用法：
    python generate_llm_figures.py

輸出：本資料夾下的 fig01_*.png ~ fig11_*.png
"""

import json
import glob
import re
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
ANNOT_DIR = HERE.parent.parent / '05_實驗程式碼' / 'annotation_results'
LABEL_DIR = HERE.parent.parent / '04_資料集與Q-Matrix' / 'bloom_labels'
OUT_DIR = HERE

# 審稿人反饋：字太小 → 全面調高字級（Fig2-11 之前字級不夠大，這次比照 Fig1 加大；後再整體加大一輪 17→20→23）
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'font.size': 23,
    'axes.titlesize': 25,
    'axes.labelsize': 23,
    'xtick.labelsize': 21,
    'ytick.labelsize': 21,
    'legend.fontsize': 21,
    'figure.titlesize': 28,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

MODELS = ['gpt4o', 'gemini', 'claude']
MODEL_LABEL = {'gpt4o': 'GPT-4o', 'gemini': 'Gemini Flash', 'claude': 'Claude Sonnet'}
# 沿用原論文的 skyblue / mediumseagreen / lightsalmon 配色家族
RUN_COLOR = {1: 'skyblue', 2: 'mediumseagreen', 3: 'lightsalmon'}
MODEL_COLOR = {'gpt4o': 'lightsalmon', 'gemini': 'mediumseagreen', 'claude': 'skyblue'}

# 實際標註用的是 Anderson & Krathwohl (2001) 六層級量表；Create(6) 在真實資料中
# 從未被任何模型標記過，但仍畫出來（0 筆），避免讀者誤以為漏掉這個類別
BLOOM_NAMES = {1: 'Remember', 2: 'Understand', 3: 'Apply',
               4: 'Analyze', 5: 'Evaluate', 6: 'Create'}
LEVELS = [1, 2, 3, 4, 5, 6]
LEVEL_TICK_LABELS = [f'{l}\n{BLOOM_NAMES[l]}' for l in LEVELS]
LEVEL_NAMES_ONLY = [BLOOM_NAMES[l] for l in LEVELS]


# ── 資料載入 ──────────────────────────────────────────────────────────
def load_run(phase, model, run, reflective):
    path = ANNOT_DIR / phase / f'{model}_run{run}'
    items = {}
    extra = {}
    for f in sorted(glob.glob(str(path / 'batch_*.json'))):
        for rec in json.load(open(f, encoding='utf-8')):
            iid = int(rec['item_id'])
            lvl = rec['final_bloom_level'] if reflective else rec['bloom_level']
            items[iid] = lvl
            if reflective:
                extra[iid] = rec.get('reflection', {})
    return items, extra


def load_all(phase, reflective):
    """回傳 {model: {run: {item_id: level}}}，reflective 時另回傳 reflection dict"""
    data, reflections = {}, {}
    for m in MODELS:
        data[m] = {}
        for r in (1, 2, 3):
            items, extra = load_run(phase, m, r, reflective)
            data[m][r] = items
            if reflective:
                reflections[(m, r)] = extra
    return data, reflections


def agreement_category(levels_3):
    """3 個值 → 'full'(3/3) / 'partial'(2/3) / 'no'(0/3，三個都不同)"""
    c = Counter(levels_3)
    top = c.most_common(1)[0][1]
    if top == 3:
        return 'full'
    elif top == 2:
        return 'partial'
    else:
        return 'no'


def model_majority(runs_dict):
    """runs_dict: {1:{iid:lvl},2:...,3:...} → {iid: majority_level(3 runs)}"""
    keys = runs_dict[1].keys()
    out = {}
    for k in keys:
        votes = [runs_dict[r][k] for r in (1, 2, 3)]
        out[k] = Counter(votes).most_common(1)[0][0]
    return out


# ── Fig 1：整體實驗流程總覽圖 ─────────────────────────────────────────
# R3：消融實驗實際用暖啟動（run_ablation.py 的 warm_test），只有 KAPS 是冷啟動。
# 修訂重點：消融實驗與 KAPS 冷啟動都是 use_bloom=False，直接從
# 「Q-Matrix Completeness Masking」分支出去，跟 Bloom 標註流程是平行的
# 三條路線，不是接在 Bloom 後面。這版把三條路線都畫出來，並在每個終端
# 節點標示協定（Warm-Start/Predict-Current vs Cold-Start）跟對應 RQ，
# 讓審稿人一眼看懂整個實驗設計。
def box(ax, xc, yc, w, h, text, fontsize=12.1, fontweight='normal',
        facecolor='white', edgecolor='black', linestyle='solid', linewidth=1.4):
    b = FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                       boxstyle='round,pad=0.08',
                       linewidth=linewidth, edgecolor=edgecolor,
                       facecolor=facecolor, linestyle=linestyle)
    ax.add_patch(b)
    ax.text(xc, yc, text, ha='center', va='center', fontsize=fontsize,
            fontweight=fontweight, linespacing=1.3)
    return b


def arrow(ax, x0, y0, x1, y1, label=None, label_dx=0.15, fontsize=10.9,
          linestyle='solid', color='black', lw=1.6, connectionstyle=None):
    props = dict(arrowstyle='->', lw=lw, linestyle=linestyle, color=color)
    if connectionstyle:
        props['connectionstyle'] = connectionstyle
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=props)
    if label:
        ax.text((x0 + x1) / 2 + label_dx, (y0 + y1) / 2, label,
                ha='left', va='center', fontsize=fontsize, style='italic', color=color)


def fig01_workflow():
    """主線（Input -> Q-matrix masking -> Bloom 標註 -> 主實驗 -> RQ2/RQ4）置左、
    佔主要視覺重量；消融與 KAPS 冷啟動是兩條並排、獨立的補充分支，各自從
    Q-matrix masking 用「短」虛線箭頭分出去，垂直往下走，不跟主線的長箱子交叉。
    字級整體放大一級（審稿人反饋字太小），密集文字的箱子同步加高避免溢出。"""
    # 審稿人反饋 + 使用者提醒：\includegraphics[width=\linewidth] 是「以寬度」縮放，
    # 圖越寬縮得越兇、字就越小；反之圖可以「長」（高）不受此限。所以這版把橫向
    # 寬度盡量壓窄（figsize 寬度從 23→17），高度不夠就往下延伸，字級同時再放大。
    fig, ax = plt.subplots(figsize=(17, 16.5))
    ax.set_xlim(0, 23.5)
    ax.set_ylim(-1.0, 16.8)
    ax.axis('off')

    MX = 5.8   # 主線 x 中心
    MW = 10.5  # 主線箱子寬度
    AX = 14.2  # 補充分支 A（消融）x 中心
    BX = 20.0  # 補充分支 B（KAPS 冷啟動）x 中心
    SW = 5.3   # 補充分支箱子寬度

    # 統一間距：每個箱子之間 arrow 間隔都是 GAP=0.5；字級再放大一級並加高文字密集的箱子
    GAP = 0.5
    y1, h1 = 15.55, 1.3   # Input Datasets
    y2, h2 = 13.825, 1.15  # Q-matrix masking
    y3, h3 = 11.45, 2.6   # LLM Bloom Annotation
    y4, h4 = 9.15, 1.0    # RQ1
    y5, h5 = 7.575, 1.15  # Bloom-Enhanced Labels
    y6, h6 = 5.15, 2.7    # Main KT Experiment
    # R3（Reviewer 1 #4）：RQ2 + RQ4 改成與正文一字不差的完整句子 → 4 行，箱子加高
    h7 = 2.0
    y7 = y6 - h6 / 2 - GAP - h7 / 2  # RQ2 + RQ4

    # 主線 Row 1：輸入資料集
    # R3（Reviewer 1 #9）：XES3G5M 改標實驗實際使用的 769 個葉節點技能，與 Table 3 一致
    box(ax, MX, y1, MW, h1,
        'Input Datasets\nEedi-2020 (57 skills, 948 items)  ·  XES3G5M (769 skills, 7,652 items)',
        fontsize=14.4)

    # 主線 Row 2：Q-matrix masking（共同基底，補充分支從這裡分出去）
    arrow(ax, MX, y1 - h1 / 2, MX, y2 + h2 / 2)
    box(ax, MX, y2, MW, h2,
        'Q-Matrix Completeness Masking\n(0% / 25% / 50% / 75% / 100%)',
        fontsize=14.4)

    # 主線 Row 3：LLM Bloom 標註（只有 2 個階段：Direct、Reflective；
    # 「結構化反思」是產生 Reflective 標註所用的手法，不是第三個獨立階段）
    arrow(ax, MX, y2 - h2 / 2, MX, y3 + h3 / 2)
    box(ax, MX, y3, MW, h3,
        'LLM-Based Bloom Annotation\nGPT-4o + Gemini Flash + Claude Sonnet\n'
        'Direct Annotation → Reflective Annotation\n'
        '(via structured reflection prompts)\n'
        '(Self-Consistency · Plurality Vote ×3 Runs · Inter-Model κ)',
        fontsize=14.4, fontweight='bold')

    # 主線 Row 3.5：RQ1（標註本身的分析結果）
    arrow(ax, MX, y3 - h3 / 2, MX, y4 + h4 / 2)
    box(ax, MX, y4, MW, h4,
        'RQ1: How consistent are LLM-generated Bloom-level\nannotations within and across models\nunder direct and reflective prompting?',
        fontsize=14.1, fontweight='bold', facecolor='#dff0d8')

    # 主線 Row 4：Bloom-Enhanced Labels
    arrow(ax, MX, y4 - h4 / 2, MX, y5 + h5 / 2)
    box(ax, MX, y5, MW, h5,
        'Bloom-Enhanced Labels (9-vote plurality: 3 models × 3 runs)\n'
        'merged as auxiliary cognitive-level feature',
        fontsize=14.4)

    # 主線 Row 5：主實驗
    arrow(ax, MX, y5 - h5 / 2, MX, y6 + h6 / 2)
    box(ax, MX, y6, MW, h6,
        'Main KT Experiment\nDKVMN · AKT · GIKT · LPKT · DKVMN-KAPS\n'
        'Baseline vs. Direct vs. Reflective\n'
        '× 5 completeness × 3 seeds × {Eedi, XES3G5M}\n'
        '[Train/Val: standard · Test: Warm-Start + Predict-Current]',
        fontsize=14.1, facecolor='#eef6ff')

    # 主線 Row 6：對應 RQ
    arrow(ax, MX, y6 - h6 / 2, MX, y7 + h7 / 2)
    box(ax, MX, y7, MW, h7,
        'RQ2: Can Bloom-level annotations improve knowledge tracing\n'
        'performance when the Q-matrix is incomplete?\n'
        'RQ4: Does the benefit of Bloom-level annotations generalize\n'
        'to a dataset with different skill granularity?',
        fontsize=13.2, fontweight='bold', facecolor='#dff0d8')

    # ── 補充分支：Q-matrix masking 分出一個「共用」的 RQ3 綠色框，
    #    再從 RQ3 框往下分成 A / B 兩個獨立補充實驗。
    #    R3（Reviewer 1 #11 箭頭錯置）：舊版用 angle connectionstyle 轉彎箭頭，起點落在
    #    Q-matrix 框「內部」，轉角處留下殘點與沒有箭頭的短線。改成全部用直線段：
    #    從 Q-matrix 框右緣水平拉出 → 在 RQ3 框中央正上方轉直角向下；
    #    RQ3 框加寬到同時蓋住 A、B 兩欄，再從框底直接垂直箭頭進入 A、B。
    #    R3（Reviewer 1 #4）：A / B 底下的小框不再各自寫一個「RQ3: ...?」問句
    #    （否則圖上有三個不同版本的 RQ3），改成標示它們支撐 RQ3 的哪個面向。
    BR = '#8c564b'
    PAD = 0.08                                            # FancyBboxPatch 的 round pad
    rqy, rqh = y2 - GAP - 1.3 / 2, 1.3
    sy1, sh1 = rqy - rqh / 2 - GAP - 2.8 / 2, 2.8        # 補充分支 box1（A/B 各自）
    sy2, sh2 = sy1 - sh1 / 2 - GAP - 1.4 / 2, 1.4        # A/B 各自的小結論框（3 行字）
    RQX = (AX + BX) / 2
    RQW = (BX - AX) + SW                                  # RQ3 框橫跨 A、B 兩欄

    # Q-matrix 框右緣 → 水平 → RQ3 框正上方 → 垂直向下進入 RQ3 框
    x_start = MX + MW / 2 + PAD
    ax.plot([x_start, RQX], [y2, y2], linestyle='dashed', color=BR, lw=1.3)
    arrow(ax, RQX, y2, RQX, rqy + rqh / 2 + PAD, linestyle='dashed', color=BR, lw=1.3)
    box(ax, RQX, rqy, RQW, rqh,
        'RQ3: Is the effect of Q-matrix completeness consistent\n'
        'across knowledge tracing models?',
        fontsize=14.1, fontweight='bold', facecolor='#dff0d8',
        edgecolor=BR, linestyle='dashed')

    for col_x, box1, rq_txt in [
        (AX,
         'Supplementary Exp. A\nItem-Embedding Ablation\nAKT / GIKT / LPKT\n'
         'embed ON vs. OFF\n[Warm-Start · No Bloom]\n{Eedi, XES3G5M}',
         'Supports RQ3:\nrole of item embeddings'),
        (BX,
         'Supplementary Exp. B\nDKVMN-KAPS Cold-Start\nStage-1 (skill memory)\n'
         '→ Stage-2 (XGBoost)\n[Cold-Start · No Bloom]\n{Eedi, XES3G5M}',
         'Supports RQ3:\nindependent memory-based\narchitecture'),
    ]:
        arrow(ax, col_x, rqy - rqh / 2 - PAD, col_x, sy1 + sh1 / 2 + PAD,
              linestyle='dashed', color=BR, lw=1.3)
        box(ax, col_x, sy1, SW, sh1, box1, fontsize=13.6,
            fontweight='bold', edgecolor=BR, linestyle='dashed')

        arrow(ax, col_x, sy1 - sh1 / 2 - PAD, col_x, sy2 + sh2 / 2 + PAD,
              linestyle='dashed', color=BR, lw=1.3)
        box(ax, col_x, sy2, SW, sh2, rq_txt, fontsize=13.6,
            fontweight='bold', facecolor='#dff0d8', edgecolor=BR, linestyle='dashed')

    # 圖例：搬到補充分支下方的空白區（跟 A 欄位左緣對齊）
    legend_x0 = AX - SW / 2
    legend_y = sy2 - sh2 / 2 - 1.3
    arrow(ax, legend_x0, legend_y, legend_x0 + 1.4, legend_y, lw=1.6)
    ax.text(legend_x0 + 1.6, legend_y, 'Main pipeline (uses Bloom, warm-start)',
            fontsize=14.9, va='center', ha='left')
    arrow(ax, legend_x0, legend_y - 0.85, legend_x0 + 1.4, legend_y - 0.85,
          linestyle='dashed', color='#8c564b', lw=1.3)
    ax.text(legend_x0 + 1.6, legend_y - 0.85,
            'Supplementary experiment branch (no Bloom)',
            fontsize=14.9, va='center', ha='left')
    box(ax, legend_x0 + 0.7, legend_y - 1.7, 1.0, 0.46, '', facecolor='#dff0d8', linewidth=1.0)
    ax.text(legend_x0 + 1.6, legend_y - 1.7, 'Research question addressed at this node',
            fontsize=14.9, va='center', ha='left')

    ax.set_ylim(y7 - h7 / 2 - 0.4, 16.8)   # R3：去掉底部多餘空白
    fig.tight_layout()
    # R3：裁掉四周空白，避免 \includegraphics 依寬度縮放時字被縮小
    fig.savefig(OUT_DIR / 'fig01_workflow.png', bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    print('saved fig01_workflow.png')


def fig01_workflow_zh():
    """fig01_workflow 的中文對照版，方便跟英文版比對排版與內容。"""
    fig, ax = plt.subplots(figsize=(19, 12))
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 15.5)
    ax.axis('off')

    MX = 6.6
    MW = 11.6
    AX = 16.6
    BX = 22.4
    SW = 5.6

    box(ax, MX, 14.6, MW, 1.1,
        '輸入資料集\nEedi-2020（57 個技能，948 題）　·　XES3G5M（1,175 個知識點）',
        fontsize=12.6, fontweight='bold')

    arrow(ax, MX, 14.6 - 0.55, MX, 13.25 + 0.5)
    box(ax, MX, 13.25, MW, 1.0,
        'Q-matrix 完整度遮蔽（0% / 25% / 50% / 75% / 100%）',
        fontsize=12.4)

    # 只有 2 個階段：直接標註、反思標註；「結構化反思」是產生反思標註的手法，不是第三階段
    arrow(ax, MX, 13.25 - 0.5, MX, 11.55 + 1.0)
    box(ax, MX, 11.55, MW, 2.0,
        'LLM Bloom 認知層級標註\nGPT-4o + Gemini Flash + Claude Sonnet\n'
        '直接標註 → 反思標註\n（透過結構化反思提示產生）\n'
        '（自洽率 · 相對多數決 ×3 次 · 跨模型 Kappa）',
        fontsize=10.7, fontweight='bold')

    # RQ1：標註本身的分析結果
    arrow(ax, MX, 11.55 - 1.0, MX, 10.05 + 0.4)
    box(ax, MX, 10.05, MW, 0.8,
        'RQ1：LLM 產生的 Bloom 標註穩不穩定？\n跨模型之間是否一致？',
        fontsize=10.7, fontweight='bold', facecolor='#dff0d8')

    arrow(ax, MX, 10.05 - 0.4, MX, 8.7 + 0.5)
    box(ax, MX, 8.7, MW, 1.0,
        'Bloom 增強標籤（9 票相對多數決：3 模型 × 3 次）\n'
        '合併為額外的認知層級特徵',
        fontsize=10.9)

    arrow(ax, MX, 8.7 - 0.5, MX, 6.45 + 1.0)
    box(ax, MX, 6.45, MW, 2.1,
        '主實驗\nDKVMN · AKT · GIKT · LPKT · DKVMN-KAPS\n'
        'Baseline vs. Direct vs. Reflective\n'
        '× 5 個完整度 × 3 個 seed × {Eedi, XES3G5M}\n'
        '［訓練/驗證：標準流程 · 測試：暖啟動 + Predict-Current］',
        fontsize=10.3, facecolor='#eef6ff')

    arrow(ax, MX, 6.45 - 1.0, MX, 4.55 + 0.5)
    box(ax, MX, 4.55, MW, 1.0,
        'RQ2：Bloom 能否補足不完整的 Q-matrix？\n'
        'RQ4：這個效益能否推廣到不同資料集？',
        fontsize=11.3, fontweight='bold', facecolor='#dff0d8')

    # 補充分支：只放「做什麼」+「回答哪個 RQ」，不放結果（這是實驗設計圖）
    branch_from = (MX + MW / 2 - 0.4, 13.25)
    first_row_y = 11.95

    for col_x, box1, rq_txt in [
        (AX,
         '補充實驗 A\nItem-Embedding 消融\nAKT / GIKT / LPKT\n'
         'embedding 保留 vs. 移除\n［暖啟動 · 無 Bloom］\n{Eedi, XES3G5M}',
         '→ RQ3：Q-matrix 完整度的敏感度，\n是否受 item embedding 影響？'),
        (BX,
         '補充實驗 B\nDKVMN-KAPS 冷啟動\nStage-1（技能記憶）\n'
         '→ Stage-2（XGBoost）\n［冷啟動 · 無 Bloom］\n{Eedi, XES3G5M}',
         '→ RQ3：這個現象在另一個獨立的\n記憶型模型上是否成立？'),
    ]:
        arrow(ax, branch_from[0], branch_from[1], col_x, first_row_y + 1.05,
              linestyle='dashed', color='#8c564b', lw=1.3,
              connectionstyle='angle,angleA=0,angleB=90,rad=12')
        box(ax, col_x, first_row_y, SW, 2.1, box1, fontsize=10.1,
            fontweight='bold', edgecolor='#8c564b', linestyle='dashed')

        arrow(ax, col_x, first_row_y - 1.05, col_x, 9.9 + 0.45,
              linestyle='dashed', color='#8c564b', lw=1.3)
        box(ax, col_x, 9.9, SW, 0.9, rq_txt, fontsize=10.1,
            fontweight='bold', facecolor='#dff0d8', edgecolor='#8c564b', linestyle='dashed')

    ax.text((AX + BX) / 2, first_row_y + 1.45, '補充實驗分支（彼此獨立）',
            fontsize=10.3, style='italic', color='#8c564b', ha='center')

    legend_x0, legend_y = MX - MW / 2, 2.4
    arrow(ax, legend_x0, legend_y, legend_x0 + 1.4, legend_y, lw=1.6)
    ax.text(legend_x0 + 1.6, legend_y, '主線（使用 Bloom，暖啟動）',
            fontsize=11.5, va='center', ha='left')
    arrow(ax, legend_x0, legend_y - 0.7, legend_x0 + 1.4, legend_y - 0.7,
          linestyle='dashed', color='#8c564b', lw=1.3)
    ax.text(legend_x0 + 1.6, legend_y - 0.7,
            '補充實驗分支（無 Bloom）',
            fontsize=11.5, va='center', ha='left')
    box(ax, legend_x0 + 0.7, legend_y - 1.4, 1.0, 0.4, '', facecolor='#dff0d8', linewidth=1.0)
    ax.text(legend_x0 + 1.6, legend_y - 1.4, '此節點對應回答的研究問題',
            fontsize=11.5, va='center', ha='left')

    fig.suptitle('圖 1．整體實驗流程\n'
                '主線（Bloom 標註 → KT 實驗）；Item-Embedding 消融與 DKVMN-KAPS 冷啟動為補充分支',
                fontsize=14.9, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / 'fig01_workflow_zh.png')
    plt.close(fig)
    print('saved fig01_workflow_zh.png')


# ── Fig 2：Direct 標註 3x3 分布圖 ─────────────────────────────────────
def fig02_direct_distributions():
    data, _ = load_all('direct', reflective=False)
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    for row, m in enumerate(MODELS):
        for col, r in enumerate((1, 2, 3)):
            ax = axes[row, col]
            vals = list(data[m][r].values())
            counts = [vals.count(l) for l in LEVELS]
            ax.bar(LEVELS, counts, color=RUN_COLOR[r], edgecolor='black', linewidth=0.6)
            ax.set_title(f'{MODEL_LABEL[m]} - Run {r}', fontsize=19.5)
            ax.set_xticks(LEVELS)
            if row == 2:
                ax.set_xticklabels(LEVEL_NAMES_ONLY, fontsize=13, rotation=30, ha='right')
                ax.set_xlabel('Bloom Level')
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel('Count')
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig02_direct_distributions.png')
    plt.close(fig)
    print('saved fig02_direct_distributions.png')


# ── Fig 3：Direct 自洽率 (Full/Partial/No) ───────────────────────────
def fig_selfconsistency(phase, reflective, fig_name, fig_title):
    data, _ = load_all(phase, reflective=reflective)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    y_pos = list(range(len(MODELS)))
    cat_colors = {'full': 'mediumseagreen', 'partial': 'lightsalmon', 'no': 'skyblue'}
    cat_labels = {'full': 'Full Agreement (3/3)', 'partial': 'Partial Agreement (2/3)',
                  'no': 'No Agreement (0/3)'}

    for i, m in enumerate(MODELS):
        keys = data[m][1].keys()
        cats = [agreement_category([data[m][r][k] for r in (1, 2, 3)]) for k in keys]
        n = len(cats)
        pct = {c: cats.count(c) / n * 100 for c in ('full', 'partial', 'no')}
        left = 0
        for c in ('full', 'partial', 'no'):
            ax.barh(i, pct[c], left=left, color=cat_colors[c],
                    edgecolor='black', linewidth=0.5,
                    label=cat_labels[c] if i == 0 else None)
            left += pct[c]

    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABEL[m] for m in MODELS])
    ax.set_xlabel('Percentage (%)')
    ax.set_xlim(0, 100)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=3, fontsize=17.2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / fig_name, bbox_inches='tight')
    plt.close(fig)
    print('saved', fig_name)


# ── Fig 4 / Fig 11：多數決後最終分布（直接讀 majority csv）─────────────
def fig_majority_distribution(csv_name, fig_name, fig_title, color='skyblue'):
    df = pd.read_csv(LABEL_DIR / csv_name)
    raw_counts = df['bloom_level'].value_counts()
    # 對齊完整六層級，未出現的層級（目前只有 Create）畫成 0，而不是直接省略該類別
    counts = pd.Series({lvl: raw_counts.get(lvl, 0) for lvl in LEVELS})
    fig, ax = plt.subplots(figsize=(11, 6.5))
    bars = ax.bar(LEVELS, counts.values, color=color, edgecolor='black', linewidth=0.7)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + max(counts.values) * 0.01,
                str(v), ha='center', va='bottom', fontsize=17.2, fontweight='bold')
    ax.set_xticks(LEVELS)
    ax.set_xticklabels(LEVEL_TICK_LABELS, fontsize=15)
    ax.set_xlabel('Bloom Level')
    ax.set_ylabel('Count')
    fig.tight_layout()
    fig.savefig(OUT_DIR / fig_name)
    plt.close(fig)
    print('saved', fig_name)


# ── Fig 5：Reflective 調整後 3x3 分布圖 ───────────────────────────────
def fig05_reflective_distributions():
    data, _ = load_all('reflective', reflective=True)
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    for row, m in enumerate(MODELS):
        for col, r in enumerate((1, 2, 3)):
            ax = axes[row, col]
            vals = list(data[m][r].values())
            counts = [vals.count(l) for l in LEVELS]
            ax.bar(LEVELS, counts, color=RUN_COLOR[r], edgecolor='black', linewidth=0.6)
            ax.set_title(f'{MODEL_LABEL[m]} - Run {r} (Adjusted)', fontsize=19.5)
            ax.set_xticks(LEVELS)
            if row == 2:
                ax.set_xticklabels(LEVEL_NAMES_ONLY, fontsize=13, rotation=30, ha='right')
                ax.set_xlabel('Bloom Level')
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel('Count')
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig05_reflective_distributions.png')
    plt.close(fig)
    print('saved fig05_reflective_distributions.png')


# ── Fig 7：Reflective 各模型 majority 分布比較（分組長條圖）────────────
def fig07_model_comparison():
    data, _ = load_all('reflective', reflective=True)
    maj = {m: model_majority(data[m]) for m in MODELS}
    fig, ax = plt.subplots(figsize=(11, 6.5))
    width = 0.25
    x = range(len(LEVELS))
    for i, m in enumerate(MODELS):
        vals = list(maj[m].values())
        counts = [vals.count(l) for l in LEVELS]
        ax.bar([xi + (i - 1) * width for xi in x], counts, width=width,
              color=MODEL_COLOR[m], edgecolor='black', linewidth=0.5, label=MODEL_LABEL[m])
    ax.set_xticks(list(x))
    ax.set_xticklabels(LEVEL_TICK_LABELS, fontsize=15)
    ax.set_xlabel('Bloom Level')
    ax.set_ylabel('Count')
    ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
    ax.legend(title='Model', loc='upper center', bbox_to_anchor=(0.5, 1.0),
              ncol=3, fontsize=19, title_fontsize=19)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig07_reflective_model_comparison.png', bbox_inches='tight')
    plt.close(fig)
    print('saved fig07_reflective_model_comparison.png')


# ── Fig 8：Before / After 調整分布比較 ───────────────────────────────
def fig08_before_after():
    direct_data, _ = load_all('direct', reflective=False)
    reflective_data, _ = load_all('reflective', reflective=True)
    maj_before = {m: model_majority(direct_data[m]) for m in MODELS}
    maj_after = {m: model_majority(reflective_data[m]) for m in MODELS}

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    width = 0.25
    x = range(len(LEVELS))
    handles, labels = None, None
    for ax, maj, title in zip(axes, [maj_before, maj_after],
                              ['Before Adjustment (Original Plurality Vote)',
                               'After Adjustment (Reflection Plurality Vote)']):
        for i, m in enumerate(MODELS):
            vals = list(maj[m].values())
            counts = [vals.count(l) for l in LEVELS]
            ax.bar([xi + (i - 1) * width for xi in x], counts, width=width,
                  color=MODEL_COLOR[m], edgecolor='black', linewidth=0.5, label=MODEL_LABEL[m])
        ax.set_xticks(list(x))
        ax.set_xticklabels(LEVEL_TICK_LABELS, fontsize=13)
        ax.set_xlabel('Bloom Level')
        ax.set_title(title, fontsize=19.5)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()
    axes[0].set_ylabel('Count')
    fig.legend(handles, labels, title='Model', loc='upper center',
               bbox_to_anchor=(0.5, 1.12), ncol=3, fontsize=19, title_fontsize=19)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUT_DIR / 'fig08_before_after_adjustment.png', bbox_inches='tight')
    plt.close(fig)
    print('saved fig08_before_after_adjustment.png')


# ── Fig 9：是否考慮過替代 Bloom Level（依最終 Level 分組）─────────────
def fig09_alternative_considered():
    _, reflections = load_all('reflective', reflective=True)
    data, _ = load_all('reflective', reflective=True)

    by_level = {lvl: {'yes': 0, 'no': 0} for lvl in LEVELS}
    for (m, r), recs in reflections.items():
        levels_map = data[m][r]
        for iid, refl in recs.items():
            lvl = levels_map[iid]
            considered = str(refl.get('alternative_levels_considered', 'no')).strip().lower()
            key = 'yes' if considered.startswith('y') else 'no'
            by_level[lvl][key] += 1

    fig, ax = plt.subplots(figsize=(11, 6.5))
    bottoms = [0] * len(LEVELS)
    for key, color in [('no', 'lightsalmon'), ('yes', 'mediumseagreen')]:
        pcts = []
        for lvl in LEVELS:
            tot = by_level[lvl]['yes'] + by_level[lvl]['no']
            pcts.append(by_level[lvl][key] / tot * 100 if tot else 0)
        ax.bar(LEVELS, pcts, bottom=bottoms, color=color, edgecolor='black',
              linewidth=0.5, label=key, width=0.6)
        bottoms = [b + p for b, p in zip(bottoms, pcts)]

    ax.set_xticks(LEVELS)
    ax.set_xticklabels(LEVEL_TICK_LABELS, fontsize=15)
    ax.set_xlabel('Bloom Level')
    ax.set_ylabel('Percentage (%)')
    # 上方留白給圖例，避免大字級的圖例蓋到 100% 頂端的長條
    ax.set_ylim(0, 138)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(title='Considered Alternative', loc='upper center',
              bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=19, title_fontsize=19)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig09_alternative_considered.png', bbox_inches='tight')
    plt.close(fig)
    print('saved fig09_alternative_considered.png')


# ── Fig 10：主題編碼（關鍵字啟發式，非人工編碼；請人工複核）───────────
# 這裡用關鍵字比對重現原圖的 10 個主題類別。這是自動化近似，
# 不是原始論文中的人工/半人工開放編碼，數字僅供參考，請人工抽樣核對。
CUE_THEMES = [
    ('Application Verbs', r'\bapply|applying|application|use[sd]?\b'),
    ('Calculation', r'\bcalculat|arithmetic|comput|numeric'),
    ('Understanding Verbs', r'\bunderstand|comprehen|recogni[sz]'),
    ('Analysis Verbs', r'\banaly[sz]'),
    ('Comparison', r'\bcompar|contrast'),
    ('Memory Verbs', r'\brecall|remember|memoriz|retriev'),
    ('Deep Thinking', r'\breason|deep|complex|multi-step|inference|infer\b'),
    ('Concept Understanding', r'\bconcept|definition|property|properties'),
    ('Structure Analysis', r'\bstructure|format|arrange|organi[sz]'),
    ('Explanation', r'\bexplain|justif|rationale'),
]
DECISIVE_THEMES = CUE_THEMES + [
    ('Evaluation Verbs', r'\bevaluat|assess|judg'),
    ('Critique', r'\bcritiqu|critical'),
]


def classify_theme(text, themes):
    text = (text or '').lower()
    for name, pat in themes:
        if re.search(pat, text):
            return name
    return None


def fig10_thematic_coding():
    _, reflections = load_all('reflective', reflective=True)
    cue_counter, decisive_counter = Counter(), Counter()
    for (m, r), recs in reflections.items():
        for iid, refl in recs.items():
            c = classify_theme(refl.get('main_cues', ''), CUE_THEMES)
            if c:
                cue_counter[c] += 1
            d = classify_theme(refl.get('decisive_factor', ''), DECISIVE_THEMES)
            if d:
                decisive_counter[d] += 1

    # 10 類別的水平長條圖在標準字級下容易擠在一起，這裡改成放大整張畫布
    # （而不是縮小字級），讓字級能跟 fig2 對齊，同時每個類別仍有足夠高度
    fig, axes = plt.subplots(1, 2, figsize=(26, 11))
    for ax, counter, title, color in [
        (axes[0], cue_counter, 'Top 10 Main Cues Themes', 'skyblue'),
        (axes[1], decisive_counter, 'Top 10 Decisive Factor Themes', 'lightsalmon'),
    ]:
        top10 = counter.most_common(10)[::-1]
        names = [t[0] for t in top10]
        vals = [t[1] for t in top10]
        bars = ax.barh(names, vals, color=color, edgecolor='black', linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2, str(v),
                    va='center', fontsize=19)
        ax.set_xlim(right=max(vals) * 1.15)
        ax.set_xlabel('Count')
        ax.set_title(title, fontsize=19.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig10_thematic_coding.png')
    plt.close(fig)
    print('saved fig10_thematic_coding.png (approximate keyword-based re-derivation)')


if __name__ == '__main__':
    fig01_workflow()
    fig02_direct_distributions()
    fig_selfconsistency('direct', False, 'fig03_direct_selfconsistency.png',
                        'Fig. 3. Self-Consistency of Bloom-Level Annotations Across Three Repeated Runs (Direct)')
    fig_majority_distribution('direct_majority.csv', 'fig04_direct_majority.png',
                              'Fig. 4. Bloom-Level Distribution After Majority Voting (Direct, 3 Models x 3 Runs)',
                              color='skyblue')
    fig05_reflective_distributions()
    fig_selfconsistency('reflective', True, 'fig06_reflective_selfconsistency.png',
                        'Fig. 6. Self-Consistency of Reflection-Based Bloom-Level Annotations Across Three Runs')
    fig07_model_comparison()
    fig08_before_after()
    fig09_alternative_considered()
    fig10_thematic_coding()
    fig_majority_distribution('reflective_majority.csv', 'fig11_reflective_majority.png',
                              'Fig. 11. Distribution of Bloom Levels after Reflective Nine-Round Consensus\n'
                              '(GPT-4o + Gemini Flash + Claude Sonnet)',
                              color='mediumseagreen')

    print('\n全部 LLM 標註分析圖已產生於', OUT_DIR)
