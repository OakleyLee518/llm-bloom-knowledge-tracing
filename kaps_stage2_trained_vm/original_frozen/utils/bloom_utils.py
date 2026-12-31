# -*- coding: utf-8 -*-
"""
05_KT_Experiment/utils/bloom_utils.py
======================================
Bloom 標籤載入工具

功能：
- 從 04_Final_Labels/ 載入 CSV
- 將 bloom_level 合併到互動資料中
- 處理缺失標籤（fallback to mode）
"""

import pandas as pd
import numpy as np
from pathlib import Path

LABEL_DIR = Path("../../04_資料集與Q-Matrix/bloom_labels")   # 預設值，可用參數覆蓋

# Bloom level 標籤對照
BLOOM_LABELS = {
    1: "Remember", 2: "Understand", 3: "Apply",
    4: "Analyze",  5: "Evaluate",   6: "Create"
}

NUM_BLOOMS = 6            # L1–L6
UNKNOWN_BLOOM = 7          # 無標籤題的「未知」類別（與 models.base.UNKNOWN_BLOOM_INDEX 一致）


def load_bloom_labels(phase: str = "reflective", label_dir=None) -> pd.DataFrame:
    """
    載入 Bloom 標籤 CSV

    Args:
        phase    : "direct" or "reflective"
        label_dir: 標籤資料夾（預設用模組層級 LABEL_DIR；notebook 應傳 cfg.BLOOM_LABEL_DIR）

    Returns:
        DataFrame with columns: item_id (int), bloom_level (int), bloom_label (str)
    """
    label_dir = Path(str(label_dir)) if label_dir is not None else LABEL_DIR
    csv_path  = label_dir / f"{phase}_majority.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Bloom label file not found: {csv_path}\n"
            f"Run majority_vote.py first."
        )
    df = pd.read_csv(csv_path)
    df["item_id"]     = df["item_id"].astype(int)
    df["bloom_level"] = df["bloom_level"].astype(int)

    # 驗證範圍（上游 majority_vote 已擋，這裡雙保險）
    bad = ~df["bloom_level"].between(1, NUM_BLOOMS)
    if bad.any():
        raise ValueError(f"{bad.sum()} rows in {csv_path} have bloom_level "
                         f"outside 1-{NUM_BLOOMS}")
    return df[["item_id", "bloom_level", "bloom_label"]]


def merge_bloom_labels(interaction_df: pd.DataFrame,
                       bloom_df: pd.DataFrame) -> pd.DataFrame:
    """
    將 Bloom 標籤合併到互動資料中

    Args:
        interaction_df: DataFrame with 'item_id' column
        bloom_df      : DataFrame from load_bloom_labels()

    Returns:
        interaction_df with 'bloom_level' column added
    """
    merged = interaction_df.merge(
        bloom_df[["item_id", "bloom_level"]],
        on="item_id",
        how="left"
    )

    # 無標籤的題 → UNKNOWN 類別（v4：舊版填眾數會注入可能錯誤的訊號，
    # UNKNOWN 讓模型自己學「沒有 Bloom 資訊」的表徵）
    missing = merged["bloom_level"].isna().sum()
    if missing > 0:
        merged["bloom_level"] = merged["bloom_level"].fillna(UNKNOWN_BLOOM)
        pct = missing / len(merged) * 100
        print(f"  ℹ️  {missing} interactions ({pct:.1f}%) have no Bloom label "
              f"→ assigned UNKNOWN category (index {UNKNOWN_BLOOM})")

    merged["bloom_level"] = merged["bloom_level"].astype(int)
    return merged


def get_bloom_stats(bloom_df: pd.DataFrame) -> dict:
    """回傳 Bloom 標籤統計"""
    dist  = bloom_df["bloom_level"].value_counts().sort_index()
    total = len(bloom_df)
    stats = {
        "total_items": total,
        "distribution": {
            BLOOM_LABELS[lvl]: {"count": int(cnt), "pct": round(cnt/total*100, 2)}
            for lvl, cnt in dist.items()
        }
    }
    return stats
