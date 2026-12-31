"""
02_Annotation_Pipeline/majority_vote.py
=========================================
計算多數投票最終 Bloom 標籤

功能：
1. 讀取 direct/ 下 9 個資料夾（3 模型 × 3 runs）
2. 每題有 9 票，majority vote → 最終 bloom_level
3. 計算 Cohen's κ（模型間一致性）
4. 輸出 04_Final_Labels/direct_majority.csv
5. 重複步驟 for reflective/

使用方式：
    python majority_vote.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from sklearn.metrics import cohen_kappa_score

# 資料集設定（--dataset 參數切換；預設 eedi 維持原行為）
DATASET_CONFIGS = {
    "eedi": {
        "direct_base"    : Path("../annotation_results/direct"),
        "reflective_base": Path("../annotation_results/reflective"),
        "output_dir"     : Path("../../04_資料集與Q-Matrix/bloom_labels"),
        "total_items"    : 948,
    },
    "xes": {
        "direct_base"    : Path("../annotation_results/xes_direct"),
        "reflective_base": Path("../annotation_results/xes_reflective"),
        "output_dir"     : Path("../../04_資料集與Q-Matrix/bloom_labels_xes"),
        "total_items"    : 2221,   # 有圖題子集（無圖題在 KT 端歸 UNKNOWN 類別）
    },
}

# 由 __main__ 依 --dataset 設定（模組層級供各函數取用）
DIRECT_BASE     = DATASET_CONFIGS["eedi"]["direct_base"]
REFLECTIVE_BASE = DATASET_CONFIGS["eedi"]["reflective_base"]
OUTPUT_DIR      = DATASET_CONFIGS["eedi"]["output_dir"]
TOTAL_ITEMS     = DATASET_CONFIGS["eedi"]["total_items"]

BLOOM_LABELS = {1: "Remember", 2: "Understand", 3: "Apply",
                4: "Analyze", 5: "Evaluate", 6: "Create"}

FOLDERS = {
    "direct"    : ["gpt4o_run1", "gpt4o_run2", "gpt4o_run3",
                   "gemini_run1","gemini_run2","gemini_run3",
                   "claude_run1","claude_run2","claude_run3"],
    "reflective": ["gpt4o_run1", "gpt4o_run2", "gpt4o_run3",
                   "gemini_run1","gemini_run2","gemini_run3",
                   "claude_run1","claude_run2","claude_run3"],
}


def load_all_annotations(base_dir: Path, folder_names: list[str]) -> dict[str, dict[str, int]]:
    """
    Returns: {folder_name: {item_id: bloom_level}}
    """
    all_data = {}
    for folder in folder_names:
        folder_path = base_dir / folder
        if not folder_path.exists():
            print(f"  ⚠️  Missing folder: {folder_path}")
            continue

        item_levels = {}

        # 用 glob 列舉（XES 的 batch 數與 Eedi 不同，不再依 TOTAL_ITEMS 推算）
        for batch_file in sorted(folder_path.glob("batch_*.json")):
            try:
                items = json.loads(batch_file.read_text(encoding="utf-8"))
                for item in items:
                    # support both direct and reflective field names
                    level_key = "final_bloom_level" if "final_bloom_level" in item else "bloom_level"
                    # [B2] 強制轉 int + 範圍檢查，避免 "3"（字串）與 3（整數）被當成兩種票
                    try:
                        level = int(str(item[level_key]).strip())
                    except (KeyError, ValueError, TypeError):
                        print(f"  ⚠️  {batch_file.name} item {item.get('item_id')}: "
                              f"invalid level {item.get(level_key)!r} — skipped")
                        continue
                    if not 1 <= level <= 6:
                        print(f"  ⚠️  {batch_file.name} item {item.get('item_id')}: "
                              f"level {level} out of range — skipped")
                        continue
                    item_levels[str(int(str(item["item_id"]).strip()))] = level
            except Exception as e:
                print(f"  ❌ Error reading {batch_file}: {e}")

        all_data[folder] = item_levels
        print(f"  ✅ {folder}: {len(item_levels)} items loaded")

    return all_data


def majority_vote(votes: list[int]) -> int:
    """
    Return the majority level; tie-break by taking the LOWER level.

    [B1] 舊版用 Counter.most_common(1)，平手時取「先插入者」（＝資料夾順序，
    gpt4o 永遠優先），與 docstring 不符。此版明確實作：
    先比票數（多者勝），票數相同取較低 level（保守原則）。
    """
    counts = Counter(votes)
    return max(counts.keys(), key=lambda lvl: (counts[lvl], -lvl))


def compute_majority_labels(all_data: dict[str, dict[str, int]]) -> pd.DataFrame:
    all_item_ids = set()
    for levels in all_data.values():
        all_item_ids.update(levels.keys())
    all_item_ids = sorted(all_item_ids, key=lambda x: int(x))

    rows = []
    for item_id in all_item_ids:
        votes = []
        for folder, levels in all_data.items():
            if item_id in levels:
                votes.append(levels[item_id])

        if not votes:
            continue

        final_level = majority_vote(votes)
        counts      = Counter(votes)
        top_count   = counts.most_common(1)[0][1]
        rows.append({
            "item_id"    : item_id,
            "bloom_level": final_level,
            "bloom_label": BLOOM_LABELS.get(final_level, f"L{final_level}"),
            "vote_count" : len(votes),
            "unanimous"  : len(set(votes)) == 1,
            "tie"        : sum(1 for c in counts.values() if c == top_count) > 1,
            "low_votes"  : len(votes) < 5,   # 9 票中少於 5 票（有 batch 失敗）
            "vote_detail": str(counts),
        })

    return pd.DataFrame(rows)


def compute_kappa_matrix(all_data: dict[str, dict[str, int]]) -> pd.DataFrame:
    """Compute pairwise Cohen's κ between all folders"""
    folders = list(all_data.keys())
    n = len(folders)
    kappa_matrix = np.zeros((n, n))

    # Get common item IDs
    common_ids = sorted(
        set.intersection(*[set(all_data[f].keys()) for f in folders]),
        key=lambda x: int(x)
    )

    for i in range(n):
        for j in range(n):
            if i == j:
                kappa_matrix[i, j] = 1.0
            elif i < j:
                a = [all_data[folders[i]][k] for k in common_ids]
                b = [all_data[folders[j]][k] for k in common_ids]
                k = cohen_kappa_score(a, b)
                kappa_matrix[i, j] = k
                kappa_matrix[j, i] = k

    df = pd.DataFrame(kappa_matrix, index=folders, columns=folders)
    return df


def run_voting(phase: str):
    print(f"\n{'='*60}")
    print(f"📊 Phase: {phase.upper()}")
    print(f"{'='*60}")

    base_dir     = DIRECT_BASE if phase == "direct" else REFLECTIVE_BASE
    folder_names = FOLDERS[phase]

    print("Loading annotations...")
    all_data = load_all_annotations(base_dir, folder_names)

    if not all_data:
        print(f"❌ No data found for {phase}")
        return

    print("\nComputing majority vote...")
    df = compute_majority_labels(all_data)

    # Distribution
    dist = df["bloom_level"].value_counts().sort_index()
    print("\nBloom Level Distribution:")
    for level, count in dist.items():
        label = BLOOM_LABELS.get(level, f"L{level}")
        pct = count / len(df) * 100
        print(f"  L{level} ({label}): {count} ({pct:.1f}%)")

    print(f"\nUnanimous agreement: {df['unanimous'].sum()}/{len(df)} ({df['unanimous'].mean()*100:.1f}%)")
    if df['tie'].any():
        print(f"⚠️  Ties (resolved to lower level): {df['tie'].sum()} items")
    if df['low_votes'].any():
        print(f"⚠️  Items with <5 votes (failed batches somewhere): {df['low_votes'].sum()} — "
              f"consider re-running failed annotation batches first")
    if len(df) < TOTAL_ITEMS:
        print(f"⚠️  Only {len(df)}/{TOTAL_ITEMS} items have labels — "
              f"missing items will fall back to mode level in KT experiments")

    # Cohen's κ
    print("\nComputing pairwise Cohen's κ...")
    kappa_df = compute_kappa_matrix(all_data)

    # Average κ (excluding diagonal)
    mask = np.ones(kappa_df.shape, dtype=bool)
    np.fill_diagonal(mask, False)
    avg_kappa = kappa_df.values[mask].mean()
    print(f"Average inter-annotator κ: {avg_kappa:.4f}")

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv   = OUTPUT_DIR / f"{phase}_majority.csv"
    out_kappa = OUTPUT_DIR / f"{phase}_kappa_matrix.csv"

    df.to_csv(out_csv, index=False, encoding="utf-8")
    kappa_df.to_csv(out_kappa, encoding="utf-8")

    print(f"\n✅ Saved:")
    print(f"   {out_csv}")
    print(f"   {out_kappa}")

    return df, kappa_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Majority vote for Bloom labels")
    parser.add_argument("--dataset", default="eedi", choices=["eedi", "xes"],
                        help="eedi (948, default) or xes (XES3G5M image subset, 2221)")
    args = parser.parse_args()

    _c = DATASET_CONFIGS[args.dataset]
    DIRECT_BASE     = _c["direct_base"]
    REFLECTIVE_BASE = _c["reflective_base"]
    OUTPUT_DIR      = _c["output_dir"]
    TOTAL_ITEMS     = _c["total_items"]
    print(f"Dataset: {args.dataset} | output → {OUTPUT_DIR}")

    run_voting("direct")
    run_voting("reflective")
    print("\n🎉 Majority vote complete!")
