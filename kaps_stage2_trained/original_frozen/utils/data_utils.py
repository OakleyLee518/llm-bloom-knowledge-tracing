# -*- coding: utf-8 -*-
"""
utils/data_utils.py
=====================
資料載入工具 v4：Eedi-2020 Task 3&4 + XES3G5M

v3 修正（2026-07-02 code review）：真時間切分[A3]、skill offset[A2]、
fail-fast[A8]、Level 選最深 subject[B9]、巢狀遮蔽[B10]。

v4 新增（第二資料集 XES3G5M）：
  - load_xes_data()      : 讀取已預處理的 train/val/test CSV，
                           重新做每學生時間序 70/15/15 切分（timestamp 為 epoch ms）
  - build_xes_qmatrix()  : 從 questions.json 的 kc_routes 取「最深 route 的 leaf KC」，
                           經 kc_routes_map.json 反查 KC id
  - prepare_data(fallback_offset=...) : 泛化 fallback 偏移
                           （Eedi=1000：item 0–947、skill 33–655；
                             XES =8000：item 0–7651、KC id 0–1174）
"""

import ast
import json
import pandas as pd
import numpy as np
from pathlib import Path

# 被遮蔽題的 skill fallback 偏移量（各資料集不同，見 config.DATASETS）
FALLBACK_OFFSET     = 1000   # Eedi 預設（向後相容）
XES_FALLBACK_OFFSET = 8000


# ===========================================================================
# 共用：每學生時間序切分
# ===========================================================================

def _chrono_split(df, val_ratio, test_ratio):
    """df 需含 user_id / timestamp（學生內序號 0..n-1）"""
    n_per_user = df.groupby('user_id')['timestamp'].transform('size')
    n_test  = np.maximum(1, (n_per_user * test_ratio).astype(int))
    n_val   = np.maximum(1, (n_per_user * val_ratio).astype(int))
    n_train = n_per_user - n_val - n_test

    pos = df['timestamp']
    too_small = n_train <= 0
    is_train  = too_small | (pos < n_train)
    is_val    = (~too_small) & (pos >= n_train) & (pos < n_train + n_val)
    is_test   = (~too_small) & (pos >= n_train + n_val)

    train_df = df[is_train].reset_index(drop=True)
    val_df   = df[is_val].reset_index(drop=True)
    test_df  = df[is_test].reset_index(drop=True)
    return train_df, val_df, test_df


# ===========================================================================
# Eedi-2020 Task 3&4
# ===========================================================================

def load_eedi_data(train_file, answer_meta_file, val_ratio=0.15, test_ratio=0.15):
    """
    載入 Eedi Task 3&4，join answer_metadata 的 DateAnswered 後
    按每位學生真實作答時間切 train/val/test。
    """
    train_file       = Path(str(train_file))
    answer_meta_file = Path(str(answer_meta_file))
    if not train_file.exists():
        raise FileNotFoundError(f"Train file not found: {train_file}")
    if not answer_meta_file.exists():
        raise FileNotFoundError(
            f"Answer metadata not found: {answer_meta_file}\n"
            f"DateAnswered is required for chronological splitting (fix A3)."
        )

    df = pd.read_csv(train_file)

    col_map = {'UserId': 'user_id', 'QuestionId': 'item_id', 'IsCorrect': 'correct'}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    for col in ['user_id', 'item_id', 'correct', 'AnswerId']:
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in train file: {list(df.columns)}")

    am = pd.read_csv(answer_meta_file, usecols=['AnswerId', 'DateAnswered'])
    df = df.merge(am, on='AnswerId', how='left')

    n_missing_time = df['DateAnswered'].isna().sum()
    if n_missing_time > 0:
        pct = n_missing_time / len(df) * 100
        print(f"  ⚠️  {n_missing_time} interactions ({pct:.2f}%) lack DateAnswered")
        if pct > 5:
            raise ValueError("Too many interactions without DateAnswered (>5%).")

    df['DateAnswered'] = pd.to_datetime(df['DateAnswered'], errors='coerce')
    df = df.sort_values(['user_id', 'DateAnswered'], kind='mergesort').reset_index(drop=True)
    df['timestamp'] = df.groupby('user_id').cumcount()

    df['correct']  = df['correct'].astype(int).clip(0, 1)
    df['skill_id'] = df['item_id']
    df = df[['user_id', 'item_id', 'skill_id', 'correct', 'timestamp']]

    train_df, val_df, test_df = _chrono_split(df, val_ratio, test_ratio)
    print(f"  [Eedi] chronological split → train:{len(train_df)}, "
          f"val:{len(val_df)}, test:{len(test_df)}")
    return train_df, val_df, test_df


def _load_subject_levels(subject_meta_file):
    p = Path(str(subject_meta_file))
    if not p.exists():
        return None
    sm = pd.read_csv(p)
    if 'SubjectId' not in sm.columns or 'Level' not in sm.columns:
        return None
    return dict(zip(sm['SubjectId'].astype(int), sm['Level'].astype(int)))


def build_full_qmatrix(metadata_file, subject_meta_file=None):
    """Eedi：每題取 Level 最深的 subject 作為 skill"""
    metadata_file = Path(str(metadata_file))
    if not metadata_file.exists():
        raise FileNotFoundError(f"Q-matrix metadata not found: {metadata_file}")

    meta = pd.read_csv(metadata_file)
    if 'QuestionId' not in meta.columns or 'SubjectId' not in meta.columns:
        raise ValueError(f"Expected QuestionId and SubjectId columns, "
                         f"got: {list(meta.columns)}")

    subject_levels = _load_subject_levels(subject_meta_file) if subject_meta_file else None
    if subject_meta_file and subject_levels is None:
        print(f"  ⚠️  subject_metadata unusable — falling back to subjects[-1]")

    def parse_deepest_subject(raw):
        if pd.isna(raw):
            return None
        try:
            subjects = ast.literal_eval(str(raw))
            if not isinstance(subjects, list) or not subjects:
                return None
            subjects = [int(s) for s in subjects]
            if subject_levels:
                return max(subjects, key=lambda s: (subject_levels.get(s, -1), s))
            return subjects[-1]
        except (ValueError, SyntaxError):
            return None

    meta['skill_id'] = meta['SubjectId'].apply(parse_deepest_subject)
    n_bad = meta['skill_id'].isna().sum()
    if n_bad > 0:
        print(f"  ⚠️  {n_bad} questions have unparsable SubjectId — dropped")
    meta = meta.dropna(subset=['skill_id'])
    meta['item_id']  = meta['QuestionId'].astype(int)
    meta['skill_id'] = meta['skill_id'].astype(int)

    qmatrix = dict(zip(meta['item_id'], meta['skill_id']))

    if max(qmatrix.values()) >= FALLBACK_OFFSET:
        raise ValueError(f"Real skill id >= FALLBACK_OFFSET {FALLBACK_OFFSET}")
    return qmatrix


# ===========================================================================
# XES3G5M（v4 新增）
# ===========================================================================

def load_xes_data(processed_dir, val_ratio=0.15, test_ratio=0.15):
    """
    讀取 XES3G5M_processed/{train,val,test}.csv（已含
    user_id,item_id,correct,timestamp epoch-ms），合併後重新做
    每學生時間序 70/15/15 切分（與 Eedi 同一套切法，保證方法一致）。
    """
    processed_dir = Path(str(processed_dir))
    parts = []
    for name in ['train.csv', 'val.csv', 'test.csv']:
        p = processed_dir / name
        if not p.exists():
            raise FileNotFoundError(f"XES processed file not found: {p}")
        parts.append(pd.read_csv(p))
    df = pd.concat(parts, ignore_index=True)

    for col in ['user_id', 'item_id', 'correct', 'timestamp']:
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in XES data: {list(df.columns)}")

    # 按 (user, epoch-ms) 排序 → 學生內序號
    df = df.sort_values(['user_id', 'timestamp'], kind='mergesort').reset_index(drop=True)
    df['timestamp'] = df.groupby('user_id').cumcount()

    df['correct']  = df['correct'].astype(int).clip(0, 1)
    df['skill_id'] = df['item_id']
    df = df[['user_id', 'item_id', 'skill_id', 'correct', 'timestamp']]

    train_df, val_df, test_df = _chrono_split(df, val_ratio, test_ratio)
    print(f"  [XES3G5M] chronological split → train:{len(train_df)}, "
          f"val:{len(val_df)}, test:{len(test_df)}")
    return train_df, val_df, test_df


def build_xes_qmatrix(questions_file, kc_map_file):
    """
    XES：每題取「最深 kc_route 的 leaf KC」，用 kc_routes_map.json 反查 KC id。

    kc_routes_map.json 格式：{"kc_id_str": "leaf 名稱"}（1,175 個）
    questions.json 的 kc_routes：route 字串列表，'----' 分隔層級。
    """
    questions_file = Path(str(questions_file))
    kc_map_file    = Path(str(kc_map_file))
    if not questions_file.exists():
        raise FileNotFoundError(f"questions.json not found: {questions_file}")
    if not kc_map_file.exists():
        raise FileNotFoundError(f"kc_routes_map.json not found: {kc_map_file}")

    questions = json.loads(questions_file.read_text(encoding="utf-8"))
    kc_map    = json.loads(kc_map_file.read_text(encoding="utf-8"))
    name_to_id = {}
    for kid, name in kc_map.items():
        name_to_id.setdefault(str(name), int(kid))   # 同名取最小 id，行為固定

    qmatrix, unmapped = {}, 0
    for qid_str, q in questions.items():
        routes = q.get('kc_routes') or []
        if isinstance(routes, str):
            try:
                routes = ast.literal_eval(routes)
            except (ValueError, SyntaxError):
                routes = []
        if not routes:
            unmapped += 1
            continue
        deepest = max(routes, key=lambda r: len(str(r).split('----')))
        leaf    = str(deepest).split('----')[-1].strip()
        if leaf in name_to_id:
            qmatrix[int(qid_str)] = name_to_id[leaf]
        else:
            unmapped += 1

    if unmapped:
        print(f"  ⚠️  {unmapped} XES questions have no mappable leaf KC "
              f"(treated as masked → fallback skill)")

    if max(qmatrix.values()) >= XES_FALLBACK_OFFSET:
        raise ValueError(f"XES KC id >= XES_FALLBACK_OFFSET {XES_FALLBACK_OFFSET}")
    print(f"  [XES3G5M] full Q-matrix: {len(qmatrix)} items, "
          f"{len(set(qmatrix.values()))} unique leaf KCs")
    return qmatrix


# ===========================================================================
# 遮蔽與套用（兩資料集共用）
# ===========================================================================

def mask_qmatrix(full_qmatrix, masking_pct, seed=42):
    """[B10] 巢狀遮蔽：同 seed 洗牌一次取前 k%；不同 seed 換組合"""
    if masking_pct <= 0:
        return {}
    if masking_pct >= 100:
        return dict(full_qmatrix)

    keys   = sorted(full_qmatrix.keys())
    rng    = np.random.RandomState(seed)
    order  = rng.permutation(len(keys))
    n_keep = int(round(len(keys) * masking_pct / 100.0))
    keep   = set(keys[i] for i in order[:n_keep])
    return {k: v for k, v in full_qmatrix.items() if k in keep}


def build_qmatrix(metadata_file, masking_pct=100, seed=42, subject_meta_file=None):
    """（Eedi 向後相容）完整建構 + 遮蔽"""
    full = build_full_qmatrix(metadata_file, subject_meta_file)
    q    = mask_qmatrix(full, masking_pct, seed)
    print(f"  Q-matrix {masking_pct}% (seed={seed}): {len(q)}/{len(full)} items")
    return q


def prepare_data(df, qmatrix, fallback_offset=FALLBACK_OFFSET):
    """
    套用 Q-matrix；被遮蔽（或 Q-matrix 中不存在）的題：
    skill_id = fallback_offset（所有缺失題共享同一個 unknown skill）

    [FIX] 原先用 fallback_offset + item_id（每題獨立 fallback），
    導致 0% 完整度反而粒度更細、表現更好，與 PAKDD 結論矛盾。
    改為統一映射到同一個 unknown skill，使 Q-matrix 不完整時
    記憶型模型確實無法區分題目。
    """
    df = df.copy()
    df['skill_id'] = df['item_id'].map(qmatrix).fillna(
        fallback_offset  # 所有缺失題共享同一個 unknown skill
    ).astype(int)
    return df

