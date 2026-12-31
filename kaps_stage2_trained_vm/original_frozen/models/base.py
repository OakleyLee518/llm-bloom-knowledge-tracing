# -*- coding: utf-8 -*-
"""
models/base.py
================
KT 基礎類別與工具函數（含 Bloom 支援）

v3 修正重點（2026-07-02 code review）：
  [A1] 預測慣例統一為「預測當前題」：
       pred[t] = P(correct_t | 互動 0..t-1, 第 t 題的特徵)
       evaluate() 不再 shift（舊版 preds[:,:-1] vs corrects[:,1:] 對錯題）。
       各模型內部保證 pred[t] 不會看到 correct_t（無洩漏）。
  [B7] 長序列切成多段視窗（舊版只取前 max_seq_len 筆，約三成資料被丟棄）。
  [Bloom 編碼] bloom 序列改存 1..6，0 保留給 padding；
       模型 embedding 大小 = num_blooms+1、padding_idx=0。

包含：
- KTDataset      : 帶 bloom_level 的數據集（視窗化）
- get_dataloaders: 創建 DataLoader
- BaseKTModel    : 所有 KT 模型的基礎類別
- evaluate       : 通用評估函數（predict-current，無 shift）
- create_model   : 模型工廠函數
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error

NUM_BLOOMS = 6   # L1–L6: Remember, Understand, Apply, Analyze, Evaluate, Create

# Bloom 索引配置：0 = padding、1..6 = L1..L6、7 = UNKNOWN（無標籤的題）
# UNKNOWN 讓模型自己學「沒有 Bloom 資訊」的表徵，而不是塞入可能錯的眾數值
UNKNOWN_BLOOM_INDEX = NUM_BLOOMS + 1   # = 7


# ===========================================================================
# Dataset（含 Bloom，視窗化）
# ===========================================================================

class KTDataset(Dataset):
    """
    Knowledge Tracing 數據集（支援 Bloom 標籤 + 暖啟動 eval_mask）

    [B7] 視窗化：每位學生的序列切成連續多段，每段最長 max_seq_len，
    所有互動都會被用到（舊版直接截掉超過的部分）。

    Args:
        data_df     : DataFrame，欄位 [user_id, item_id, skill_id, bloom_level,
                      correct, timestamp]  (+ 選用 _eval)
        max_seq_len : 每段視窗最大長度
        use_bloom   : 是否使用 Bloom 標籤（False 時 bloom 序列全 0 = padding index）

    暖啟動測試（方案 A）：
        若 data_df 含 '_eval' 欄位（0=prefix, 1=計分位置），
        __getitem__ 會回傳 'eval_mask'；evaluate() 只在 eval_mask==1 位置算指標。
        用法：concat(train_df, val_df, test_df) 後，test 部分 _eval=1、其餘=0。
    """

    def __init__(self, data_df, max_seq_len=200, use_bloom=True):
        self.max_seq_len = max_seq_len
        self.use_bloom   = use_bloom

        has_bloom = use_bloom and 'bloom_level' in data_df.columns
        self.has_eval = '_eval' in data_df.columns

        # 一次排序 + 轉 numpy，segments 存 (arrays 切片)
        df = data_df.sort_values(['user_id', 'timestamp'], kind='mergesort')
        users   = df['user_id'].to_numpy()
        items   = df['item_id'].to_numpy(dtype=np.int64)
        skills  = df['skill_id'].to_numpy(dtype=np.int64)
        correct = df['correct'].to_numpy(dtype=np.int64)
        if has_bloom:
            # bloom 存 1..6（0 = padding、7 = UNKNOWN 無標籤）
            blooms = df['bloom_level'].to_numpy(dtype=np.int64).clip(1, UNKNOWN_BLOOM_INDEX)
        else:
            blooms = np.zeros(len(df), dtype=np.int64)

        if self.has_eval:
            self.eval_flags = df['_eval'].to_numpy(dtype=np.int64)

        self.items, self.skills, self.corrects, self.blooms = items, skills, correct, blooms

        # 建視窗索引：[(start, end)]，每位學生切成 ceil(n / max_seq_len) 段
        self.segments = []
        boundaries = np.flatnonzero(np.diff(users)) + 1
        starts = np.concatenate([[0], boundaries])
        ends   = np.concatenate([boundaries, [len(users)]])
        for s, e in zip(starts, ends):
            for w in range(s, e, max_seq_len):
                self.segments.append((w, min(w + max_seq_len, e)))

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        s, e = self.segments[idx]
        seq_len = e - s
        L = self.max_seq_len

        item_ids     = np.zeros(L, dtype=np.int64)
        skill_ids    = np.zeros(L, dtype=np.int64)
        bloom_levels = np.zeros(L, dtype=np.int64)   # 0 = padding
        corrects     = np.zeros(L, dtype=np.int64)
        mask         = np.zeros(L, dtype=np.float32)
        eval_mask    = np.zeros(L, dtype=np.float32)  # 0 = prefix/padding

        item_ids[:seq_len]     = self.items[s:e]
        skill_ids[:seq_len]    = self.skills[s:e]
        bloom_levels[:seq_len] = self.blooms[s:e]
        corrects[:seq_len]     = self.corrects[s:e]
        mask[:seq_len]         = 1.0

        if self.has_eval:
            eval_mask[:seq_len] = self.eval_flags[s:e].astype(np.float32)
        else:
            eval_mask[:seq_len] = 1.0   # 無 _eval 欄 → 全部都算（向後相容）

        return {
            'item_ids'    : torch.from_numpy(item_ids),
            'skill_ids'   : torch.from_numpy(skill_ids),
            'bloom_levels': torch.from_numpy(bloom_levels),
            'corrects'    : torch.from_numpy(corrects),
            'mask'        : torch.from_numpy(mask),
            'eval_mask'   : torch.from_numpy(eval_mask),
            'seq_len'     : seq_len,
        }


# ===========================================================================
# DataLoader 工廠
# ===========================================================================

def get_dataloaders(train_df, val_df, test_df,
                    batch_size=32, max_seq_len=200, use_bloom=True,
                    num_workers=2):
    train_ds = KTDataset(train_df, max_seq_len, use_bloom)
    val_ds   = KTDataset(val_df,   max_seq_len, use_bloom)
    test_ds  = KTDataset(test_df,  max_seq_len, use_bloom)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                   num_workers=num_workers),
        DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                   num_workers=num_workers),
    )


# ===========================================================================
# 基礎模型類別
# ===========================================================================

class BaseKTModel(nn.Module):
    """
    所有 KT 模型的基礎類別

    預測慣例（[A1]，所有子類必須遵守）：
        forward() 回傳 preds[B, L]，其中
        preds[:, t] = P(第 t 題答對 | 互動 0..t-1, 第 t 題的 item/skill/bloom)
        嚴禁讓 preds[:, t] 依賴 corrects[:, t]（含經由 RNN/attention 的間接路徑）。
    """

    def __init__(self, num_items, num_skills, embed_dim=128, dropout=0.2,
                 num_blooms=NUM_BLOOMS, use_bloom=True):
        super().__init__()
        self.num_items  = num_items
        self.num_skills = num_skills
        self.embed_dim  = embed_dim
        self.dropout    = dropout
        self.num_blooms = num_blooms
        self.use_bloom  = use_bloom

    def make_bloom_embedding(self, embed_dim):
        """bloom 值域 0..num_blooms+1（0 = padding、num_blooms+1 = UNKNOWN）"""
        return nn.Embedding(self.num_blooms + 2, embed_dim, padding_idx=0)

    def forward(self, batch):
        raise NotImplementedError

    def compute_loss(self, preds, targets, mask):
        loss = nn.BCELoss(reduction='none')(preds, targets.float())
        return (loss * mask).sum() / mask.sum()


# ===========================================================================
# 通用評估函數（[A1] predict-current，無 shift）
# ===========================================================================

def evaluate(model, loader, device, labeled_items=None):
    """
    通用測試 / 驗證。
    [A1] predict-current → pred[t] 對 correct[t]，不做 shift。

    暖啟動支援（方案 A）：
      若 batch 含 'eval_mask'，只在 eval_mask==1 的位置計算指標。
      eval_mask==0 的位置（train+val prefix）仍參與模型 forward（建立記憶），
      但不影響指標統計。無 eval_mask 時等同舊行為（全部有效位置都算）。

    labeled_items : set of item_ids → 額外計算有標籤子集的指標（僅 test 用）。
    """
    model.eval()
    all_preds, all_targets = [], []
    all_items = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            output = model(batch)
            preds  = output[0] if isinstance(output, tuple) else output

            targets   = batch['corrects']
            mask      = batch['mask']
            eval_mask = batch.get('eval_mask', mask)  # 無 eval_mask → 用 mask

            # 只在 eval_mask==1 且 mask==1 的位置計分
            m = (mask == 1) & (eval_mask == 1)

            all_preds.append(preds[m].cpu().numpy())
            all_targets.append(targets[m].cpu().numpy())
            if labeled_items is not None:
                all_items.append(batch['item_ids'][m].cpu().numpy())

    all_preds   = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # guard: 單一類別時 roc_auc_score 會 raise
    if len(np.unique(all_targets)) < 2:
        auc = 0.5
    else:
        auc = roc_auc_score(all_targets, all_preds)

    metrics = {
        'auc'     : auc,
        'accuracy': accuracy_score(all_targets, (all_preds > 0.5).astype(int)),
        'rmse'    : np.sqrt(mean_squared_error(all_targets, all_preds)),
    }

    if labeled_items is not None:
        items = np.concatenate(all_items)
        sel   = np.isin(items, np.fromiter(labeled_items, dtype=items.dtype))
        p, t  = all_preds[sel], all_targets[sel]
        if len(t) > 0 and len(np.unique(t)) == 2:
            metrics['auc_labeled']      = roc_auc_score(t, p)
            metrics['accuracy_labeled'] = accuracy_score(t, (p > 0.5).astype(int))
            metrics['rmse_labeled']     = float(np.sqrt(mean_squared_error(t, p)))
            metrics['labeled_coverage'] = float(sel.mean())

    return metrics


# ===========================================================================
# 工具：右移一格（給 AKT / GIKT / LPKT 的歷史輸入用）
# ===========================================================================

def shift_right(x):
    """
    [A1] 將序列沿時間軸右移一格，最前面補 0。
    位置 t 拿到的是第 t-1 步的內容 → 保證歷史編碼不含當前步的 correct。
    x: [B, L, ...] tensor
    """
    zeros = torch.zeros_like(x[:, :1])
    return torch.cat([zeros, x[:, :-1]], dim=1)


# ===========================================================================
# 模型工廠
# ===========================================================================

def create_model(model_name: str, num_items: int, num_skills: int,
                 config: dict, use_bloom: bool = True):
    """
    支援模型: dkvmn, akt, gikt, lpkt, dkvmn_kaps

    Args:
        use_bloom: True = 使用 Bloom embedding；False = baseline（不用 Bloom）
    """
    from .dkvmn      import DKVMNModel
    from .akt        import AKTModel
    from .gikt       import GIKTModel
    from .lpkt       import LPKTModel
    from .dkvmn_kaps import DKVMNKAPSModel

    common = dict(
        num_items  = num_items,
        num_skills = num_skills,
        embed_dim  = config.get('embed_dim',  128),
        hidden_dim = config.get('hidden_dim', 128),
        dropout    = config.get('dropout',    0.2),
        num_blooms = NUM_BLOOMS,
        use_bloom  = use_bloom,
    )

    model_map = {
        'dkvmn'     : lambda: DKVMNModel(**common, memory_size=config.get('memory_size', 50)),
        'akt'       : lambda: AKTModel(**common, num_heads=config.get('num_heads', 8), num_layers=config.get('num_layers', 2)),
        'gikt'      : lambda: GIKTModel(**common, memory_size=config.get('memory_size', 50)),
        'lpkt'      : lambda: LPKTModel(**common),
        'dkvmn_kaps': lambda: DKVMNKAPSModel(**common, memory_size=config.get('memory_size', 50)),
    }

    if model_name not in model_map:
        raise ValueError(f"Unknown model '{model_name}'. Supported: {list(model_map)}")

    return model_map[model_name]()
