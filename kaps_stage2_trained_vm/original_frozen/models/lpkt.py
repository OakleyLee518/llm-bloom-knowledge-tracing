# -*- coding: utf-8 -*-
"""
models/lpkt.py
===============
LPKT-style learning-process KT（含 Bloom 整合，簡化版）
Reference: Shen et al. (2021) "Learning Process-consistent Knowledge Tracing" KDD
（v3 修正引用：舊註解誤植為 "Temporal Cross-Effects, WSDM 2021"——那是 HawkesKT）

預測慣例（[A1]，v3 重構）：
  pred[t] = P(correct_t | 學習歷程 0..t-1, 第 t 題的特徵)

  舊版問題：learning input 含 correct_t，lstm_out[t] 與第 t 題特徵 concat 預測
  → 不 shift 就洩漏、shift 了 query 又對錯題。
  新版：LSTM 吃 shift_right(learning input)，
  再與當前題 question 特徵 concat 預測第 t 題。

Bloom 整合：
  learning_input = cat([item, skill, bloom, correct])
  Bloom 調節每次互動帶來的學習增益。
"""

import torch
import torch.nn as nn
from .base import BaseKTModel, NUM_BLOOMS, shift_right


class TimeEmbedding(nn.Module):
    """將時間間隔轉為連續向量（log 尺度）"""

    def __init__(self, embed_dim):
        super().__init__()
        self.proj = nn.Linear(1, embed_dim)

    def forward(self, interval_minutes):
        log_t = torch.log1p(interval_minutes.float()).unsqueeze(-1)  # [B, L, 1]
        return torch.tanh(self.proj(log_t))                          # [B, L, D]


class LPKTModel(BaseKTModel):

    def __init__(self, num_items, num_skills, embed_dim=128, hidden_dim=128,
                 dropout=0.2, num_blooms=NUM_BLOOMS, use_bloom=True, use_time=False):
        super().__init__(num_items, num_skills, embed_dim, dropout, num_blooms, use_bloom)

        self.use_time   = use_time
        self.hidden_dim = hidden_dim

        # Embeddings
        self.item_embed    = nn.Embedding(num_items,  embed_dim)
        self.skill_embed   = nn.Embedding(num_skills, embed_dim)
        self.correct_embed = nn.Embedding(2, embed_dim)
        self.bloom_embed   = self.make_bloom_embedding(embed_dim)

        if use_time:
            self.time_embed = TimeEmbedding(embed_dim)

        # question 特徵維度（不含 correct）
        n_q = 3 if use_bloom else 2               # item + skill [+ bloom]
        self.question_proj = nn.Linear(embed_dim * n_q, hidden_dim)

        # learning input 維度（question + correct [+ time]）
        learn_dim = embed_dim * (n_q + 1) + (embed_dim if use_time else 0)

        # Learning gain encoder
        self.learn_encoder = nn.Sequential(
            nn.Linear(learn_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )

        # LSTM for tracking knowledge state
        self.lstm = nn.LSTM(
            input_size  = hidden_dim,
            hidden_size = hidden_dim,
            num_layers  = 2,
            batch_first = True,
            dropout     = dropout,
        )

        # Prediction：歷史知識狀態 + 當前題特徵
        self.pred_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, batch):
        item_ids     = batch['item_ids']
        skill_ids    = batch['skill_ids']
        bloom_levels = batch['bloom_levels']
        corrects     = batch['corrects']

        B, L = item_ids.size()

        item_emb    = self.item_embed(item_ids)      # [B, L, D]
        skill_emb   = self.skill_embed(skill_ids)    # [B, L, D]
        correct_emb = self.correct_embed(corrects)   # [B, L, D]

        q_parts = [item_emb, skill_emb]
        if self.use_bloom:
            q_parts.append(self.bloom_embed(bloom_levels))

        question_feat = self.question_proj(torch.cat(q_parts, dim=-1))   # [B, L, H]

        learn_parts = q_parts + [correct_emb]
        if self.use_time and 'intervals' in batch:
            learn_parts.append(self.time_embed(batch['intervals']))

        learning_input = torch.cat(learn_parts, dim=-1)    # [B, L, learn_dim]
        learn_feat     = self.learn_encoder(learning_input)  # [B, L, H]

        # [A1] LSTM 吃右移後的學習輸入：位置 t 的知識狀態只含 0..t-1
        lstm_out, _ = self.lstm(shift_right(learn_feat))   # [B, L, H]

        # 預測第 t 題：歷史知識狀態 + 當前題特徵（不含 correct_t）
        pred_input = torch.cat([lstm_out, question_feat], dim=-1)  # [B, L, 2H]
        preds      = self.pred_layer(pred_input).squeeze(-1)       # [B, L]

        return preds
