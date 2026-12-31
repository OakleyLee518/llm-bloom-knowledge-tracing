# -*- coding: utf-8 -*-
"""
models/akt.py
==============
AKT-style attention-based KT（含 Bloom 整合，簡化版）
Reference: Ghosh et al. (2020) "Context-Aware Attentive Knowledge Tracing" KDD
（註：未實作原版的 monotonic attention 與 Rasch embedding，
  屬 attention-based 簡化架構，論文表述請用 "AKT-style / simplified"）

預測慣例（[A1]，v3 重構）：
  pred[t] = P(correct_t | 互動 0..t-1, 第 t 題的 question 特徵)

  舊版問題：位置 t 的輸入含 correct_t，統一 shift 後變成
  「預測 t+1 但不知道 t+1 是哪一題」→ Q-matrix masking 效果量不出來。

  新版結構（question / interaction 兩路）：
    interaction[t] = proj(item, skill, bloom, correct)   ← 完整互動
    history 輸入   = shift_right(interaction)            ← 位置 t 只含 0..t-1
    h = TransformerEncoder(history, causal mask)
    pred[t] = MLP(cat(h[t], question_feat[t]))           ← query 用當前題特徵
"""

import torch
import torch.nn as nn
from .base import BaseKTModel, NUM_BLOOMS, shift_right


class AKTModel(BaseKTModel):

    def __init__(self, num_items, num_skills, embed_dim=128, num_heads=8,
                 num_layers=2, hidden_dim=128, dropout=0.2,
                 num_blooms=NUM_BLOOMS, use_bloom=True):
        super().__init__(num_items, num_skills, embed_dim, dropout, num_blooms, use_bloom)

        self.num_heads  = num_heads
        self.num_layers = num_layers

        # Core embeddings
        self.item_embed    = nn.Embedding(num_items,  embed_dim)
        self.skill_embed   = nn.Embedding(num_skills, embed_dim)
        self.correct_embed = nn.Embedding(2,          embed_dim)
        self.bloom_embed   = self.make_bloom_embedding(embed_dim)

        # Position encoding
        self.pos_embed = nn.Embedding(512, embed_dim)

        # 兩路投影：question（無 correct）與 interaction（含 correct）
        n_q = 3 if use_bloom else 2   # item + skill [+ bloom]
        n_i = n_q + 1                 # + correct
        self.question_proj    = nn.Linear(embed_dim * n_q, embed_dim)
        self.interaction_proj = nn.Linear(embed_dim * n_i, embed_dim)

        # Transformer Encoder with causal masking（編碼歷史互動）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model        = embed_dim,
            nhead          = num_heads,
            dim_feedforward= embed_dim * 4,
            dropout        = dropout,
            batch_first    = True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Prediction head：歷史狀態 + 當前題 query
        self.pred_layer = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, batch):
        item_ids     = batch['item_ids']
        skill_ids    = batch['skill_ids']
        bloom_levels = batch['bloom_levels']
        corrects     = batch['corrects']
        mask         = batch['mask']

        B, L   = item_ids.size()
        device = item_ids.device

        # Embeddings
        item_emb    = self.item_embed(item_ids)      # [B, L, D]
        skill_emb   = self.skill_embed(skill_ids)    # [B, L, D]
        correct_emb = self.correct_embed(corrects)   # [B, L, D]

        if self.use_bloom:
            bloom_emb = self.bloom_embed(bloom_levels)
            q_parts   = [item_emb, skill_emb, bloom_emb]
        else:
            q_parts   = [item_emb, skill_emb]

        question_feat = self.question_proj(torch.cat(q_parts, dim=-1))          # [B, L, D]
        interaction   = self.interaction_proj(
            torch.cat(q_parts + [correct_emb], dim=-1))                          # [B, L, D]

        # [A1] 右移一格：位置 t 的歷史輸入 = 第 t-1 步互動（不含 correct_t）
        history = shift_right(interaction)

        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        x = history + self.pos_embed(positions)

        # Causal mask：位置 t 只能看 0..t（其內容是互動 0..t-1）
        causal_mask = torch.triu(torch.ones(L, L, device=device), diagonal=1).bool()

        # padding 位置也右移了一格（第 0 位是全 0 的 BOS，永遠有效）
        padding_mask = shift_right(mask.unsqueeze(-1)).squeeze(-1) == 0
        padding_mask[:, 0] = False   # BOS 位置不遮，避免整列全遮產生 NaN

        hidden = self.transformer(
            x,
            mask                 = causal_mask,
            src_key_padding_mask = padding_mask,
        )  # [B, L, D]  hidden[t] = 歷史 0..t-1 的知識狀態

        # 預測第 t 題：歷史狀態 + 當前題特徵
        pred_input = torch.cat([hidden, question_feat], dim=-1)
        preds = self.pred_layer(pred_input).squeeze(-1)   # [B, L]
        return preds
