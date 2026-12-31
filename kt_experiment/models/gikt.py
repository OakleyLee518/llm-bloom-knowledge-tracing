# -*- coding: utf-8 -*-
"""
models/gikt.py
===============
GIKT-style graph-informed KT（含 Bloom 整合，簡化版）
Reference: Yang et al. (2021) "GIKT: A Graph-based Interaction Model for
Knowledge Tracing" ECML-PKDD
（註：完整 GIKT 需要 item-concept 鄰接圖與多層傳播；此版僅在 item–skill
  兩節點間做注意力聚合，論文表述請用 "GIKT-style / simplified"）

預測慣例（[A1]，v3 重構）：
  pred[t] = P(correct_t | 互動 0..t-1, 第 t 題的 graph 特徵)

  舊版問題：LSTM 輸入含 correct_t，lstm_out[t] 再與第 t 題特徵 concat 預測
  → 不 shift 就洩漏、shift 了 query 又對錯題。
  新版：LSTM 吃 shift_right(互動)，位置 t 的知識狀態只含 0..t-1，
  再與「當前題」的 GAT 特徵 concat 預測第 t 題。

v3 其他修正：
  [B6] 移除 padding_idx=0（Eedi 的 item 0 / skill 0 是真實 ID，
       舊版把真題當 padding 凍結）；embedding 大小與其他模型統一為 num_items。
  [B6] 移除從未使用的 default_adj buffer（948² 的死記憶體）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseKTModel, NUM_BLOOMS, shift_right


class GraphAttentionLayer(nn.Module):
    """單層圖注意力，用於 item ↔ skill 的訊息傳遞"""

    def __init__(self, in_dim, out_dim, dropout=0.2):
        super().__init__()
        self.W    = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Linear(out_dim * 2, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, adj):
        """
        h  : [B, N, in_dim]  node features
        adj: [N, N] adjacency matrix, values in [0,1]
        """
        Wh = self.W(h)                                          # [B, N, out_dim]
        N  = Wh.size(1)

        Wh_i = Wh.unsqueeze(2).expand(-1, -1, N, -1)           # [B, N, N, out_dim]
        Wh_j = Wh.unsqueeze(1).expand(-1, N, -1, -1)           # [B, N, N, out_dim]
        e    = self.attn(torch.cat([Wh_i, Wh_j], dim=-1)).squeeze(-1)  # [B, N, N]

        zero_mask = (adj == 0).unsqueeze(0)
        e         = e.masked_fill(zero_mask, float('-inf'))
        alpha     = F.softmax(e, dim=-1)
        alpha     = self.drop(alpha)

        return torch.matmul(alpha, Wh)                         # [B, N, out_dim]


class GIKTModel(BaseKTModel):

    def __init__(self, num_items, num_skills, embed_dim=128, memory_size=50,
                 hidden_dim=128, dropout=0.2, num_blooms=NUM_BLOOMS, use_bloom=True):
        super().__init__(num_items, num_skills, embed_dim, dropout, num_blooms, use_bloom)

        self.memory_size = memory_size
        self.hidden_dim  = hidden_dim

        # Embeddings（[B6] 不再用 padding_idx=0，item/skill 0 是真實 ID）
        self.item_embed    = nn.Embedding(num_items,  embed_dim)
        self.skill_embed   = nn.Embedding(num_skills, embed_dim)
        self.bloom_embed   = self.make_bloom_embedding(embed_dim)
        self.correct_embed = nn.Embedding(2, embed_dim)

        # Graph attention layer (item ↔ skill interaction)
        self.gat = GraphAttentionLayer(embed_dim, embed_dim, dropout)

        # LSTM for temporal knowledge state（吃 shift 後的互動）
        lstm_in = embed_dim * 2   # item_gat + correct
        self.lstm = nn.LSTM(
            input_size  = lstm_in,
            hidden_size = hidden_dim,
            num_layers  = 1,
            batch_first = True,
        )

        # Prediction：歷史知識狀態 + 當前題 GAT 特徵
        self.pred_layer = nn.Sequential(
            nn.Linear(hidden_dim + embed_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, batch):
        item_ids     = batch['item_ids']
        skill_ids    = batch['skill_ids']
        bloom_levels = batch['bloom_levels']
        corrects     = batch['corrects']

        B, L   = item_ids.size()
        device = item_ids.device

        # Item node feature（with Bloom）
        item_emb  = self.item_embed(item_ids)      # [B, L, D]
        skill_emb = self.skill_embed(skill_ids)    # [B, L, D]

        if self.use_bloom:
            bloom_emb = self.bloom_embed(bloom_levels)
            node_feat = item_emb + bloom_emb
        else:
            node_feat = item_emb

        # Graph attention（item ↔ skill 兩節點）
        two_nodes = torch.stack([node_feat, skill_emb], dim=2)   # [B, L, 2, D]
        adj2      = torch.ones(2, 2, device=device)
        two_nodes_flat  = two_nodes.view(B * L, 2, self.embed_dim)
        aggregated_flat = self.gat(two_nodes_flat, adj2)          # [B*L, 2, D]
        aggregated      = aggregated_flat.view(B, L, 2, self.embed_dim)
        item_gat  = aggregated[:, :, 0, :]                        # [B, L, D]

        # [A1] LSTM 吃右移後的互動：位置 t 只含互動 0..t-1
        correct_emb = self.correct_embed(corrects)                # [B, L, D]
        interaction = torch.cat([item_gat, correct_emb], dim=-1)  # [B, L, 2D]
        history     = shift_right(interaction)

        lstm_out, _ = self.lstm(history)                          # [B, L, H]

        # 預測第 t 題：歷史狀態 + 當前題 GAT 特徵（不含 correct_t）
        pred_input = torch.cat([lstm_out, item_gat], dim=-1)      # [B, L, H+D]
        preds      = self.pred_layer(pred_input).squeeze(-1)      # [B, L]

        return preds
