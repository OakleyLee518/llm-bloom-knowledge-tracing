# -*- coding: utf-8 -*-
"""
models/dkvmn.py
==================
DKVMN: Dynamic Key-Value Memory Network（含修正版 Bloom 整合）
Reference: Zhang et al. (2017) WWW

預測慣例（[A1]）：
  pred[t] = P(correct_t | memory after writes 0..t-1, skill_t, bloom_t)
  read/predict 在 write 之前 → 天然無洩漏，訓練與評估「不做 shift」。

Bloom 整合：
  - Read:  standard (skill-based attention over key memory)
  - Write: write_input = cat([skill_embed, bloom_embed, correct]) → Bloom 影響記憶更新
  - Predict: cat([read_content, bloom_embed]) → Bloom 也參與預測

v3 變更：
  - bloom embedding 改為 num_blooms+1、padding_idx=0（bloom 值域 1..6，0=padding）
  - 移除從未使用的 item_embed / read_proj（死參數）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseKTModel, NUM_BLOOMS


class DKVMNModel(BaseKTModel):

    def __init__(self, num_items, num_skills, embed_dim=128, memory_size=50,
                 hidden_dim=128, dropout=0.2, num_blooms=NUM_BLOOMS, use_bloom=True):
        super().__init__(num_items, num_skills, embed_dim, dropout, num_blooms, use_bloom)

        self.memory_size = memory_size
        self.hidden_dim  = hidden_dim

        # Core embeddings
        self.skill_embed = nn.Embedding(num_skills, embed_dim)
        self.bloom_embed = self.make_bloom_embedding(embed_dim)

        # Key Memory（fixed structure, learnable）
        self.key_memory = nn.Parameter(torch.randn(memory_size, embed_dim))

        # Write operation（Bloom-aware: input is skill + bloom + correct）
        if use_bloom:
            write_in_dim = embed_dim * 2 + 1   # skill + bloom + scalar_correct
        else:
            write_in_dim = embed_dim + 1        # skill + scalar_correct

        self.erase_layer = nn.Linear(write_in_dim, hidden_dim)
        self.add_layer   = nn.Linear(write_in_dim, hidden_dim)

        # Prediction（Bloom-aware: read_content + bloom）
        if use_bloom:
            pred_in_dim = hidden_dim + embed_dim
        else:
            pred_in_dim = hidden_dim

        self.pred_layer = nn.Sequential(
            nn.Linear(pred_in_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def init_value_memory(self, batch_size, device):
        return torch.zeros(batch_size, self.memory_size, self.hidden_dim, device=device)

    def _attention(self, query_embed):
        corr = torch.matmul(query_embed.unsqueeze(1), self.key_memory.T)  # [B, 1, M]
        return F.softmax(corr, dim=-1)                                      # [B, 1, M]

    def read(self, skill_embed, value_memory):
        attn         = self._attention(skill_embed)                          # [B, 1, M]
        read_content = torch.matmul(attn, value_memory).squeeze(1)          # [B, H]
        return read_content

    def write(self, skill_embed, bloom_embed, correct, value_memory):
        correct_f = correct.float().unsqueeze(-1)                            # [B, 1]

        if self.use_bloom:
            write_input = torch.cat([skill_embed, bloom_embed, correct_f], dim=-1)
        else:
            write_input = torch.cat([skill_embed, correct_f], dim=-1)

        attn  = self._attention(skill_embed)                                 # [B, 1, M]

        erase = torch.sigmoid(self.erase_layer(write_input)).unsqueeze(1)   # [B, 1, H]
        add   = torch.tanh(self.add_layer(write_input)).unsqueeze(1)        # [B, 1, H]

        attn_T        = attn.transpose(1, 2)                                 # [B, M, 1]
        erase_matrix  = torch.matmul(attn_T, erase)                         # [B, M, H]
        add_matrix    = torch.matmul(attn_T, add)                           # [B, M, H]

        value_memory = value_memory * (1 - erase_matrix) + add_matrix
        return value_memory

    def forward(self, batch):
        skill_ids    = batch['skill_ids']
        bloom_levels = batch['bloom_levels']
        corrects     = batch['corrects']

        B, L   = skill_ids.size()
        device = skill_ids.device

        skill_embeds = self.skill_embed(skill_ids)    # [B, L, D]
        bloom_embeds = self.bloom_embed(bloom_levels) # [B, L, D]

        value_memory = self.init_value_memory(B, device)
        preds = []

        for t in range(L):
            s_emb = skill_embeds[:, t, :]   # [B, D]
            b_emb = bloom_embeds[:, t, :]   # [B, D]

            # Read current knowledge state（write 之前 → 無洩漏）
            read_content = self.read(s_emb, value_memory)

            # Predict 第 t 題
            if self.use_bloom:
                pred_input = torch.cat([read_content, b_emb], dim=-1)
            else:
                pred_input = read_content

            pred = self.pred_layer(pred_input).squeeze(-1)   # [B]
            preds.append(pred)

            # Write with Bloom-aware update
            value_memory = self.write(s_emb, b_emb, corrects[:, t], value_memory)

        return torch.stack(preds, dim=1)   # [B, L]
