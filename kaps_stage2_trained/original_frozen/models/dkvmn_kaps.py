# -*- coding: utf-8 -*-
"""
models/dkvmn_kaps.py
=====================
DKVMN-KAPS with Bloom-aware memory（含 Bloom 整合）

兩階段訓練：
  Stage 1: DKVMN Neural Network（含 Bloom write 整合）— trainer.fit() 訓練
  Stage 2: XGBoost（使用 NN 輸出特徵 + Bloom level 作為特徵）
           — v3 於 trainer.py 的 fit_kaps_stage2() 實作（舊版宣稱有但不存在，B5）

預測慣例（[A1]）：與 DKVMN 相同，pred[t] 在 write t 之前產生 → 無洩漏，不 shift。

v3 修正：
  [B5] HierarchicalCNN 改為 causal convolution（左 padding）。
       舊版 kernel 3/5 置中卷積會看到未來 1–2 個 timestep，
       若 Stage 2 拿這些特徵，就有未來洩漏。
  [Bloom] embedding 改 num_blooms+1、padding_idx=0。
  移除死參數 read_proj。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseKTModel, NUM_BLOOMS


class CausalHierarchicalCNN(nn.Module):
    """Multi-scale CAUSAL CNN for temporal feature extraction（KAPS 核心）

    [B5] 每個 conv 只在左側 padding (k-1)，位置 t 的輸出僅依賴 ≤ t 的輸入。
    """

    def __init__(self, input_dim, hidden_dim, num_filters=64):
        super().__init__()
        self.input_proj  = nn.Linear(input_dim, hidden_dim)
        self.conv1 = nn.Conv1d(hidden_dim, num_filters, kernel_size=1, padding=0)
        self.conv3 = nn.Conv1d(hidden_dim, num_filters, kernel_size=3, padding=0)
        self.conv5 = nn.Conv1d(hidden_dim, num_filters, kernel_size=5, padding=0)
        self.output_proj = nn.Linear(num_filters * 3, hidden_dim)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        """x: [B, L, input_dim] → [B, L, hidden_dim]（causal）"""
        x = self.input_proj(x).transpose(1, 2)   # [B, H, L]
        c = torch.cat([
            F.relu(self.conv1(x)),                        # k=1 本來就 causal
            F.relu(self.conv3(F.pad(x, (2, 0)))),         # 左 pad k-1=2
            F.relu(self.conv5(F.pad(x, (4, 0)))),         # 左 pad k-1=4
        ], dim=1).transpose(1, 2)                 # [B, L, 3F]
        return self.drop(self.output_proj(c))


class DKVMNKAPSModel(BaseKTModel):
    """
    DKVMN-KAPS with Bloom-aware write mechanism

    forward() returns (preds, extra_outputs)：
      extra_outputs 供 Stage 2 XGBoost 使用，所有特徵皆為 causal（無未來/答案洩漏）：
        knowledge_states[t] : write t 之前的記憶讀取（僅含歷史）
        ka/ps score[t]      : causal CNN 特徵的預測
        problem_features[t] : 當前題 item(+bloom) 特徵（不含 correct）
        bloom_levels[t]     : 1..6（baseline 時全 0）
    """

    def __init__(self, num_items, num_skills, embed_dim=128,
                 memory_size=50, hidden_dim=128, dropout=0.2,
                 num_blooms=NUM_BLOOMS, use_bloom=True):
        super().__init__(num_items, num_skills, embed_dim, dropout, num_blooms, use_bloom)

        self.memory_size = memory_size
        self.hidden_dim  = hidden_dim

        # Embeddings
        self.item_embed  = nn.Embedding(num_items,  embed_dim)
        self.skill_embed = nn.Embedding(num_skills, embed_dim)
        self.bloom_embed = self.make_bloom_embedding(embed_dim)

        # Key Memory
        self.key_memory = nn.Parameter(torch.randn(memory_size, embed_dim))

        # Write operation（Bloom-aware）
        if use_bloom:
            write_in_dim = embed_dim * 2 + 1
        else:
            write_in_dim = embed_dim + 1

        self.erase_layer = nn.Linear(write_in_dim, hidden_dim)
        self.add_layer   = nn.Linear(write_in_dim, hidden_dim)

        # KAPS causal CNN
        self.hierarchical_cnn = CausalHierarchicalCNN(hidden_dim, hidden_dim, num_filters=64)

        # KA / PS predictors
        self.ka_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1), nn.Sigmoid(),
        )
        self.ps_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1), nn.Sigmoid(),
        )

        # Problem feature extractor
        if use_bloom:
            self.problem_feature = nn.Sequential(
                nn.Linear(embed_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
            )
        else:
            self.problem_feature = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)
            )

        # Stage 1 prediction
        if use_bloom:
            pred_in = hidden_dim + embed_dim
        else:
            pred_in = hidden_dim

        self.pred_layer = nn.Sequential(
            nn.Linear(pred_in, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1), nn.Sigmoid(),
        )

    def _attention(self, query):
        corr = torch.matmul(query.unsqueeze(1), self.key_memory.T)  # [B, 1, M]
        return F.softmax(corr, dim=-1)

    def read(self, skill_embed, value_memory):
        attn = self._attention(skill_embed)
        return torch.matmul(attn, value_memory).squeeze(1), attn.squeeze(1)

    def write(self, skill_embed, bloom_embed, correct, value_memory, attention):
        correct_f = correct.float().unsqueeze(-1)

        if self.use_bloom:
            write_input = torch.cat([skill_embed, bloom_embed, correct_f], dim=-1)
        else:
            write_input = torch.cat([skill_embed, correct_f], dim=-1)

        erase = torch.sigmoid(self.erase_layer(write_input))   # [B, H]
        add   = torch.tanh(self.add_layer(write_input))        # [B, H]

        attn_T = attention.unsqueeze(2)                        # [B, M, 1]
        erase_m= torch.matmul(attn_T, erase.unsqueeze(1))     # [B, M, H]
        add_m  = torch.matmul(attn_T, add.unsqueeze(1))       # [B, M, H]

        return value_memory * (1 - erase_m) + add_m

    def forward(self, batch):
        item_ids     = batch['item_ids']
        skill_ids    = batch['skill_ids']
        bloom_levels = batch['bloom_levels']
        corrects     = batch['corrects']
        mask         = batch['mask']

        B, L   = item_ids.size()
        device = item_ids.device

        item_emb  = self.item_embed(item_ids)      # [B, L, D]
        skill_emb = self.skill_embed(skill_ids)    # [B, L, D]
        bloom_emb = self.bloom_embed(bloom_levels) # [B, L, D]

        value_memory = torch.zeros(B, self.memory_size, self.hidden_dim, device=device)
        preds        = []
        read_states  = []

        for t in range(L):
            s = skill_emb[:, t, :]
            b = bloom_emb[:, t, :]

            read_content, attention = self.read(s, value_memory)
            read_states.append(read_content.unsqueeze(1))

            # Predict 第 t 題（write 之前 → 無洩漏）
            if self.use_bloom:
                pred_input = torch.cat([read_content, b], dim=-1)
            else:
                pred_input = read_content

            pred = self.pred_layer(pred_input).squeeze(-1)
            preds.append(pred)

            value_memory = self.write(s, b, corrects[:, t], value_memory, attention)

        preds_t          = torch.stack(preds, dim=1)                  # [B, L]
        knowledge_states = torch.cat(read_states, dim=1)              # [B, L, H]

        # KAPS causal CNN features（[B5] 只看 ≤ t）
        cnn_feat  = self.hierarchical_cnn(knowledge_states)           # [B, L, H]
        ka        = self.ka_predictor(cnn_feat).squeeze(-1) * mask
        ps_3d     = self.ps_predictor(cnn_feat)                       # [B, L, 1]
        ps        = ps_3d.squeeze(-1) * mask

        # Problem features（with bloom for Stage 2；不含 correct）
        if self.use_bloom:
            prob_input = torch.cat([item_emb, bloom_emb], dim=-1)
        else:
            prob_input = item_emb

        prob_feat = self.problem_feature(prob_input)                  # [B, L, H]

        extra = {
            'knowledge_states'         : knowledge_states,
            'problem_solving_abilities': ps_3d,
            'problem_features'         : prob_feat,
            'ka_score'                 : ka,
            'ps_score'                 : ps,
            'bloom_levels'             : bloom_levels,   # for XGBoost Stage 2
        }

        return preds_t * mask, extra
