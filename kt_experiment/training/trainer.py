# -*- coding: utf-8 -*-
"""
training/trainer.py
=====================
統一訓練管線，支援：
- 所有 KT 模型（含 DKVMN-KAPS 兩階段）
- Bloom / Baseline 兩種模式
- 斷點續訓
- Early Stopping

v3 修正重點（2026-07-02 code review）：
  [A1] 損失與評估不再 shift：pred[t] 直接對 correct[t]
       （各模型已保證 pred[t] 不含 correct_t，見 models/base.py 慣例）。
  [B4] best_val_auc 獨立存進 checkpoint 並於續訓還原，
       舊版從 last checkpoint 的 metrics 讀（是最後 epoch 的值，不是歷史最佳），
       續訓後較差的 epoch 可能覆蓋 best_model.pth。
  [B4+] scheduler 狀態一併存/還原（舊版續訓後 LR 會重置）。
  [B5] 新增 fit_kaps_stage2()：DKVMN-KAPS 的 XGBoost Stage 2
       （舊版文件宣稱兩階段但代碼不存在）。
"""

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from .checkpoint import CheckpointManager
from models.base import evaluate


class KTTrainer:
    """
    統一的 KT 模型訓練器

    Args:
        model       : KT 模型實例
        model_name  : 模型名稱字串（用於 checkpoint 目錄）
        phase       : 'baseline' | 'direct' | 'reflective'
        completeness: Q-matrix 完整度 (0, 25, 50, 75, 100)
        seed        : 隨機種子
        config      : dict，來自 config.py 的 TRAIN_CONFIG
    """

    def __init__(self, model, model_name, phase, completeness, seed, config):
        self.model        = model
        self.model_name   = model_name
        self.phase        = phase
        self.completeness = completeness
        self.seed         = seed
        self.config       = config
        self.device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.model.to(self.device)

        self.optimizer = Adam(
            model.parameters(),
            lr           = config.get('lr',           1e-3),
            weight_decay = config.get('weight_decay', 1e-5),
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max  = config.get('num_epochs', 100),
            eta_min= 1e-5,
        )

        self.checkpoint = CheckpointManager(
            checkpoint_dir = config['checkpoint_dir'],
            model_name     = model_name,
            strategy       = phase,
            completeness   = completeness,
            seed           = seed,
        )

        self.best_val_auc   = 0.0
        self.patience_count = 0
        self.history        = {'train_loss': [], 'val_auc': [], 'val_acc': [], 'val_rmse': []}

    # ------------------------------------------------------------------
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        n_batches  = 0

        # 進度輸出：第一個 epoch 每 25% 印一次 batch 進度（讓人確認沒卡住）
        n_total   = len(train_loader) if hasattr(train_loader, '__len__') else 0
        log_every = max(1, n_total // 4) if n_total else 0

        for batch in train_loader:
            batch = {k: (v.to(self.device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            self.optimizer.zero_grad()

            output = self.model(batch)
            preds  = output[0] if isinstance(output, tuple) else output

            # [A1] predict-current：pred[t] 對 correct[t]，不 shift
            p = preds
            t = batch['corrects'].float()
            m = batch['mask']

            loss = nn.BCELoss(reduction='none')(p, t)
            loss = (loss * m).sum() / m.sum()
            loss.backward()

            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

            if (getattr(self, '_show_batch_progress', False) and log_every
                    and n_batches % log_every == 0):
                print(f"      batch {n_batches}/{n_total} | "
                      f"avg loss {total_loss / n_batches:.4f}", flush=True)

        self.scheduler.step()
        return total_loss / max(n_batches, 1)

    # ------------------------------------------------------------------
    def fit(self, train_loader, val_loader, test_loader=None, labeled_items=None):
        """
        主訓練迴圈；回傳 test metrics（dkvmn_kaps 額外含 Stage 2 結果）。
        labeled_items：有 Bloom 標籤的 item_id 集合 → 測試時額外回報子集指標。
        （early stopping 仍以整體 val AUC 為準，子集指標只在最終測試計算）
        """

        # 嘗試續訓
        start_epoch = 0
        if self.checkpoint.has_checkpoint():
            ckpt = self.checkpoint.load_checkpoint('last')
            if ckpt:
                self.model.load_state_dict(ckpt['model_state_dict'])
                self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                if ckpt.get('scheduler_state_dict'):
                    self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                # [B4] 還原「歷史最佳」而非最後 epoch 的 val AUC
                self.best_val_auc   = ckpt.get('best_val_auc',
                                      ckpt.get('metrics', {}).get('auc', 0.0))
                self.patience_count = ckpt.get('patience_counter', 0)
                self.history        = ckpt.get('history', self.history)
                start_epoch         = ckpt['epoch'] + 1
                print(f"  ▶ Resumed from epoch {start_epoch} "
                      f"(best val AUC so far: {self.best_val_auc:.4f})")

        num_epochs = self.config.get('num_epochs', 100)
        patience   = self.config.get('patience',   20)

        n_b = len(train_loader) if hasattr(train_loader, '__len__') else '?'
        print(f"  ▶ training: up to {num_epochs} epochs × {n_b} batches "
              f"(patience {patience}, device {self.device})", flush=True)

        import time as _time
        for epoch in range(start_epoch, num_epochs):
            _t0 = _time.time()
            # 只在本次 fit 的第一個 epoch 顯示 batch 級進度
            self._show_batch_progress = (epoch == start_epoch)
            train_loss  = self.train_epoch(train_loader)
            val_metrics = evaluate(self.model, val_loader, self.device)

            self.history['train_loss'].append(train_loss)
            self.history['val_auc'].append(val_metrics['auc'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_rmse'].append(val_metrics['rmse'])

            is_best = val_metrics['auc'] > self.best_val_auc
            if is_best:
                self.best_val_auc   = val_metrics['auc']
                self.patience_count = 0
            else:
                self.patience_count += 1

            self.checkpoint.save_checkpoint(
                epoch            = epoch,
                model            = self.model,
                optimizer        = self.optimizer,
                scheduler        = self.scheduler,
                metrics          = val_metrics,
                history          = self.history,
                patience_counter = self.patience_count,
                best_val_auc     = self.best_val_auc,   # [B4]
                is_best          = is_best,
                is_last          = True,
            )

            # 每個 epoch 都印（含耗時），nohup 下也即時可見
            print(f"  Epoch {epoch+1:3d}/{num_epochs} | Loss {train_loss:.4f} | "
                  f"Val AUC {val_metrics['auc']:.4f} | "
                  f"Acc {val_metrics['accuracy']:.4f} | "
                  f"RMSE {val_metrics['rmse']:.4f} | "
                  f"{(_time.time()-_t0)/60:.1f}min"
                  + (" ★" if is_best else "")
                  + (f" (patience {self.patience_count}/{patience})"
                     if not is_best else ""), flush=True)

            if self.patience_count >= patience:
                print(f"  ⏹ Early stop at epoch {epoch+1}")
                break

        # Final test evaluation（載回 best）
        test_metrics = {}
        if test_loader is not None:
            best_ckpt = self.checkpoint.load_checkpoint('best')
            if best_ckpt:
                self.model.load_state_dict(best_ckpt['model_state_dict'])
            test_metrics = evaluate(self.model, test_loader, self.device,
                                    labeled_items=labeled_items)
            print(f"  🎯 Test (Stage 1) → AUC: {test_metrics['auc']:.4f} | "
                  f"Acc: {test_metrics['accuracy']:.4f} | "
                  f"RMSE: {test_metrics['rmse']:.4f}")
            if 'auc_labeled' in test_metrics:
                print(f"     Labeled-subset → AUC: {test_metrics['auc_labeled']:.4f} "
                      f"(coverage {test_metrics['labeled_coverage']*100:.1f}%)")

            # [B5] DKVMN-KAPS Stage 2: XGBoost on NN features
            if self.model_name == 'dkvmn_kaps':
                try:
                    s2 = self.fit_kaps_stage2(train_loader, test_loader,
                                              labeled_items=labeled_items)
                    print(f"  🎯 Test (Stage 2 XGBoost) → AUC: {s2['auc']:.4f} | "
                          f"Acc: {s2['accuracy']:.4f} | RMSE: {s2['rmse']:.4f}")
                    # 主結果採用 Stage 2（KAPS 設計本意），Stage 1 另存
                    stage1 = test_metrics
                    test_metrics = dict(s2)
                    test_metrics.update({
                        'stage1_auc'     : stage1['auc'],
                        'stage1_accuracy': stage1['accuracy'],
                        'stage1_rmse'    : stage1['rmse'],
                    })
                except Exception as e:
                    print(f"  ⚠️  Stage 2 failed ({e}) — falling back to Stage 1 metrics")

        return test_metrics

    # ------------------------------------------------------------------
    def _extract_kaps_features(self, loader, use_eval_mask=False):
        """
        逐 batch 抽 Stage 2 特徵。
        use_eval_mask=True 時，只抽 eval_mask==1 的位置（暖啟動 test）。
        use_eval_mask=False 時，抽所有 mask==1 的位置（原行為）。
        Returns: X [N, F], y [N], items [N]
        """
        self.model.eval()
        xs, ys, its = [], [], []
        with torch.no_grad():
            for batch in loader:
                batch = {k: (v.to(self.device) if torch.is_tensor(v) else v)
                         for k, v in batch.items()}
                preds, extra = self.model(batch)
                mask = batch['mask'] == 1
                if use_eval_mask:
                    eval_m = batch.get('eval_mask', batch['mask'])
                    m = mask & (eval_m == 1)
                else:
                    m = mask

                ks    = extra['knowledge_states'][m]
                pf    = extra['problem_features'][m]
                ka    = extra['ka_score'][m].unsqueeze(-1)
                ps    = extra['ps_score'][m].unsqueeze(-1)
                p1    = preds[m].unsqueeze(-1)
                bloom = extra['bloom_levels'][m].float().unsqueeze(-1)

                X = torch.cat([ks, pf, ka, ps, p1, bloom], dim=-1)
                xs.append(X.cpu().numpy())
                ys.append(batch['corrects'][m].cpu().numpy())
                its.append(batch['item_ids'][m].cpu().numpy())

        return np.concatenate(xs), np.concatenate(ys), np.concatenate(its)

    def fit_kaps_stage2(self, train_loader, test_loader,
                        warm_test_loader=None, labeled_items=None):
        """
        [B5] Stage 2：XGBoost 以 NN 特徵預測答對機率。
        warm_test_loader：若提供，用暖啟動 loader 抽 test 特徵
        （只取 eval_mask==1 位置），train 特徵仍用冷啟動 loader。
        """
        from xgboost import XGBClassifier
        from sklearn.metrics import roc_auc_score, accuracy_score, mean_squared_error

        print("  🌲 Stage 2: extracting features for XGBoost...")
        X_train, y_train, _      = self._extract_kaps_features(train_loader)
        if warm_test_loader is not None:
            X_test, y_test, items_t = self._extract_kaps_features(
                warm_test_loader, use_eval_mask=True)
            print("    (using warm-start test features)")
        else:
            X_test, y_test, items_t = self._extract_kaps_features(test_loader)

        clf = XGBClassifier(
            n_estimators     = 200,
            max_depth        = 6,
            learning_rate    = 0.1,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            eval_metric      = 'auc',
            random_state     = self.seed,
            n_jobs           = -1,
        )
        clf.fit(X_train, y_train)

        prob = clf.predict_proba(X_test)[:, 1]
        out = {
            'auc'     : roc_auc_score(y_test, prob),
            'accuracy': accuracy_score(y_test, (prob > 0.5).astype(int)),
            'rmse'    : float(np.sqrt(mean_squared_error(y_test, prob))),
        }

        if labeled_items is not None:
            sel = np.isin(items_t, np.fromiter(labeled_items, dtype=items_t.dtype))
            p, t = prob[sel], y_test[sel]
            if len(t) > 0 and len(np.unique(t)) == 2:
                out['auc_labeled']      = roc_auc_score(t, p)
                out['accuracy_labeled'] = accuracy_score(t, (p > 0.5).astype(int))
                out['rmse_labeled']     = float(np.sqrt(mean_squared_error(t, p)))
                out['labeled_coverage'] = float(sel.mean())
        return out
