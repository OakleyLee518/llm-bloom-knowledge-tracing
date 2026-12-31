import torch
from pathlib import Path
from datetime import datetime


class CheckpointManager:
    """
    Checkpoint 管理

    v3 變更（2026-07-02 code review）：
      [B4] 增加 best_val_auc / scheduler 狀態欄位（由 trainer 傳入 kwargs）。
      [C]  移除每 5 epoch 存一份 epoch_XXX.pth（225 runs 會塞爆硬碟），
           只保留 best / last。

    目錄結構：
        checkpoint_dir/
        └── {model_name}/
            └── {phase}_{completeness}pct/
                └── seed_{seed}/
                    ├── best_model.pth
                    └── last_model.pth
    """

    def __init__(self, checkpoint_dir, model_name, strategy, completeness, seed):
        self.run_dir = (
            Path(checkpoint_dir) / model_name /
            f"{strategy}_{completeness}pct" / f"seed_{seed}"
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, epoch, model, optimizer, metrics, history,
                        scheduler=None, patience_counter=0, best_val_auc=0.0,
                        is_best=False, is_last=False, **kwargs):
        ckpt = {
            'epoch'                : epoch,
            'model_state_dict'     : model.state_dict(),
            'optimizer_state_dict' : optimizer.state_dict() if optimizer else None,
            'scheduler_state_dict' : scheduler.state_dict() if scheduler else None,
            'metrics'              : metrics,
            'history'              : history,
            'patience_counter'     : patience_counter,
            'best_val_auc'         : best_val_auc,
            'timestamp'            : datetime.now().isoformat(),
            **kwargs,
        }
        if is_best: torch.save(ckpt, self.run_dir / 'best_model.pth')
        if is_last: torch.save(ckpt, self.run_dir / 'last_model.pth')

    def load_checkpoint(self, checkpoint_type='last'):
        path_map = {
            'last': self.run_dir / 'last_model.pth',
            'best': self.run_dir / 'best_model.pth',
        }
        path = path_map.get(checkpoint_type, self.run_dir / f'{checkpoint_type}.pth')
        if path.exists():
            return torch.load(path, weights_only=False)
        return None

    def has_checkpoint(self):
        return (self.run_dir / 'last_model.pth').exists()
