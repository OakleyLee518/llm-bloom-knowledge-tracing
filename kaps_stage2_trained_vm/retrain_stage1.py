# -*- coding: utf-8 -*-
"""
重新訓練缺權重的 11 個第一階段（PLAN 8.6）。
步驟照 original_frozen/run_all_hyperstack.py 的 run_grid（135–161 行），直接用原版 KTTrainer.fit。
得到的不是 R3 原本的權重。中斷後會從上次的 epoch 接著訓練（原版就有的功能）。
"""
import json
import shutil
import time

import numpy as np
import torch

import train_stage2 as T
from models.base import get_dataloaders
from training.trainer import KTTrainer
from utils.bloom_utils import merge_bloom_labels
from utils.data_utils import mask_qmatrix, prepare_data


def retrain(ds, phase, pct, seed, splits, full_q, ckpt_dir, num_epochs=None):
    """回傳（權重檔, 訓練資訊）。"""
    rd = ckpt_dir / 'dkvmn_kaps' / f'{ds}_{phase}_{pct}pct' / f'seed_{seed}'
    info = rd / 'TRAINED.json'
    if info.exists():
        return rd / 'best_model.pth', json.loads(info.read_text(encoding='utf-8'))
    tc = T.train_cfg(ds)
    tc['checkpoint_dir'] = str(ckpt_dir)
    if num_epochs:
        tc['num_epochs'] = num_epochs
    last, resumed = rd / 'last_model.pth', 0
    if last.exists():
        try:
            resumed = torch.load(last, map_location='cpu', weights_only=False)['epoch'] + 1
            torch.load(rd / 'best_model.pth', map_location='cpu', weights_only=False)
        except Exception:                        # 存到一半被中斷，檔案壞了就從頭來
            shutil.rmtree(rd)
            resumed = 0
    t0 = time.time()

    torch.manual_seed(seed)
    np.random.seed(seed)
    labels = T.load_labels(ds, phase)
    if labels is not None:
        splits = [merge_bloom_labels(d.copy(), labels) for d in splits]
    q = mask_qmatrix(full_q, pct, seed=seed)
    n, fb = T.SPECS[ds]
    tr, vl, te = (prepare_data(d, q, fallback_offset=fb) for d in splits)
    tl, vlo, _ = get_dataloaders(tr, vl, te, batch_size=tc['batch_size'], max_seq_len=tc['max_seq_len'],
                                 use_bloom=labels is not None)
    model = T.create_model('dkvmn_kaps', n, fb + n, T.cfg.MODEL_CONFIGS['dkvmn_kaps'].copy(),
                           use_bloom=labels is not None)
    trainer = KTTrainer(model, 'dkvmn_kaps', f'{ds}_{phase}', pct, seed, tc)
    trainer.fit(tl, vlo)                         # 不給測試集
    h = trainer.history['val_auc']
    out = dict(epochs=len(h), best_epoch=int(np.argmax(h)) + 1, best_val_auc=float(trainer.best_val_auc),
               resumed_from_epoch=resumed, seconds=round(time.time() - t0, 1))
    info.write_text(json.dumps(out), encoding='utf-8')
    return rd / 'best_model.pth', out
