# -*- coding: utf-8 -*-
"""
config.py
==========
實驗參數集中管理

v3 修正重點（2026-07-02 code review）：
  [A7] PLATFORM 改由環境變數 KT_PLATFORM 控制。
       舊版在 notebook 設 config.PLATFORM 後又 importlib.reload(config)，
       設定會被打回 'local'，在 Hyperstack 上路徑全錯。
       用法：os.environ['KT_PLATFORM'] = 'hyperstack'（在 import config 之前設定）
  [其他] 移除重複定義的 MASKING_LEVELS、無用的 TEST_FILE；
         新增 ANSWER_META_FILE / SUBJECT_META_FILE（A3 / B9 需要）。
"""

import os
from pathlib import Path

# ===========================================================================
# 平台設定（[A7] 環境變數控制，預設 local）
# ===========================================================================
PLATFORM = os.environ.get('KT_PLATFORM', 'local')   # 'local' | 'hyperstack'

# ===========================================================================
# 路徑設定
# ===========================================================================
if PLATFORM == 'local':
    BASE_DIR        = Path(__file__).parent.parent.parent   # 知識追蹤3/
    DATA_DIR        = BASE_DIR / "05_實驗程式碼" / "data" / "data"
    BLOOM_LABEL_DIR = BASE_DIR / "04_資料集與Q-Matrix" / "bloom_labels"
    RESULTS_DIR     = BASE_DIR / "06_實驗結果"
    CHECKPOINT_DIR  = BASE_DIR / "06_實驗結果" / "checkpoints"

elif PLATFORM == 'hyperstack':
    BASE_DIR        = Path("/workspace")
    DATA_DIR        = BASE_DIR / "data"
    BLOOM_LABEL_DIR = BASE_DIR / "bloom_labels"
    RESULTS_DIR     = BASE_DIR / "results"
    CHECKPOINT_DIR  = BASE_DIR / "checkpoints"

else:
    raise ValueError(f"Unknown KT_PLATFORM: {PLATFORM!r} (use 'local' or 'hyperstack')")

# ===========================================================================
# 資料集設定
# ===========================================================================
# ⚠️ Task 3&4：948 道題（Bloom 標註目標 + KT 實驗資料）
TRAIN_FILE        = DATA_DIR / "train_data" / "train_task_3_4.csv"
ANSWER_META_FILE  = DATA_DIR / "metadata" / "answer_metadata_task_3_4.csv"   # [A3] 真實時間
QMATRIX_FILE      = DATA_DIR / "metadata" / "question_metadata_task_3_4.csv"
SUBJECT_META_FILE = DATA_DIR / "metadata" / "subject_metadata.csv"           # [B9] 選最深 subject
IMAGE_DIR         = DATA_DIR / "images"

# ── v4：多資料集設定（notebook 的 DATASET 開關使用）────────────────────
if PLATFORM == 'local':
    # XES3G5M data location (official path under this project's data directory)
    _XES_CANDIDATES = [
        BASE_DIR / "04_資料集與Q-Matrix",
    ]
    _XES_BASE = next(
        (p for p in _XES_CANDIDATES if (p / "XES3G5M_processed").exists()),
        _XES_CANDIDATES[0],   # 都找不到時指向正式位置（載入時會報清楚的錯）
    )
else:  # hyperstack：把 XES3G5M_processed/ 與 XES3G5M/ 上傳到 /workspace/xes_data/
    _XES_BASE = Path("/workspace") / "xes_data"

DATASETS = {
    'eedi': {
        'loader'          : 'eedi',            # data_utils.load_eedi_data
        'train_file'      : TRAIN_FILE,
        'answer_meta_file': ANSWER_META_FILE,
        'qmatrix_file'    : QMATRIX_FILE,
        'subject_meta'    : SUBJECT_META_FILE,
        'bloom_label_dir' : BLOOM_LABEL_DIR,
        'fallback_offset' : 1000,               # item 0–947、skill 33–655
        'num_items'       : 948,
        # Eedi 使用全域 TRAIN_CONFIG（batch=64, lr=1.4e-3）
    },
    'xes3g5m': {
        'loader'          : 'xes',              # data_utils.load_xes_data
        'processed_dir'   : _XES_BASE / "XES3G5M_processed",
        'questions_file'  : _XES_BASE / "XES3G5M" / "XES3G5M" / "metadata" / "questions.json",
        'kc_map_file'     : _XES_BASE / "XES3G5M" / "XES3G5M" / "metadata" / "kc_routes_map.json",
        'bloom_label_dir' : BASE_DIR / "04_資料集與Q-Matrix" / "bloom_labels_xes"
                            if PLATFORM == 'local' else Path("/workspace/bloom_labels_xes"),
        'fallback_offset' : 8000,               # item 0–7651、KC id 0–1174
        'num_items'       : 7652,
        # XES 資料量是 Eedi 的 4 倍，batch 等比放大以維持等效 updates/epoch
        # (Linear Scaling Rule, Goyal et al. 2017)
        'train_config_override': {
            'batch_size': 256,
            'lr'        : 1.4e-3,   # 保守不加大 lr
        },
    },
}

# ===========================================================================
# 實驗設定
# ===========================================================================
MODELS         = ['dkvmn', 'akt', 'gikt', 'lpkt', 'dkvmn_kaps']
# ⚠️ 注意語意：數字代表「Q-matrix 完整度 / 保留率」，不是「遮蔽率」！
# 0 = 完全沒有 Q-matrix，100 = 完整 Q-matrix
# 變數名 masking_pct / MASKING_LEVELS 歷史遺留，實際是 completeness %
MASKING_LEVELS = [0, 25, 50, 75, 100]   # Q-matrix completeness %
PHASES         = ['baseline', 'direct', 'reflective']
SEEDS          = [42, 123, 456]
# [B10] 遮蔽隨機性跟著實驗 seed 走（notebook 中 mask_qmatrix(seed=實驗seed)），
# 同一 seed 內所有模型/phase 用同一組遮蔽（公平比較），
# 不同 seed 換一組遮蔽（誤差棒涵蓋遮蔽變異）。

# ===========================================================================
# 模型超參數
# ===========================================================================
MODEL_CONFIGS = {
    'dkvmn': {
        'embed_dim'   : 128,
        'hidden_dim'  : 128,
        'memory_size' : 50,
        'dropout'     : 0.2,
    },
    'akt': {
        'embed_dim'   : 128,
        'hidden_dim'  : 128,
        'num_heads'   : 8,
        'num_layers'  : 2,
        'dropout'     : 0.2,
    },
    'gikt': {
        'embed_dim'   : 128,
        'hidden_dim'  : 128,
        'memory_size' : 50,
        'dropout'     : 0.2,
    },
    'lpkt': {
        'embed_dim'   : 128,
        'hidden_dim'  : 128,
        'dropout'     : 0.2,
        'use_time'    : False,
    },
    'dkvmn_kaps': {
        'embed_dim'   : 128,
        'hidden_dim'  : 128,
        'memory_size' : 50,
        'dropout'     : 0.2,
    },
}

# ===========================================================================
# 訓練超參數
# ===========================================================================
TRAIN_CONFIG = {
    'batch_size'   : 64,
    'max_seq_len'  : 200,
    'num_epochs'   : 100,
    'patience'     : 10,
    'lr'           : 1.4e-3,
    'weight_decay' : 1e-5,
    'checkpoint_dir': str(CHECKPOINT_DIR),
}

# ===========================================================================
# 結果儲存設定
# ===========================================================================
RESULTS_FILE  = RESULTS_DIR / "all_results.csv"
RESULTS_COLS  = [
    'dataset', 'model', 'phase', 'completeness', 'seed',
    'test_auc', 'test_accuracy', 'test_rmse'
]

# v3 reviewed 2026-07-02
