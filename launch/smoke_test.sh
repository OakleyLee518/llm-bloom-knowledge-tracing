#!/bin/bash
# 建立 /workspace -> /home/ubuntu 的 symlink，讓 config.py 路徑正確
sudo ln -sf /home/ubuntu /workspace
export PATH=$PATH:/home/ubuntu/.local/bin

# 建立必要目錄
mkdir -p /home/ubuntu/results
mkdir -p /home/ubuntu/checkpoints
mkdir -p /home/ubuntu/bloom_labels
mkdir -p /home/ubuntu/bloom_labels_xes

echo "=== Layout Check ==="
ls /workspace/kt_experiment/
echo "---"
ls /workspace/data/
echo "=== GPU Check ==="
python3 -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"
echo "=== Smoke Test ==="
cd /home/ubuntu/kt_experiment
export KT_PLATFORM=hyperstack
python3 run_all_hyperstack.py --smoke --stages eedi_baseline 2>&1 | tail -40
