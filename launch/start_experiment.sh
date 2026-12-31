#!/bin/bash
# 正式啟動 eedi_baseline 實驗
export PATH=$PATH:/home/ubuntu/.local/bin
export KT_PLATFORM=hyperstack

# 刪除 smoke test 結果
rm -f /home/ubuntu/results/all_results.csv
rm -rf /home/ubuntu/checkpoints/*
echo "Cleaned smoke results"

# 安裝 screen
sudo apt-get install -y screen > /dev/null 2>&1

# 在 screen session 中啟動正式實驗
screen -dmS experiment bash -c '
  export PATH=$PATH:/home/ubuntu/.local/bin
  export KT_PLATFORM=hyperstack
  cd /home/ubuntu/kt_experiment
  python3 run_all_hyperstack.py --stages eedi_baseline 2>&1 | tee /home/ubuntu/run_all.log
'

echo "=== Experiment launched in screen session 'experiment' ==="
echo "To view live output: screen -r experiment"
echo "To detach: Ctrl+A then D"
sleep 3
screen -ls
echo "---"
ps aux | grep run_all_hyperstack | grep -v grep | head -3
