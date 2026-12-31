#!/bin/bash
export PATH=$PATH:/home/ubuntu/.local/bin
export KT_PLATFORM=hyperstack

# 1. Kill old experiment
pkill -f "run_all_hyperstack" 2>/dev/null
screen -X -S experiment quit 2>/dev/null
sleep 2

# 2. Clean old results
rm -f /home/ubuntu/results/all_results.csv
rm -rf /home/ubuntu/checkpoints/*

# 3. Update config: Plan B (batch=64, lr=1.4e-3, patience=10, epochs=100)
python3 -c "
p = '/home/ubuntu/kt_experiment/config.py'
t = open(p).read()
import re
t = re.sub(r\"'batch_size'\s*:\s*\d+\", \"'batch_size'   : 64\", t)
t = re.sub(r\"'num_epochs'\s*:\s*\d+\", \"'num_epochs'   : 100\", t)
t = re.sub(r\"'patience'\s*:\s*\d+\", \"'patience'     : 10\", t)
t = re.sub(r\"'lr'\s*:\s*[\d.e\-]+\", \"'lr'           : 1.4e-3\", t)
open(p, 'w').write(t)
print('Config updated to Plan B')
"
echo "=== Verify config ==="
grep -E "batch_size|num_epochs|patience|'lr'" /home/ubuntu/kt_experiment/config.py

# 4. Relaunch
screen -dmS experiment bash -c '
  export PATH=$PATH:/home/ubuntu/.local/bin
  export KT_PLATFORM=hyperstack
  cd /home/ubuntu/kt_experiment
  python3 run_all_hyperstack.py --stages eedi_baseline 2>&1 | tee /home/ubuntu/run_all.log
'
sleep 3
echo "=== LAUNCHED ==="
screen -ls
