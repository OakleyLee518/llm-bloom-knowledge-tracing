#!/bin/bash
export PATH=$PATH:/home/ubuntu/.local/bin
export KT_PLATFORM=hyperstack

screen -dmS experiment bash -c '
  export PATH=$PATH:/home/ubuntu/.local/bin
  export KT_PLATFORM=hyperstack
  cd /home/ubuntu/kt_experiment
  python3 run_all_hyperstack.py --stages xes_baseline 2>&1 | tee /home/ubuntu/run_all.log
'
sleep 3
echo "=== LAUNCHED ==="
screen -ls
tail -5 /home/ubuntu/run_all.log 2>/dev/null
