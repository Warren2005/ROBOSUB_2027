#!/bin/zsh
# Runs the 6 slalom fine-tunes (2 initialisations x 3 seeds), then evaluates each once on all splits.
# Activate your virtual environment first (e.g. `source .venv/bin/activate`) so `python` has ultralytics installed.
cd "$(dirname "$0")"
for seed in 0 1 2; do
  for init in stock rs25; do
    python train_eval.py $init $seed > logs_${init}_s${seed}.txt 2>&1
    echo "done $init $seed" >> progress.txt
  done
done
echo ALLDONE >> progress.txt
