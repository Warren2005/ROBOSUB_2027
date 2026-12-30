#!/bin/zsh
# Variant B: train on nearest-pole-only labels, 2 initialisations x 3 seeds. Activate your venv first.
cd "$(dirname "$0")"
for seed in 0 1 2; do
  for init in stock rs25; do
    python train_nearest.py $init $seed > logs_nearest_${init}_s${seed}.txt 2>&1
    echo "done nearest $init $seed" >> progress_nearest.txt
  done
done
echo ALLDONE >> progress_nearest.txt
