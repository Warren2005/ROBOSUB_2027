#!/bin/zsh
cd /Users/wld/Documents/SubBots/harness/slalom
for seed in 0 1 2; do
  for init in stock rs25; do
    /private/tmp/claude-501/-Users-wld-Documents-SubBots/c0973c37-b99e-4c67-82f5-c386cece38b2/scratchpad/venv/bin/python train_eval.py $init $seed > logs_${init}_s${seed}.txt 2>&1
    echo "done $init $seed" >> progress.txt
  done
done
echo ALLDONE >> progress.txt
