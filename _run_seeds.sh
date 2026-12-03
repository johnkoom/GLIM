#!/bin/bash
cd "C:/Users/kenlu/OneDrive/바탕 화면/글림파일들"
for S in 2062 3063; do
  python -X utf8 -u GLIM_62_PRESCRIPTION_TRACKS_LOCAL.py \
    --tracks A,B,F --seed $S --log-every 2000 \
    --out "glim_62_seed${S}_results.json" >> GLIM_62_SEEDS.stdout.log 2>&1
done
echo "SEEDS_DONE"
