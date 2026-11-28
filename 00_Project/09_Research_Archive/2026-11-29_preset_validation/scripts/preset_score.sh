#!/bin/bash
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src
B=$HOME/mnt/NOVA_Layer/06_Test/benchmarks; T=$HOME/mnt/NOVA_Layer/02_Source/tools/comfyui_matting_benchmark.py
for b in short_hair:100-121:comfy_hr2k_1280_16rs long_hair:180-203:comfy_hr2k_1280_16rs kb_102_013_man:60-83:in_rs kb_101_056_flyaway:20-43:in_rs kb_102_008_messy:8-31:in_rs kb_116_028_longback:10-33:in_rs kb_102_014_green:10-33:in_rs; do
  IFS=: read n r hair <<< "$b"; V=""; [ -d $B/$n/valid ] && V="--valid $B/$n/valid"
  echo "== $n (default / hair / motion)"
  python $T score --truth $B/$n/keyer --masks $B/$n/masks $V --detail $B/$n/preset_default --detail $B/$n/$hair --detail $B/$n/motion_smoothed --range $r --rows 45:1030 2>&1 | tail -3
done
