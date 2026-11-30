#!/bin/bash
# score_range.sh name:first-last ...  (model_d8 vs model_f48, edge MAE / gross / dtSSD)
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src
B=$HOME/mnt/NOVA_Layer/06_Test/benchmarks; T=$HOME/mnt/NOVA_Layer/02_Source/tools/comfyui_matting_benchmark.py
for s in "$@"; do IFS=: read n r <<< "$s"; D="--detail $B/$n/model_d8"; [ -d $B/$n/model_f48 ] && D="$D --detail $B/$n/model_f48"
  echo "== $n ($r)"; timeout 100 python $T score --truth $B/$n/keyer --masks $B/$n/masks --valid $B/$n/valid $D --range $r --rows 45:1030 2>&1 | tail -2; done
