#!/bin/bash
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src
B=$HOME/mnt/NOVA_Layer/06_Test/benchmarks; T=$HOME/mnt/NOVA_Layer/02_Source/tools/comfyui_matting_benchmark.py
for s in "$@"; do IFS=: read n a <<< "$s"; V=""; [ -d $B/$n/valid ] && V="--valid $B/$n/valid"
  echo "== $n ($a-$((a+11)))"
  timeout 55 python $T score --truth $B/$n/keyer --masks $B/$n/masks $V --detail $B/$n/model_d8 --detail $B/$n/model_f48 --range $a-$((a+11)) --rows 45:1030 2>&1 | tail -2
done
