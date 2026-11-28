#!/bin/bash
# mb_run.sh <preset> <temp outdir> <result folder>
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_PRESET=$1
cd $HOME/bench; out=$2; res=$3
for b in mb_flyaway_v0:20-31 mb_flyaway_v8:20-31 mb_flyaway_v24:20-31 mb_flyaway_v48:20-31 mb_man_v0:60-71 mb_man_v8:60-71 mb_man_v24:60-71 mb_man_v48:60-71; do IFS=: read n r <<< "$b"
  [ -d $HOME/mnt/NOVA_Layer/06_Test/benchmarks/$n/$res ] && [ $(ls $HOME/mnt/NOVA_Layer/06_Test/benchmarks/$n/$res | wc -l) -ge 12 ] && continue
  python3 -c "
import json; from pathlib import Path
d=Path.home()/'mnt/juicefx/ComfyUI/temp/$out'; a,b='$r'.split('-')
json.dump({f'${n}_{i:04d}':str(d/f'${n}_{i:04d}.png') for i in range(int(a),int(b)+1)},open('map_mb.json','w'))"
  python comfy_bridge.py replay $n $r map_mb.json $res 2>&1 | tail -1
done
