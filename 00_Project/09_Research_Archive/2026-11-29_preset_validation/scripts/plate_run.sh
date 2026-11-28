#!/bin/bash
# plate_run.sh <preset> <outdir-in-temp> <result-folder> name:range ...
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_FRAMES=plate NOVA_BENCH_PRESET=$1
cd $HOME/bench; out=$2; res=$3; shift 3
for b in "$@"; do IFS=: read n r <<< "$b"
  python3 -c "
import json; from pathlib import Path
d=Path.home()/'mnt/juicefx/ComfyUI/temp/$out'; a,b='$r'.split('-')
json.dump({f'${n}_{i:04d}':str(d/f'${n}_{i:04d}.png') for i in range(int(a),int(b)+1)},open('map_plate.json','w'))"
  python comfy_bridge.py replay $n $r map_plate.json $res 2>&1 | tail -1
done
