#!/bin/bash
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_PRESET=default
cd $HOME/bench
for b in "$@"; do IFS=: read n r <<< "$b"
  python3 -c "
import json; from pathlib import Path
d=Path.home()/'mnt/juicefx/ComfyUI/temp/out_defbc'; a,b='$r'.split('-')
json.dump({f'${n}_{i:04d}':str(d/f'${n}_{i:04d}.png') for i in range(int(a),int(b)+1)},open('map_defbc.json','w'))"
  python comfy_bridge.py replay $n $r map_defbc.json default_bicubic 2>&1 | tail -1
done
