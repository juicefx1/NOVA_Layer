#!/bin/bash
# usage: kb_run.sh <variant: rs|bc> <name:range> ...  replay ComfyUI masks for keyed benchmarks
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src
cd $HOME/bench; v=$1; shift
for b in "$@"; do IFS=: read n r <<< "$b"
  python3 -c "
import json; from pathlib import Path
d=Path.home()/'mnt/juicefx/ComfyUI/temp/kb_out_$v'; a,b='$r'.split('-')
json.dump({f'${n}_{i:04d}':str(d/f'${n}_{i:04d}.png') for i in range(int(a),int(b)+1)},open('map_kb_$v.json','w'))"
  python comfy_bridge.py replay $n $r map_kb_$v.json in_$v 2>&1 | tail -1
done
