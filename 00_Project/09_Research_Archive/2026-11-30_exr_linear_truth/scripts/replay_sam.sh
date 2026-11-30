#!/bin/bash
# replay_sam.sh d|f name:first-last ... -> model_s8 / model_s48 from s_out_d|f with SAM 2.1 Small masks
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_MASKS=sam2s_shape_masks
cd $HOME/bench; d=$1; shift
[ $d = d ] && { pr=default; res=model_s8; } || { pr=flying_hair; res=model_s48; }
for s in "$@"; do IFS=: read n r <<< "$s"; a=${r%-*}; b=${r#*-}
  python3 -c "
import json; from pathlib import Path
d=Path.home()/'mnt/juicefx/ComfyUI/temp/s_out_$d'
json.dump({f'${n}_{i:04d}':str(d/f'${n}_{i:04d}.png') for i in range($a,$b+1)},open('map_s$d.json','w'))"
  NOVA_BENCH_PRESET=$pr python comfy_bridge.py replay $n $r map_s$d.json $res 2>&1 | tail -1
done
