#!/bin/bash
# replay_range.sh d|f name:first-last ...  -> model_d8 / model_f48 from m_out_d|f (missing frames skipped)
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_MASKS=masks_model
cd $HOME/bench; d=$1; shift
[ $d = d ] && { pr=default; res=model_d8; } || { pr=flying_hair; res=model_f48; }
for s in "$@"; do IFS=: read n r <<< "$s"; a=${r%-*}; b=${r#*-}
  python3 -c "
import json; from pathlib import Path
d=Path.home()/'mnt/juicefx/ComfyUI/temp/m_out_$d'
json.dump({f'${n}_{i:04d}':str(d/f'${n}_{i:04d}.png') for i in range($a,$b+1)},open('map_r$d.json','w'))"
  NOVA_BENCH_PRESET=$pr python comfy_bridge.py replay $n $r map_r$d.json $res 2>&1 | tail -1
done
