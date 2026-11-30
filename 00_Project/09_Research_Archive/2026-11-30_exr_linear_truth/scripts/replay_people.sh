#!/bin/bash
# replay_people.sh GROUP FIRST-LAST : per-object 8 px replays from p_out_d -> OBJ/model_p8
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_MASKS=sam2s_shape_masks NOVA_BENCH_PRESET=default
cd $HOME/bench; g=$1; r=$2; a=${r%-*}; b=${r#*-}
for o in $(cd $HOME/mnt/NOVA_Layer/06_Test/benchmarks && ls -d ${g}_o*); do
  python3 -c "
import json; from pathlib import Path
d=Path.home()/'mnt/juicefx/ComfyUI/temp/p_out_d'
json.dump({f'${o}_{i:04d}':str(d/f'${o}_{i:04d}.png') for i in range($a,$b+1)},open('map_pp.json','w'))"
  python comfy_bridge.py replay $o $r map_pp.json model_p8 >/dev/null 2>&1 || echo "FAIL $o"
done; echo "$g replayed"
