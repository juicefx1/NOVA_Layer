#!/bin/bash
# replay_model.sh name:first ... -> model_d8 (8 px) and model_f48 (48 px) alphas from masks_model
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_MASKS=masks_model
cd $HOME/bench
for s in "$@"; do IFS=: read n a <<< "$s"; r=$a-$((a+11))
  for p in default:d:model_d8 flying_hair:f:model_f48; do IFS=: read pr d res <<< "$p"
    python3 -c "
import json; from pathlib import Path
d=Path.home()/'mnt/juicefx/ComfyUI/temp/m_out_$d'
json.dump({f'${n}_{i:04d}':str(d/f'${n}_{i:04d}.png') for i in range($a,$a+12)},open('map_m.json','w'))"
    NOVA_BENCH_PRESET=$pr python comfy_bridge.py replay $n $r map_m.json $res >/dev/null 2>&1 || echo "FAIL $n $pr"
  done; echo "$n replayed"
done
