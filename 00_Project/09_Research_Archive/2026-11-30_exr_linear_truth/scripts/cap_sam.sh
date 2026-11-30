#!/bin/bash
# cap_sam.sh name:first-last ... -> crops (8 px / 48 px presets) with SAM 2.1 Small masks
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_MASKS=sam2s_shape_masks
C=$HOME/mnt/juicefx/ComfyUI/temp; mkdir -p $C/nova_bench_sd $C/nova_bench_sf $C/nova_bench; cd $HOME/bench
for s in "$@"; do IFS=: read n r <<< "$s"
  for p in default:sd flying_hair:sf; do IFS=: read pr d <<< "$p"
    rm -f $C/nova_bench/${n}_*; NOVA_BENCH_PRESET=$pr python comfy_bridge.py capture $n $r >/dev/null 2>&1 || echo "FAIL $n $pr"
    mv $C/nova_bench/${n}_* $C/nova_bench_$d/
  done; echo "$n captured"; done
