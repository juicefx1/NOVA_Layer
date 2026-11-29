#!/bin/bash
# cap_model.sh name:first ...  -> crops for default (8 px) and flying_hair (48 px) with masks_model
source $HOME/venv/bin/activate; export PYTHONPATH=$HOME/mnt/NOVA_Layer/02_Source/src NOVA_BENCH_MASKS=masks_model
C=$HOME/mnt/juicefx/ComfyUI/temp; mkdir -p $C/nova_bench_md $C/nova_bench_mf
cd $HOME/bench
for s in "$@"; do IFS=: read n a <<< "$s"; r=$a-$((a+11))
  for p in default:md flying_hair:mf; do IFS=: read pr d <<< "$p"
    rm -f $C/nova_bench/${n}_*; NOVA_BENCH_PRESET=$pr python comfy_bridge.py capture $n $r >/dev/null 2>&1 || echo "FAIL $n $pr"
    mv $C/nova_bench/${n}_* $C/nova_bench_$d/
  done; echo "$n captured"
done
