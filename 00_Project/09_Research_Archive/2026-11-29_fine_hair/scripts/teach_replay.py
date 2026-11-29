"""Replay teacher masks (ComfyUI, key-frame crops) through NOVA's flying_hair (48 px) pipeline.
VAR: s1280 / s2048 (as inferred), s1280f / s2048f (flip-averaged with the un-mirrored mask of the
mirrored crop), or any folder under teach_out (e.g. tile_all, tile_band).
Writes <clip>/fh_teach_<VAR>_<run>/frame_<k>.png."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
T = Path.home()/'mnt/juicefx/ComfyUI/temp/teach_out'
RUNS = {"long": ("long_hair", "masks_model", [181, 186, 191]), "wind_m": ("kb_101_012_windhair", "masks_model", [120, 125, 130]),
        "short": ("short_hair", "masks_model", [101, 106, 111]), "man": ("kb_102_013_man", "masks_model", [60, 65, 70]),
        "flyaway": ("kb_101_056_flyaway", "masks_model", [20, 25, 30]),
        "wind_s2t": ("kb_101_012_windhair", "sam2t_masks", [121, 126, 131, 136, 141]),
        "wind_s2s": ("kb_101_012_windhair", "sam2s_masks", [121, 126, 131, 136, 141])}
var = sys.argv[1]
import re
flipavg = bool(re.fullmatch(r's\d{4}f', var))
folder = var[:5] if re.fullmatch(r's\d{4}f?', var) else var
for r, (bench, masks, ks) in RUNS.items():
    for k in ks:
        src = T/folder/r/f'k{k}.png'
        if not src.exists() or (flipavg and not (T/folder/r/f'k{k}_flip.png').exists()):
            continue
        use = src
        if flipavg:
            a = np.asarray(Image.open(src)).astype(np.float64)
            b = np.asarray(ImageOps.mirror(Image.open(T/folder/r/f'k{k}_flip.png'))).astype(np.float64)
            use = Path('/tmp')/f'favg_{folder}_{r}_{k}.png'
            Image.fromarray(np.round((a + b) / 2).astype(np.uint16)).save(use)
        json.dump({f'{bench}_{k:04d}': str(use)}, open('/tmp/teach_map.json', 'w'))
        env = dict(os.environ, NOVA_BENCH_MASKS=masks, NOVA_BENCH_PRESET=os.environ.get('TEACH_PRESET', 'flying_hair'))
        subprocess.run([sys.executable, 'comfy_bridge.py', 'replay', bench, f'{k}-{k}', '/tmp/teach_map.json', f'fh_teach_{var}_{r}'],
                       env=env, check=True, capture_output=True, cwd=Path.home()/'bench')
    print(var, r, 'done', flush=True)
