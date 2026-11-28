import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw
G = Path.home()/"mnt/NOVA_Layer/06_Test/reports/greenscreen"
OUT = Path.home()/"mnt/NOVA_Layer/Claude outputs"
name, n = sys.argv[1], int(sys.argv[2])
src = np.asarray(Image.open(sorted((G/name/"frames").glob(f"*{n:04d}*"))[0]).convert("RGB")).astype(np.float32)/255
a = np.asarray(Image.open(G/name/"onnx_hr2k"/f"frame_{n:06d}.png").convert("L")).astype(np.float32)/255
b = np.asarray(Image.open(G/name/"comfy_hr2k_1280"/f"frame_{n:06d}.png").convert("L")).astype(np.float32)/255
ys, xs = np.nonzero(a > 0.05); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
pad = 20; y0, x0 = max(0, y0-pad), max(0, x0-pad); y1, x1 = min(a.shape[0], y1+pad), min(a.shape[1], x1+pad)
grey = np.full_like(src, 0.45)
def comp(al): return (src*al[...,None] + grey*(1-al[...,None]))
diff = np.clip(np.abs(a-b)*10, 0, 1)
tiles = [src, comp(a), comp(b), np.repeat(diff[...,None], 3, 2)]
labels = ["source", "ONNX HR-2K 1280 (default) over grey", "ComfyUI HR-2K 1280 over grey", "|difference| x10"]
tiles = [Image.fromarray((t[y0:y1, x0:x1]*255).astype(np.uint8)) for t in tiles]
s = min(1.0, 640/tiles[0].width); tiles = [t.resize((int(t.width*s), int(t.height*s))) for t in tiles]
w, h = tiles[0].size
sheet = Image.new("RGB", (w*4, h+26), (30,30,30)); d = ImageDraw.Draw(sheet)
for i, (t, l) in enumerate(zip(tiles, labels)):
    sheet.paste(t, (i*w, 26)); d.text((i*w+6, 7), l, fill=(255,255,255))
p = OUT/f"greenscreen_{name}_{n}.jpg"; sheet.save(p, quality=88); print(p, sheet.size)
