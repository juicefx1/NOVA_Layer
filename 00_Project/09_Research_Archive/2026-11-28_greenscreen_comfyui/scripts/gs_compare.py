"""Green-screen: ComfyUI vs ONNX agreement in the edge band (no ground truth)."""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
G = Path.home()/"mnt/NOVA_Layer/06_Test/reports/greenscreen"
name, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
diff, gross, interior_gap, outside_leak = [], [], [], []
for n in range(first, last+1):
    a = np.asarray(Image.open(G/name/"onnx_hr2k"/f"frame_{n:06d}.png").convert("L"))/255
    b = np.asarray(Image.open(G/name/(sys.argv[4] if len(sys.argv)>4 else "comfy_hr2k_1280")/f"frame_{n:06d}.png").convert("L"))/255
    m = np.asarray(Image.open(G/name/"masks"/f"mask_{n:04d}.png").convert("L")) > 127
    k = np.ones((3,3), np.uint8)
    band = cv2.dilate(m.astype(np.uint8), k, iterations=24).astype(bool) & ~cv2.erode(m.astype(np.uint8), k, iterations=24).astype(bool)
    d = np.abs(a-b)[band]
    diff.append(d.mean()); gross.append((d > 0.3).mean())
print(f"{name}: edge-band |ComfyUI-ONNX| mean {np.mean(diff):.4f}, >0.3 {100*np.mean(gross):.2f}%, worst frame {max(diff):.4f}")
