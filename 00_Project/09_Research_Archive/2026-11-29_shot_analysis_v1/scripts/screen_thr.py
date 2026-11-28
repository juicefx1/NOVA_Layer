import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
from nova_layer.app.shot_analysis import _ring
R=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"
for n,fr,k in [("kb_102_013_man","frames",70),("kb_102_014_green","frames",20),("kb_102_008_messy","frames",20),("kb_102_008_messy","plate",20),("kb_116_028_longback","plate",20),("kb_101_056_flyaway","plate",30),("kb_102_014_green","plate",20)]:
    D=R/n; rgb=np.asarray(Image.open(index(D/fr)[k]).convert("RGB")).astype(np.float32)/255; m=load_alpha(index(D/"masks")[k])>0.5
    ring=_ring(m,15,80); px=rgb[ring]; r,g,b=px[:,0],px[:,1],px[:,2]
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)[ring]; sat=hsv[:,1]
    out=[]
    for t in (0.08,0.10,0.12):
        out.append(f"b-r>{t}:{((b-r>t)&(b>=g*0.95)).mean():.2f}")
    out.append(f"g:{((g-np.maximum(r,b))>0.05).mean():.2f}")
    out.append(f"sat med {np.median(sat):.2f}")
    print(f"{n:22s}{fr:7s}", " ".join(out))
