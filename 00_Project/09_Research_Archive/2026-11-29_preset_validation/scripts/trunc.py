import sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
B=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"
for n,a,b,mk,d in [("short_hair",100,121,"masks","preset_default"),("short_hair",101,121,"sam2_masks","default_from_sam2_masks"),("long_hair",180,203,"masks","preset_default"),("long_hair",181,203,"sam2_masks","default_from_sam2_masks"),
  ("kb_102_013_man",60,83,"masks","preset_default"),("kb_101_056_flyaway",20,43,"masks","preset_default"),("kb_102_008_messy",8,31,"masks","preset_default"),("kb_116_028_longback",10,33,"masks","preset_default"),("kb_102_014_green",10,33,"masks","preset_default")]:
    M=index(B/n/mk); A=index(B/n/d); vals=[]
    for k in range(a,b+1,3):
        m=(load_alpha(M[k])>0.5).astype(np.uint8); al=load_alpha(A[k])
        dist=cv2.distanceTransform(1-m,cv2.DIST_L2,5)
        ring=(dist>5)&(dist<=8); ring[:45]=False; ring[1030:]=False
        edge=(dist>0)&(dist<=1.5); edge[:45]=False; edge[1030:]=False
        vals.append(((al>0.15)&ring).sum()/max(1,edge.sum()))
    print(f"{n:22s}{mk:12s} truncation {np.mean(vals):.3f}")
