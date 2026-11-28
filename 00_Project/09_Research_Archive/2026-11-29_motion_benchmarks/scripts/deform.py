import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
B=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"
def aligned_iou(a,b):
    ya,xa=np.nonzero(a); yb,xb=np.nonzero(b)
    dy=int(round(ya.mean()-yb.mean())); dx=int(round(xa.mean()-xb.mean()))
    b2=np.roll(np.roll(b,dy,0),dx,1)
    return (a&b2).sum()/max(1,(a|b2).sum())
clips=[("short_hair","masks",100,121),("short_hair","sam2_masks",101,121),("long_hair","masks",180,203),("long_hair","sam2_masks",181,203),
 ("kb_102_013_man","masks",60,83),("kb_101_056_flyaway","masks",20,43),("kb_102_008_messy","masks",8,31),("kb_116_028_longback","masks",10,33),("kb_102_014_green","masks",10,33)]
clips+=[(f"mb_{s}_v{v}","masks",f0,f0+11) for s,f0 in (("flyaway",20),("man",60)) for v in (0,8,24,48)]
for n,mk,a,b in clips:
    M=index(B/n/mk); vals=[]
    for k in range(a,b):
        m1=load_alpha(M[k])>0.5; m2=load_alpha(M[k+1])>0.5
        m1[:45]=m2[:45]=False; m1[1030:]=m2[1030:]=False
        vals.append(1-aligned_iou(m2,m1))
    print(f"{n:22s}{mk:11s} deformation {np.mean(vals):.4f}  max {np.max(vals):.4f}")
