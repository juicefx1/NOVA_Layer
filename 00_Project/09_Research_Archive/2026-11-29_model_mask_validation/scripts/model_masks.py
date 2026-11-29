"""Tracker-like masks from a general segmentation model (BiRefNet general weights, ComfyUI):
seg > 0.5, keep components overlapping the benchmark subject (drops other people in the composite
background), fill holes (as SAM-style masks are), write masks_model/. Reports IoU vs truth > 0.5 and
how far the mask edge sits from the truth's (mean px, + = mask inside truth)."""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
B=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"; S=Path.home()/"mnt/juicefx/ComfyUI/temp/seg_out"
for spec in sys.argv[1:]:
    n,a=spec.split(":"); a=int(a); out=B/n/"masks_model"; out.mkdir(exist_ok=True)
    T=index(B/n/"keyer"); M=index(B/n/"masks"); ious=[]; offs=[]
    for k in range(a,a+12):
        seg=np.asarray(Image.open(S/f"{n}_{k:04d}.png")).astype(np.float32)/65535
        h,w=load_alpha(M[k]).shape
        if seg.shape!=(h,w): seg=cv2.resize(seg,(w,h),interpolation=cv2.INTER_LINEAR)
        ref=load_alpha(M[k])>0.5
        cnt,lab,st,_=cv2.connectedComponentsWithStats((seg>0.5).astype(np.uint8),connectivity=8)
        keep=np.isin(lab,[i for i in range(1,cnt) if (ref&(lab==i)).sum()>0.2*st[i,cv2.CC_STAT_AREA] or (ref&(lab==i)).sum()>5000])
        f=keep.astype(np.uint8).copy(); cv2.floodFill(f,np.zeros((h+2,w+2),np.uint8),(0,0),2); m=(f!=2)
        Image.fromarray((m*255).astype(np.uint8)).save(out/f"mask_{k:04d}.png")
        t=load_alpha(T[k])>0.5; r=t.copy(); q=m.copy(); r[:45]=q[:45]=False; r[1030:]=q[1030:]=False
        ious.append((r&q).sum()/max(1,(r|q).sum()))
        cs,_=cv2.findContours(r.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        per=sum(cv2.arcLength(c,True) for c in cs); offs.append((r.sum()-q.sum())/max(per,1))
    print(f"{n:22s} model-mask IoU vs truth {np.mean(ious):.3f} (min {np.min(ious):.3f}), mean edge offset {np.mean(offs):+.1f} px")
