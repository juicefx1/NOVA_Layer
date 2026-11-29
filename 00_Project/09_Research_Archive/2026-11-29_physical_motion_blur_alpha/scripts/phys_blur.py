"""Physical motion-blur alpha: sharp silhouette from the model's matte, averaged along the
subject's motion over the shutter, used on moving edges.

mode silhouette: S = (A > 0.5); mode matte: S = A (model alpha, may already hold some blur).
Motion: subject translation per frame = median DIS flow inside the eroded matte, averaged over
(k-1 -> k) and (k -> k+1). Blur: mean of S shifted by s*v*(t - 0.5), t in 16 samples.
Fusion: on pixels within reach of the blur (|shift| band around the edge) use the physical
alpha, elsewhere keep the model's.
"""
import argparse, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
DIS=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def g8(p): return cv2.cvtColor(np.asarray(Image.open(p).convert("RGB")),cv2.COLOR_RGB2GRAY)
def motion(F,A,k):
    vs=[]
    core=cv2.erode((A>0.9).astype(np.uint8),np.ones((15,15),np.uint8))>0
    for a,b in ((k-1,k),(k,k+1)):
        if a in F and b in F:
            fl=DIS.calc(g8(F[a]),g8(F[b]),None)
            if core.sum()>100: vs.append(np.median(fl[core],0))
    return np.mean(vs,0) if vs else np.zeros(2,np.float32)
def motion_field(F,A,k):
    """Per-pixel subject motion: DIS flow averaged over both neighbours, taken from the
    subject's core and spread outward (normalised Gaussian) so edge pixels get their
    subject's motion, not the background's."""
    core=(cv2.erode((A>0.9).astype(np.uint8),np.ones((9,9),np.uint8))>0).astype(np.float32)
    fls=[DIS.calc(g8(F[a]),g8(F[b]),None) for a,b in ((k-1,k),(k,k+1)) if a in F and b in F]
    if not fls or core.sum()<100: return None
    fl=np.mean(fls,0); w=cv2.GaussianBlur(core,(0,0),15)+1e-6
    return np.stack([cv2.GaussianBlur(fl[...,c]*core,(0,0),15)/w for c in range(2)],-1)
def blur_field(S,V,s,n=16):
    h,w=S.shape; yy,xx=np.mgrid[0:h,0:w].astype(np.float32); out=np.zeros_like(S)
    for i in range(n):
        t=(i+0.5)/n-0.5
        out+=cv2.remap(S,xx-V[...,0]*s*t,yy-V[...,1]*s*t,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return out/n
def blur(S,v,s,n=16):
    out=np.zeros_like(S); h,w=S.shape
    for i in range(n):
        t=(i+0.5)/n-0.5; d=v*s*t
        out+=cv2.warpAffine(S,np.float32([[1,0,d[0]],[0,1,d[1]]]),(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return out/n
ap=argparse.ArgumentParser(); ap.add_argument("--bench",type=Path); ap.add_argument("--alpha"); ap.add_argument("--out"); ap.add_argument("--range")
ap.add_argument("--shutter",type=float,default=0.5); ap.add_argument("--mode",default="silhouette"); ap.add_argument("--min-speed",type=float,default=2.0); ap.add_argument("--field",action="store_true")
a=ap.parse_args(); f0,f1=(int(x) for x in a.range.split("-"))
F=index(a.bench/"frames"); AL=index(a.bench/a.alpha); out=a.bench/a.out; out.mkdir(exist_ok=True); speeds=[]
for k in range(f0,f1+1):
    A=load_alpha(AL[k]).astype(np.float32); v=motion(F,A,k); sp=float(np.hypot(*v)); speeds.append(sp)
    R=A
    V=motion_field(F,A,k) if a.field else None
    if a.field and V is not None:
        sp=float(np.percentile(np.hypot(V[...,0],V[...,1])[A>0.5],90)); speeds[-1]=sp
    if sp>=a.min_speed:
        S=(A>0.5).astype(np.float32) if a.mode=="silhouette" else A
        P=blur_field(S,V,a.shutter) if V is not None else blur(S,v,a.shutter)
        reach=int(np.ceil(sp*a.shutter/2))+2
        edge=cv2.dilate((A>0.5).astype(np.uint8),np.ones((3,3),np.uint8),iterations=reach)>0
        edge&=~(cv2.erode((A>0.5).astype(np.uint8),np.ones((3,3),np.uint8),iterations=reach)>0)
        R=np.where(edge,P,A)
    Image.fromarray(np.round(np.clip(R,0,1)*65535).astype(np.uint16)).save(out/f"frame_{k:06d}.png")
print(a.bench.name,a.out,"speed median %.1f px/f"%np.median(speeds))
