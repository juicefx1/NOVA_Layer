"""Estimate a shot's shutter fraction (blur length / motion per frame) from frames + subject masks.

For edge points on the subject outline: motion v from optical flow (k -> k+1), edge normal n,
motion across the edge m = |v . n|. The image profile across the edge is a step blurred by a
box of length L = shutter * m (plus the lens/defocus blur w0), so its 10-90% width is
w = 0.8 * L (+ w0). A robust line fit of w against m over many points gives slope 0.8*shutter.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
from PIL import Image

def gray(p): return cv2.cvtColor(np.asarray(Image.open(p).convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)/255

def profile_width(img, p, n, half):
    ts=np.arange(-half, half+1, 0.5, dtype=np.float32)
    xs=(p[0]+ts*n[0]).astype(np.float32); ys=(p[1]+ts*n[1]).astype(np.float32)
    v=cv2.remap(img, xs[None], ys[None], cv2.INTER_LINEAR)[0]
    v=cv2.GaussianBlur(v[None],(1,5),0)[0] if len(v)>5 else v
    k=max(3,len(v)//8); a,b=np.median(v[:k]),np.median(v[-k:])
    if abs(b-a)<0.08: return None  # low-contrast edge
    u=(v-a)/(b-a)
    if np.any(u[:k]>0.5) or np.any(u[-k:]<0.5): return None
    i10=np.argmax(u>0.1); i90=len(u)-np.argmax((u<0.9)[::-1])
    if i90<=i10: return None
    return (ts[min(i90,len(ts)-1)]-ts[i10])

DIS=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--bench",type=Path,required=True); ap.add_argument("--frames",default="frames")
    ap.add_argument("--masks",default="masks"); ap.add_argument("--range",required=True); ap.add_argument("--step",type=int,default=6)
    a=ap.parse_args(); f0,f1=(int(v) for v in a.range.split("-"))
    F=index(a.bench/a.frames); M=index(a.bench/a.masks); W=[];Mv=[];Sp=[]
    for k in range(f0,f1):
        g0,g1=gray(F[k]),gray(F[k+1])
        flow=DIS.calc((g0*255).astype(np.uint8),(g1*255).astype(np.uint8),None)
        m=(load_alpha(M[k])>0.5).astype(np.uint8)
        cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        if not cs: continue
        c=max(cs,key=len)[:,0,:].astype(np.float32)
        for i in range(0,len(c),a.step):
            p=c[i]; t=c[(i+5)%len(c)]-c[i-5]; nn=np.linalg.norm(t)
            if nn==0 or not(50<p[1]<1025): continue
            n=np.array([-t[1],t[0]])/nn
            # sample the subject's own motion inside the outline (edge flow mixes in background)
            q=p+20*n
            if not(0<=q[0]<m.shape[1] and 0<=q[1]<m.shape[0]) or not m[int(q[1]),int(q[0])]:
                q=p-20*n
            x,y=int(np.clip(q[0],0,m.shape[1]-1)),int(np.clip(q[1],0,m.shape[0]-1))
            if not m[y,x]: continue
            v=np.median(flow[max(0,y-4):y+5,max(0,x-4):x+5].reshape(-1,2),0)
            mv=abs(float(v@n)); half=int(12+0.8*mv)
            w=profile_width(g0,p,n,half)
            if w is not None: W.append(w); Mv.append(mv); Sp.append(float(np.linalg.norm(v)))
    W=np.array(W); Mv=np.array(Mv); Sp=np.array(Sp)
    if len(W)<30: print(json.dumps({"points":len(W),"error":"too few edge points"})); return
    # robust fit w = w0 + s*m (Theil-Sen on binned medians)
    bins=np.quantile(Mv,np.linspace(0,1,9)); xm=[];ym=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        sel=(Mv>=lo)&(Mv<=hi)
        if sel.sum()>=10: xm.append(np.median(Mv[sel])); ym.append(np.median(W[sel]))
    xm,ym=np.array(xm),np.array(ym)
    slopes=[(ym[j]-ym[i])/(xm[j]-xm[i]) for i in range(len(xm)) for j in range(i+1,len(xm)) if xm[j]-xm[i]>1]
    s=float(np.median(slopes)) if slopes else float("nan"); w0=float(np.median(ym-s*xm))
    # single-speed fallback: shutter from the moving points' excess width over static width unknown -> report ratio too
    moving=Mv>4
    ratio=float(np.median((W[moving])/(0.8*Mv[moving]))) if moving.sum()>20 else float("nan")
    # within-shot: edges across the motion (|cos| > 0.85) vs along it (|cos| < 0.3), same frames
    cosv=Mv/np.maximum(Sp,1e-6); across=(cosv>0.85)&(Sp>3); along=(cosv<0.3)&(Sp>3)
    paired=float("nan")
    if across.sum()>=20 and along.sum()>=20:
        paired=float((np.median(W[across])-np.median(W[along]))/(0.8*np.median(Mv[across])))
    print(json.dumps({"paired_shutter":round(paired,3),"n_across":int(across.sum()),"n_along":int(along.sum()),"points":int(len(W)),"motion_median":round(float(np.median(Mv)),2),"width_median":round(float(np.median(W)),2),
        "fit_shutter":round(s/0.8,3),"fit_w0":round(w0,2),"ratio_shutter_upper":round(ratio,3)}))
main()
