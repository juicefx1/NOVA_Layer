"""Per-pixel selection between the 8 px and 48 px passes by the compositing equation
I = a F + (1 - a) B, with F and B estimated locally from the image itself (never the true background):
F = Gaussian-weighted mean of pixels where both passes are opaque (> 0.95), B = where both are clear (< 0.05).
  select : per pixel the pass with the smaller residual |I - (aF + (1-a)B)|
  colour : closed-form colour alpha ((I-B).(F-B))/|F-B|^2 where contrast |F-B| > 0.2, else the selected pass
  sel_smooth: residual-based weight (softmax over residuals, 3 px blurred) instead of a hard pick
Scored like split_fuse.py."""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
B=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"
def wmean(img,w,s):
    ww=cv2.GaussianBlur(w,(0,0),s)
    return np.stack([cv2.GaussianBlur(img[...,c]*w,(0,0),s) for c in range(3)],-1)/np.maximum(ww,1e-4)[...,None], ww
def run(n,a,b,maskdir,d8,d48):
    T=index(B/n/"keyer"); M=index(B/n/"masks"); F=index(B/n/"frames"); V=index(B/n/"valid") if (B/n/"valid").exists() else None
    A8=index(B/n/d8); A48=index(B/n/d48); acc={k:[0.0,0] for k in ("8px","48px","select","sel_smooth","colour")}
    for k in range(a,b+1):
        t=load_alpha(T[k]); a8=load_alpha(A8[k]); a48=load_alpha(A48[k]); bm=load_alpha(M[k])>0.5
        I=np.asarray(Image.open(F[k]).convert("RGB"),np.float32)/255
        er=cv2.erode(bm.astype(np.uint8),np.ones((3,3),np.uint8),iterations=24)>0; di=cv2.dilate(bm.astype(np.uint8),np.ones((3,3),np.uint8),iterations=24)>0
        sc=di&~er; sc[:45]=False; sc[1030:]=False
        if V: sc&=load_alpha(V[k])>0.5
        fg=((a8>0.95)&(a48>0.95)).astype(np.float32); bg=((a8<0.05)&(a48<0.05)).astype(np.float32)
        Fc,wf=wmean(I,fg,12); Bc,wb=wmean(I,bg,12)
        r8=np.linalg.norm(I-(a8[...,None]*Fc+(1-a8[...,None])*Bc),axis=-1); r48=np.linalg.norm(I-(a48[...,None]*Fc+(1-a48[...,None])*Bc),axis=-1)
        sel=np.where(r8<=r48,a8,a48)
        w=1/(1+np.exp(-(cv2.GaussianBlur(r8-r48,(0,0),3))/0.01)); sm=(1-w)*a8+w*a48
        d=Fc-Bc; con=np.linalg.norm(d,axis=-1); ac=np.clip(((I-Bc)*d).sum(-1)/np.maximum(con**2,1e-4),0,1)
        col=np.where(con>0.2,ac,sel)
        for key,v in {"8px":a8,"48px":a48,"select":sel,"sel_smooth":sm,"colour":col}.items(): acc[key][0]+=np.abs(v-t)[sc].sum(); acc[key][1]+=sc.sum()
    return {k:v[0]/max(v[1],1) for k,v in acc.items()}
runs=[("long_hair",181,192,"masks_model","model_d8","model_f48"),("kb_101_012_windhair",120,131,"masks_model","model_d8","model_f48"),
 ("short_hair",101,112,"masks_model","model_d8","model_f48"),("kb_102_013_man",60,71,"masks_model","model_d8","model_f48"),
 ("kb_101_056_flyaway",20,31,"masks_model","model_d8","model_f48"),
 ("kb_101_012_windhair",121,143,"sam2t_masks","s2t_d8","s2t_f48"),("kb_101_012_windhair",121,143,"sam2s_masks","s2s_d8","s2s_f48")]
keys=("8px","48px","select","sel_smooth","colour"); print(f"{'clip / masks':36s}"+"".join(f"{k:>11s}" for k in keys)); tot={k:0 for k in keys}
for r in runs:
    s=run(*r); print(f"{r[0]+' / '+r[3]:36s}"+"".join(f"{s[k]:11.4f}" for k in keys),flush=True)
    for k in keys: tot[k]+=s[k]/len(runs)
print(f"{'mean':36s}"+"".join(f"{tot[k]:11.4f}" for k in keys))
