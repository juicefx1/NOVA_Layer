"""Core + fringe fusion of two NOVA passes: the narrow 8 px pass (trusts the mask edge) and the wide
48 px pass (reaches hair outside the mask). Variants:
  band    : a8 within 8 px of the mask (inside + edge band), a48 beyond it
  band_tex: like band, but beyond the 8 px band keep a48 only where the plate has strand-like texture
            (local gradient energy above the frame's median), else a8 (= 0 there) -> no haze on flat areas
  max     : max(a8, a48)
  oracle  : per pixel the one closer to truth (upper bound, needs truth)
Scored with the same edge MAE as the benchmark tool (band ±24 px around the benchmark mask, valid, rows)."""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
B=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"
def run(n,a,b,maskdir,d8,d48):
    T=index(B/n/"keyer"); M=index(B/n/"masks"); MM=index(B/n/maskdir); F=index(B/n/"frames")
    V=index(B/n/"valid") if (B/n/"valid").exists() else None
    A8=index(B/n/d8); A48=index(B/n/d48); acc={k:[0.0,0] for k in ("8px","48px","band","band_tex","max","oracle")}
    for k in range(a,b+1):
        t=load_alpha(T[k]); a8=load_alpha(A8[k]); a48=load_alpha(A48[k]); mm=load_alpha(MM[k])>0.5
        bm=load_alpha(M[k])>0.5
        er=cv2.erode(bm.astype(np.uint8),np.ones((3,3),np.uint8),iterations=24)>0
        di=cv2.dilate(bm.astype(np.uint8),np.ones((3,3),np.uint8),iterations=24)>0
        sc=di&~er; sc[:45]=False; sc[1030:]=False
        if V: sc&=load_alpha(V[k])>0.5
        dist=cv2.distanceTransform((~mm).astype(np.uint8),cv2.DIST_L2,5)
        near=dist<=8
        g=cv2.cvtColor(np.asarray(Image.open(F[k]).convert("RGB")),cv2.COLOR_RGB2GRAY).astype(np.float32)/255
        gx=cv2.Sobel(g,cv2.CV_32F,1,0); gy=cv2.Sobel(g,cv2.CV_32F,0,1); en=cv2.GaussianBlur(gx*gx+gy*gy,(0,0),3)
        tex=en>np.median(en[sc]) if sc.any() else np.zeros_like(near)
        out={"8px":a8,"48px":a48,"band":np.where(near,a8,a48),"band_tex":np.where(near,a8,np.where(tex,a48,a8)),
             "max":np.maximum(a8,a48),"oracle":np.where(np.abs(a8-t)<np.abs(a48-t),a8,a48)}
        for key,v in out.items(): acc[key][0]+=np.abs(v-t)[sc].sum(); acc[key][1]+=sc.sum()
    return {k:v[0]/max(v[1],1) for k,v in acc.items()}
runs=[("long_hair",181,192,"masks_model","model_d8","model_f48"),("kb_101_012_windhair",120,131,"masks_model","model_d8","model_f48"),
 ("short_hair",101,112,"masks_model","model_d8","model_f48"),("kb_102_013_man",60,71,"masks_model","model_d8","model_f48"),
 ("kb_101_056_flyaway",20,31,"masks_model","model_d8","model_f48"),
 ("kb_101_012_windhair",121,143,"sam2t_masks","s2t_d8","s2t_f48"),("kb_101_012_windhair",121,143,"sam2s_masks","s2s_d8","s2s_f48")]
keys=("8px","48px","band","band_tex","max","oracle"); print(f"{'clip / masks':36s}"+"".join(f"{k:>9s}" for k in keys)); tot={k:0 for k in keys}
for r in runs:
    s=run(*r); print(f"{r[0]+' / '+r[3]:36s}"+"".join(f"{s[k]:9.4f}" for k in keys))
    for k in keys: tot[k]+=s[k]/len(runs)
print(f"{'mean':36s}"+"".join(f"{tot[k]:9.4f}" for k in keys))
