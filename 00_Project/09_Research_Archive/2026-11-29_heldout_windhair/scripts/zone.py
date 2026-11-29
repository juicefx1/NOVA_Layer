"""Where does the wide (48 px) region add alpha, and is it real? Zone = outside the subject
mask, between 8 and 48 px from it (only the wide region can put alpha there)."""
import sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
B=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"
clips=[("short_hair",101,121,"preset_default","comfy_hr2k_1280_16rs"),("long_hair",181,203,"preset_default","comfy_hr2k_1280_16rs"),
 ("kb_102_013_man",60,83,"preset_default","in_rs"),("kb_101_056_flyaway",20,43,"preset_default","in_rs"),("kb_102_008_messy",8,31,"preset_default","in_rs"),
 ("kb_116_028_longback",10,33,"preset_default","in_rs"),("kb_102_014_green",10,33,"preset_default","in_rs"),("kb_101_012_windhair",120,143,"default_raw","flying_raw")]
print(f"{'clip':22s} truthZ  wideZ  wideErrZ  hazeZ  strandZ | MAE8 MAE48 (zone-only err 8 / 48)")
for n,a,b,n8,n48 in clips:
    T=index(B/n/"keyer"); M=index(B/n/"masks"); A8=index(B/n/n8); A48=index(B/n/n48)
    V=index(B/n/"valid") if (B/n/"valid").exists() else None
    tz=wz=ez=e8=e48=hz=sz=cnt=0
    for k in range(a,b+1):
        t=load_alpha(T[k]); m=load_alpha(M[k])>0.5; w=load_alpha(A48[k]); d=load_alpha(A8[k])
        out=~m; dist=cv2.distanceTransform(out.astype(np.uint8),cv2.DIST_L2,5)
        z=(dist>8)&(dist<=48); z[:45]=False; z[1030:]=False
        if V: z&=load_alpha(V[k])>0.5
        if z.sum()==0: continue
        cnt+=z.sum(); tz+=t[z].sum(); wz+=w[z].sum(); ez+=np.abs(w-t)[z].sum(); e8+=np.abs(d-t)[z].sum()
        # haze vs strand: local std of wide alpha in the zone
        mu=cv2.blur(w,(9,9)); sd=np.sqrt(np.maximum(cv2.blur(w*w,(9,9))-mu*mu,0))
        soft=z&(w>0.05)
        hz+=(soft&(sd<0.05)).sum(); sz+=(soft&(sd>=0.05)).sum()
    print(f"{n:22s} {tz/cnt:.4f} {wz/cnt:.4f} {ez/cnt:.4f}  {hz/max(1,hz+sz):.2f}  {sz/max(1,hz+sz):.2f} | zone err 8px {e8/cnt:.4f} 48px {ez/cnt:.4f}")
