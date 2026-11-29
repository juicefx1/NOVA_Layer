import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
B=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"
def edges(x):
    rows=np.where(x.any(1))[0]; L=np.array([np.argmax(x[r]) for r in rows]); R=np.array([x.shape[1]-1-np.argmax(x[r][::-1]) for r in rows]); return rows,L,R
for n,a,b in [(f"mb_{s}_v{v}",f0,f0+11) for s,f0 in (("flyaway",20),("man",60)) for v in (0,8,24,48)]:
    T=index(B/n/"keyer"); A=index(B/n/(sys.argv[1] if len(sys.argv)>1 else "preset_default")); dl=[];dr=[]
    for k in range(a,b+1):
        t=load_alpha(T[k])>0.5; m=load_alpha(A[k])>0.5
        for x in (t,m): x[:300]=False; x[1030:]=False   # body rows (below the face), skip slate
        rt,Lt,Rt=edges(t); rm,Lm,Rm=edges(m); common=np.intersect1d(rt,rm)
        it=np.searchsorted(rt,common); im=np.searchsorted(rm,common)
        ok=(Lt[it]>2)&(Rt[it]<1917)
        dl.append(np.median((Lm[im]-Lt[it])[ok])); dr.append(np.median((Rt[it]-Rm[im])[ok]))
    print(f"{n:16s} model edge inside truth: trailing(left) {np.mean(dl):+.1f} px, leading(right) {np.mean(dr):+.1f} px")
