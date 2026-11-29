"""Oracle masks with more hair coverage: original mask U (truth alpha > t), holes filled."""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
B=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"/sys.argv[1]; a,b=(int(v) for v in sys.argv[2].split("-")); t=float(sys.argv[3])
out=B/f"masks_t{int(t*100):02d}"; out.mkdir(exist_ok=True)
T=index(B/"keyer"); M=index(B/"masks"); grow=[]
for k in range(a,b+1):
    m=load_alpha(M[k])>0.5; g=load_alpha(T[k])>t
    cnt,lab,st,_=cv2.connectedComponentsWithStats(g.astype(np.uint8),connectivity=8)
    keep=np.isin(lab,[i for i in range(1,cnt) if (m&(lab==i)).any()])  # components touching subject
    u=(m|keep).astype(np.uint8)
    f=u.copy(); cv2.floodFill(f,np.zeros((u.shape[0]+2,u.shape[1]+2),np.uint8),(0,0),2); u=(f!=2)
    Image.fromarray((u*255).astype(np.uint8)).save(out/f"mask_{k:04d}.png"); grow.append(u.sum()/m.sum()-1)
print(B.name, out.name, "area +%.1f%%"%(100*np.mean(grow)))
