import numpy as np, sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
bench, first, prefix = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d=Path.home()/"mnt/NOVA_Layer/06_Test/benchmarks"/bench; T=Path.home()/"mnt/juicefx/ComfyUI/temp"
out=d/"sam3_masks"; out.mkdir(exist_ok=True)
truth, masks = index(d/"keyer"), index(d/"masks")
ious, ious_m = [], []
off=int(sys.argv[4]) if len(sys.argv)>4 else 0; cnt=int(sys.argv[5]) if len(sys.argv)>5 else 10**6
files=sorted(T.glob(f"ComfyUI_temp_{prefix}_*.png"))[off:off+cnt]
for i,f in enumerate(files):
    n=first+i; p=np.asarray(Image.open(f).convert("L"))>=128
    Image.fromarray((p*255).astype(np.uint8)).save(out/f"frame_{n:06d}.png")
    g=load_alpha(truth[n])>0.5; m=load_alpha(masks[n])>0.5
    for ref,acc in ((g,ious),(m,ious_m)):
        r=ref.copy(); q=p.copy(); r[:45]=q[:45]=False; r[1030:]=q[1030:]=False
        acc.append((r&q).sum()/max(1,(r|q).sum()))
print(bench, len(files), "IoU vs keyer>0.5: mean %.4f min %.4f (frame %d) | vs masks: mean %.4f min %.4f" % (np.mean(ious[1:]), np.min(ious[1:]), first+1+int(np.argmin(ious[1:])), np.mean(ious_m[1:]), np.min(ious_m[1:])))
print(" per-frame:", " ".join(f"{v:.3f}" for v in ious))
