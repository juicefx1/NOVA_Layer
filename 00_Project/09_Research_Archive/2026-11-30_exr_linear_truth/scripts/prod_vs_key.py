"""Compare keyed truths (movie key kb_107_012_field) with the production artist alpha (precomp, EXR n+1001)."""
import OpenEXR,Imath,numpy as np,cv2,os,sys
B=os.path.expanduser('~/mnt/NOVA_Layer/06_Test/benchmarks/kb_107_012_field'); P=os.path.expanduser('~/mnt/Matte_data/LIE_107_012_0030/comp/precomp/src/alpha/alpha_v001/alpha_v001.%04d.exr')
def prod(n):
    e=OpenEXR.InputFile(P%(n+1001));w=e.header()['dataWindow'];W,H=w.max.x-w.min.x+1,w.max.y-w.min.y+1
    a=np.zeros((1080,1920),np.float32);a[w.min.y:w.max.y+1,w.min.x:w.max.x+1]=np.frombuffer(e.channel('A',Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W);return a
res=[]
for n in range(12,36):
    k=cv2.imread(f'{B}/keyer/frame_{n:06d}.png',0)/255.; v=cv2.imread(f'{B}/valid/valid_{n:04d}.png',0)>0; m=(cv2.imread(f'{B}/masks/mask_{n:04d}.png',0)>0).astype(np.uint8)
    p=prod(n); kk=np.ones((3,3),np.uint8); band=(cv2.dilate(m,kk,iterations=24)>0)&~(cv2.erode(m,kk,iterations=24)>0); band[:45]=0; band[1030:]=0; band&=v
    soft=band&(((p>.02)&(p<.98))|((k>.02)&(k<.98)))
    res.append([np.abs(k-p)[band].mean(), (k-p)[band].mean(), (np.abs(k-p)[band]>0.3).mean(), k[soft].mean(), p[soft].mean()])
r=np.mean(res,0); print(f'key vs production alpha (field 12-35): band MAE {r[0]:.4f} signed {r[1]:+.4f} gross {100*r[2]:.1f}%  soft mean key {r[3]:.3f} prod {r[4]:.3f}')
for d in ['model_d8','model_f48','model_s8','model_s48']:
    if not os.path.isdir(f'{B}/{d}'): continue
    out=[]
    for f in sorted(os.listdir(f'{B}/{d}')):
        n=int(f[6:12]); a=cv2.imread(f'{B}/{d}/{f}',0)/255.; k=cv2.imread(f'{B}/keyer/frame_{n:06d}.png',0)/255.
        v=cv2.imread(f'{B}/valid/valid_{n:04d}.png',0)>0; m=(cv2.imread(f'{B}/masks/mask_{n:04d}.png',0)>0).astype(np.uint8); kk=np.ones((3,3),np.uint8)
        band=(cv2.dilate(m,kk,iterations=24)>0)&~(cv2.erode(m,kk,iterations=24)>0); band[:45]=0; band[1030:]=0; band&=v; p=prod(n)
        out.append([np.abs(a-k)[band].mean(), np.abs(a-p)[band].mean()])
    o=np.mean(out,0); print(f'{d:10s} n={len(out):2d}  MAE vs key {o[0]:.4f}  vs production {o[1]:.4f}')
