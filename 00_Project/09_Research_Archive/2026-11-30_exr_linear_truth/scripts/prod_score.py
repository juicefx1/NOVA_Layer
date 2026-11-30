"""Score 8 px / 48 px renders of kb_107_012_field against the production artist alpha and the key,
in a band around the PRODUCTION silhouette (people only; the concrete wall top that the key's subject
mask merged in is excluded), screen-backed (valid), rows 45:1030."""
import OpenEXR,Imath,numpy as np,cv2,os
B=os.path.expanduser('~/mnt/NOVA_Layer/06_Test/benchmarks/kb_107_012_field'); P=os.path.expanduser('~/mnt/Matte_data/LIE_107_012_0030/comp/precomp/src/alpha/alpha_v001/alpha_v001.%04d.exr')
def prod(n):
    e=OpenEXR.InputFile(P%(n+1001));w=e.header()['dataWindow'];W,H=w.max.x-w.min.x+1,w.max.y-w.min.y+1
    a=np.zeros((1080,1920),np.float32);a[w.min.y:w.max.y+1,w.min.x:w.max.x+1]=np.frombuffer(e.channel('A',Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W);return a
kk=np.ones((3,3),np.uint8)
def band_of(n,p):
    m=(p>0.5).astype(np.uint8); b=(cv2.dilate(m,kk,iterations=24)>0)&~(cv2.erode(m,kk,iterations=24)>0)
    b[:45]=0;b[1030:]=0; b&=cv2.imread(f'{B}/valid/valid_{n:04d}.png',0)>0; return b
acc=[]
for n in range(12,36):
    p=prod(n);k=cv2.imread(f'{B}/keyer/frame_{n:06d}.png',0)/255.;b=band_of(n,p)
    acc.append([np.abs(k-p)[b].mean(),(k-p)[b].mean(),(np.abs(k-p)[b]>0.3).mean()])
a=np.mean(acc,0);print(f'key vs production, people band: MAE {a[0]:.4f} signed {a[1]:+.4f} gross {100*a[2]:.1f}%')
print(f"{'render':10s}{'n':>3s}  {'vs prod MAE/gross':>18s}  {'vs key MAE/gross':>17s}")
for d in ['model_d8','model_f48','model_s8','model_s48']:
    out=[]
    for f in sorted(os.listdir(f'{B}/{d}')):
        n=int(f[6:12]);x=cv2.imread(f'{B}/{d}/{f}',0)/255.;p=prod(n);k=cv2.imread(f'{B}/keyer/frame_{n:06d}.png',0)/255.;b=band_of(n,p)
        out.append([np.abs(x-p)[b].mean(),(np.abs(x-p)[b]>0.3).mean(),np.abs(x-k)[b].mean(),(np.abs(x-k)[b]>0.3).mean()])
    o=np.mean(out,0);print(f'{d:10s}{len(out):3d}  {o[0]:.4f} / {100*o[1]:4.1f}%    {o[2]:.4f} / {100*o[3]:4.1f}%')
