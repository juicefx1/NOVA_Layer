import OpenEXR,Imath,numpy as np,cv2,os
B=os.path.expanduser('~/mnt/NOVA_Layer/06_Test/benchmarks/kb_107_012_field'); P=os.path.expanduser('~/mnt/Matte_data/LIE_107_012_0030/comp/precomp/src/alpha/alpha_v001/alpha_v001.%04d.exr')
def prod(f):
    e=OpenEXR.InputFile(P%f);w=e.header()['dataWindow'];W,H=w.max.x-w.min.x+1,w.max.y-w.min.y+1
    a=np.zeros((1080,1920),np.float32);a[w.min.y:w.max.y+1,w.min.x:w.max.x+1]=np.frombuffer(e.channel('A',Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W);return a
for n in (14,20,30):
    k=cv2.imread(f'{B}/keyer/frame_{n:06d}.png',0)/255.; v=cv2.imread(f'{B}/valid/valid_{n:04d}.png',0)>0
    sel=v.copy(); sel[:300]=0; sel[560:]=0  # screen-backed upper bodies
    for off in (1000,1001,1002):
        p=prod(n+off); best=min(((np.abs(np.roll(np.roll(p,dy,0),dx,1)-k)[sel]).mean(),dx,dy) for dx in range(-12,13,2) for dy in range(-6,7,2))
        print(n,off,'no-shift',round(float(np.abs(p-k)[sel].mean()),4),'best',round(float(best[0]),4),'dx,dy',best[1:])
