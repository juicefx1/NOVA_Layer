import OpenEXR,Imath,numpy as np,cv2,os,sys
n=int(sys.argv[1]); B=os.path.expanduser('~/mnt/NOVA_Layer/06_Test/benchmarks/kb_107_012_field'); P=os.path.expanduser('~/mnt/Matte_data/LIE_107_012_0030/comp/precomp/src/alpha/alpha_v001/alpha_v001.%04d.exr')
e=OpenEXR.InputFile(P%(n+1001));w=e.header()['dataWindow'];W,H=w.max.x-w.min.x+1,w.max.y-w.min.y+1
p=np.zeros((1080,1920),np.float32);p[w.min.y:w.max.y+1,w.min.x:w.max.x+1]=np.frombuffer(e.channel('A',Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W)
k=cv2.imread(f'{B}/keyer/frame_{n:06d}.png',0)/255.; v=cv2.imread(f'{B}/valid/valid_{n:04d}.png',0)>0; m=(cv2.imread(f'{B}/masks/mask_{n:04d}.png',0)>0).astype(np.uint8)
kk=np.ones((3,3),np.uint8); band=(cv2.dilate(m,kk,iterations=24)>0)&~(cv2.erode(m,kk,iterations=24)>0); band[:45]=0; band[1030:]=0; band&=v
d=(k-p)*band
ys,xs=np.nonzero(np.abs(d)>0.3); print('band px',band.sum(),'gross px',len(ys)); 
if len(ys): print('gross y range',np.percentile(ys,[5,50,95]),'x',np.percentile(xs,[5,50,95]))
vis=np.dstack([np.clip(-d,0,1)*255,band*60,np.clip(d,0,1)*255]).astype(np.uint8)
cv2.imwrite(os.path.expanduser('~/mnt/NOVA_Layer/06_Test/reports/prod_err_%d.jpg'%n),cv2.resize(vis[:,400:1700],None,fx=.5,fy=.5))
