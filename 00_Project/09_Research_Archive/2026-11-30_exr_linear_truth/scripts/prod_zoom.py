import OpenEXR,Imath,numpy as np,cv2,os,sys
n=int(sys.argv[1]); x0,y0,x1,y1=map(int,sys.argv[2:6]); B=os.path.expanduser('~/mnt/NOVA_Layer/06_Test/benchmarks/kb_107_012_field'); P=os.path.expanduser('~/mnt/Matte_data/LIE_107_012_0030/comp/precomp/src/alpha/alpha_v001/alpha_v001.%04d.exr')
e=OpenEXR.InputFile(P%(n+1001));w=e.header()['dataWindow'];W,H=w.max.x-w.min.x+1,w.max.y-w.min.y+1
p=np.zeros((1080,1920),np.float32);p[w.min.y:w.max.y+1,w.min.x:w.max.x+1]=np.frombuffer(e.channel('A',Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W)
g=lambda a:cv2.cvtColor((np.clip(a,0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
r=lambda p_:cv2.imread(p_,0)/255.
pl=cv2.imread(f'{B}/plate/frame_{n:04d}.png'); fr=cv2.imread(f'{B}/frames/frame_{n:04d}.png')
tiles=[pl,fr,g(p),g(r(f'{B}/keyer/frame_{n:06d}.png')),g(r(f'{B}/model_s8/frame_{n:06d}.png')),g(r(f'{B}/model_s48/frame_{n:06d}.png'))]
tiles=[t[y0:y1,x0:x1] for t in tiles]; s=3 if (x1-x0)<200 else 2
im=np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])])
cv2.imwrite(os.path.expanduser(f'~/mnt/NOVA_Layer/06_Test/reports/prod_zoom_{n}.png'),cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST))
