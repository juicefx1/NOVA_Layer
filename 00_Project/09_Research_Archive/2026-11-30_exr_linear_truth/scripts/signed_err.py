import cv2,numpy as np,sys,glob,os
B=os.path.expanduser('~/mnt/NOVA_Layer/06_Test/benchmarks/')
for b in sys.argv[1:]:
  for res in ('model_d8','model_f48'):
    s=[];soft=[]
    for f in sorted(glob.glob(B+b+'/'+res+'/*.png')):
      n=int(os.path.basename(f)[6:12]); g=cv2.imread(B+b+f'/keyer/frame_{n:06d}.png',0)/255.;d=cv2.imread(f,0)/255.
      v=cv2.imread(B+b+f'/valid/valid_{n:04d}.png',0)>0; m=(cv2.imread(B+b+f'/masks/mask_{n:04d}.png',0)>0).astype(np.uint8)
      k=np.ones((3,3),np.uint8); band=(cv2.dilate(m,k,iterations=24)>0)&~(cv2.erode(m,k,iterations=24)>0); band[:45]=0;band[1030:]=0; band&=v
      s.append((d-g)[band]); sg=band&(g>.05)&(g<.95); soft.append((d-g)[sg])
    s=np.concatenate(s);soft=np.concatenate(soft)
    print(f'{b:24s}{res:10s} signed {s.mean():+.4f}  on soft-truth px {soft.mean():+.4f}')
