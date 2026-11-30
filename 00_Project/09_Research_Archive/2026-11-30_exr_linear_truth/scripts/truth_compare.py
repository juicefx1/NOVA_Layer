import cv2,numpy as np,sys,glob,os
a_dir,b_dir=sys.argv[1],sys.argv[2]
ra=[];rb=[];d=[]
for f in sorted(glob.glob(a_dir+'/keyer/*.png')):
    g=b_dir+'/keyer/'+os.path.basename(f)
    if not os.path.exists(g): continue
    n=os.path.basename(f)[6:12]; num=int(n)
    a=cv2.imread(f,0)/255.;b=cv2.imread(g,0)/255.
    v=cv2.imread(f'{a_dir}/valid/valid_{num:04d}.png',0)>0
    m=cv2.imread(f'{a_dir}/masks/mask_{num:04d}.png',0)>0
    k=np.ones((3,3),np.uint8)
    band=(cv2.dilate(m.astype(np.uint8),k,iterations=24)>0)&~(cv2.erode(m.astype(np.uint8),k,iterations=24)>0)
    band[:45]=0;band[1030:]=0
    sel=v&band&(((a>.05)&(a<.95))|((b>.05)&(b<.95)))
    ra.append(a[sel]);rb.append(b[sel]);d.append(np.abs(a-b)[v&band])
ra=np.concatenate(ra);rb=np.concatenate(rb);d=np.concatenate(d)
print(f'soft px {len(ra)}  mean alpha A {ra.mean():.3f}  B {rb.mean():.3f}  band |A-B| {d.mean():.4f}')
