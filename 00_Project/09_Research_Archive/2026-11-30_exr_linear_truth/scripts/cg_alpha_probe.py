import OpenEXR,Imath,numpy as np,sys
for f in sys.argv[1:]:
    e=OpenEXR.InputFile(f);w=e.header()['dataWindow'];W,H=w.max.x-w.min.x+1,w.max.y-w.min.y+1
    a=np.frombuffer(e.channel('a',Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W)
    ys,xs=np.nonzero(a>0.01)
    soft=((a>0.02)&(a<0.98)).sum()
    print(f.split('/')[-1],W,H,'cover',(a>0.5).sum(),'soft',soft,'bbox',(xs.min(),ys.min(),xs.max(),ys.max()) if len(xs) else None)
