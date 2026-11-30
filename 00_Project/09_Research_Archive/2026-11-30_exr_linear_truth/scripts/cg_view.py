import OpenEXR,Imath,numpy as np,sys,cv2
f,out,x0,y0,x1,y1=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:7])
e=OpenEXR.InputFile(f);w=e.header()['dataWindow'];W,H=w.max.x-w.min.x+1,w.max.y-w.min.y+1
g=lambda c:np.frombuffer(e.channel(c,Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W)
a=g('a');rgb=np.dstack([g('Ci.b'),g('Ci.g'),g('Ci.r')])
s=lambda x:np.clip(x,0,1)**(1/2.2)
top=(s(rgb)*255)[y0:y1,x0:x1];bot=np.dstack([a]*3)[y0:y1,x0:x1]*255
cv2.imwrite(out,np.vstack([top,bot]).astype(np.uint8))
