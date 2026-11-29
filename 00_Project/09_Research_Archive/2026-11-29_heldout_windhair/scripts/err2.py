import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
B=Path(sys.argv[1]); n=int(sys.argv[2]); out=sys.argv[3]; x0,y0,x1,y1=(int(v) for v in sys.argv[4].split(","))
L=lambda p: np.asarray(Image.open(p).convert("L")).astype(np.float32)/255
comp=np.asarray(Image.open(B/"frames"/f"frame_{n:04d}.png").convert("RGB"))
g=L(B/"keyer"/f"frame_{n:06d}.png"); v=L(B/"valid"/f"valid_{n:04d}.png")>0.5
tiles=[comp,np.repeat((g*255).astype(np.uint8)[...,None],3,2)]; labels=["composite","truth"]
for name in sys.argv[5:]:
    d=L(B/name/f"frame_{n:06d}.png"); e=np.zeros(g.shape+(3,),np.uint8); df=d-g
    e[...,0]=np.clip(df,0,1)*255; e[...,2]=np.clip(-df,0,1)*255; e[...,1]=(~v)*50
    tiles+= [np.repeat((d*255).astype(np.uint8)[...,None],3,2), e]; labels+=[name, name+" err (red high/blue low)"]
tiles=[Image.fromarray(t[y0:y1,x0:x1]) for t in tiles]; w,h=tiles[0].size; s=min(1,620/w)
tiles=[t.resize((int(w*s),int(h*s))) for t in tiles]; w,h=tiles[0].size
S=Image.new("RGB",(w*2,(h+18)*((len(tiles)+1)//2)),(20,20,20)); D=ImageDraw.Draw(S)
for i,(t,l) in enumerate(zip(tiles,labels)):
    x,y=(i%2)*w,(i//2)*(h+18); S.paste(t,(x,y+18)); D.text((x+4,y+3),l,fill=(255,255,0))
S.save(out,quality=88)
