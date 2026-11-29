import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw
B=Path(sys.argv[1]); n=int(sys.argv[2]); out=Path(sys.argv[3])
plate=np.asarray(Image.open(B/"plate"/f"frame_{n:04d}.png").convert("RGB"))
comp=np.asarray(Image.open(B/"frames"/f"frame_{n:04d}.png").convert("RGB"))
a=np.asarray(Image.open(B/"keyer"/f"frame_{n:06d}.png").convert("L"))
m=np.asarray(Image.open(B/"masks"/f"mask_{n:04d}.png").convert("L"))>127
v=np.asarray(Image.open(B/"valid"/f"valid_{n:04d}.png").convert("L"))>127
ov=comp.copy()
cnt,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
inv=~v; ov[inv]=(ov[inv]*0.5+np.array([255,0,0])*0.5).astype(np.uint8)
cv2.drawContours(ov,cnt,-1,(255,255,0),3)
tiles=[plate,comp,np.repeat(a[...,None],3,2),ov]
if len(sys.argv)>4:
    x0,y0,x1,y1=(int(v) for v in sys.argv[4].split(","))
    tiles=[t[y0:y1,x0:x1] for t in tiles]
labels=["plate","composite (input)","ground truth alpha","mask (yellow) / invalid (red)"]
tiles=[Image.fromarray(t).resize((640,360)) for t in tiles]
s=Image.new("RGB",(1280,760),(20,20,20)); d=ImageDraw.Draw(s)
for i,(t,l) in enumerate(zip(tiles,labels)):
    x,y=(i%2)*640,(i//2)*380; s.paste(t,(x,y+20)); d.text((x+6,y+4),l,fill=(255,255,0))
s.save(out,quality=88)
