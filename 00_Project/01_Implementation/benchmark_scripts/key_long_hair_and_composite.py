"""Key the teal-background long-hair plate (LIE_101 f180-203) and composite it over
the LIE_103 crowd plate: comp = I + (1-a)(new_bg - clean_plate). The key alpha is the
reference for the composite."""
import cv2, numpy as np
from PIL import Image
from pathlib import Path
src=Path("/home/claude/gs/hair"); out=Path("/home/claude/gs/hcomp"); ma=Path("/home/claude/ma2/hair_ma2")
for i,n in enumerate(range(180,204)):
    I=np.asarray(Image.open(src/"frames"/f"frame_{n:04d}.png").convert("RGB")).astype(np.float32)/255
    m=np.asarray(Image.open(ma/f"alpha_{n:04d}.png").convert("L")).astype(np.float32)/255
    garbage=cv2.dilate((m>0.05).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(121,121))).astype(bool)
    garbage[:40]=False; garbage[1035:]=False  # burned-in slate text
    diff=I[...,2]-I[...,0]
    bgmask=~cv2.dilate((m>0.05).astype(np.uint8), np.ones((41,41),np.uint8)).astype(bool)
    bgmask[:40]=False; bgmask[1035:]=False
    w=cv2.GaussianBlur(bgmask.astype(np.float32),(0,0),30)
    C=np.stack([cv2.GaussianBlur(np.where(bgmask,I[...,c],0).astype(np.float32),(0,0),30) for c in range(3)],-1)/np.maximum(w,1e-4)[...,None]
    def key(C):
        pd=np.maximum(C[...,2]-C[...,0],0.05)
        a=1-np.clip(diff/pd,0,1)
        a=np.where(a<0.06,0,np.where(a>0.96,1,a)); a[~garbage]=0
        a=np.maximum(a, (m>0.98).astype(np.float32))  # solid core (face, coat)
        a[:40]=0; a[1035:]=0
        return a
    a=key(C)
    # Second pass: local clean plate from pure-background pixels, including the gaps
    # between strands, so the screen colour behind flying hair is estimated locally.
    for sigma in (12,):
        bg2=(a<0.02)&~np.isin(np.arange(1080)[:,None]<40,[True])&(np.arange(1080)[:,None]<1035)
        w=cv2.GaussianBlur(bg2.astype(np.float32),(0,0),sigma)
        C2=np.stack([cv2.GaussianBlur(np.where(bg2,I[...,c],0).astype(np.float32),(0,0),sigma) for c in range(3)],-1)/np.maximum(w,1e-4)[...,None]
        C=np.where((w>0.05)[...,None],C2,C)
        a=key(C)
    bg=np.asarray(Image.open(f"/home/claude/gs/crowd/frames/frame_{110+i:04d}.png").convert("RGB")).astype(np.float32)[112:968]/255
    bg=cv2.resize(bg,(1920,1080),interpolation=cv2.INTER_CUBIC)
    comp=I+(1-a[...,None])*(bg-C)
    comp[:40]=bg[:40]; comp[1035:]=bg[1035:]
    Image.fromarray(np.round(np.clip(comp,0,1)*255).astype(np.uint8)).save(out/"frames"/f"frame_{n:04d}.png")
    Image.fromarray(np.round(a*255).astype(np.uint8)).save(out/"keyer"/f"frame_{n:06d}.png")
    Image.fromarray(((m>0.5)*255).astype(np.uint8)).save(out/"masks"/f"mask_{n:04d}.png")
print("ok")
