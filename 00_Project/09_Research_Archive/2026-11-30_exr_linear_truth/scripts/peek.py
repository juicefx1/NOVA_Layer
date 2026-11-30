import sys,glob,os,numpy as np,cv2
import OpenEXR,Imath
rows=[]
for pat in sys.argv[1:]:
    fs=sorted(glob.glob(pat)); f=fs[len(fs)//2]; ext=f.rsplit('.',1)[1]
    if ext=='exr':
        e=OpenEXR.InputFile(f);h=e.header();w=h['dataWindow'];W,H=w.max.x-w.min.x+1,w.max.y-w.min.y+1
        ch=sorted(h['channels']); rgb=[c for c in ('R','G','B') if c in ch]
        im=np.dstack([np.frombuffer(e.channel(c,Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W) for c in rgb[::-1]]) if len(rgb)==3 else np.dstack([np.frombuffer(e.channel(ch[0],Imath.PixelType(Imath.PixelType.FLOAT)),np.float32).reshape(H,W)]*3)
        info=f"{W}x{H} ch={ch[:8]} {h['compression']} min={im.min():.3f} max={im.max():.2f}"
        im=np.clip(im,0,1)
    else:
        im=cv2.imread(f,cv2.IMREAD_UNCHANGED); info=f"{im.shape} {im.dtype}"; im=im[...,:3].astype(np.float32)/(65535 if im.dtype==np.uint16 else 255)
    print(os.path.basename(f),len(fs),ext,info)
    t=cv2.resize((im*255).astype(np.uint8),(480,int(480*im.shape[0]/im.shape[1])));t=t[:270] if t.shape[0]>=270 else cv2.copyMakeBorder(t,0,270-t.shape[0],0,0,0)
    cv2.putText(t,os.path.basename(f)[:28],(4,16),0,0.45,(0,255,255),1);rows.append(t)
while len(rows)%3: rows.append(np.zeros_like(rows[0]))
cv2.imwrite(os.path.expanduser('~/mnt/NOVA_Layer/06_Test/reports/new_clips_peek.jpg'),np.vstack([np.hstack(rows[i:i+3]) for i in range(0,len(rows),3)]))
