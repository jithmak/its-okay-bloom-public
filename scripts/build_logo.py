"""Rebuilds assets/zephyr_logo_original.png (479 px) at 8 times the size as assets/zephyr_logo.png, from the same two fonts, letter by letter.
Run from the project folder:  python3 scripts/build_logo.py"""
from PIL import Image, ImageDraw, ImageFont
import numpy as np, os
K=8; src=Image.open("assets/zephyr_logo_original.png"); A=np.array(src.getchannel("A")).astype(float)/255
H,W=A.shape; F=os.path.expanduser("~/Library/Fonts/")
def edges(m):                                   # sub-pixel box from edge coverage
    def e(p):
        i=np.where(p>0.06)[0]; a,b=i[0],i[-1]; return a+1-p[a], b+p[b]
    x=e(m.max(0)); y=e(m.max(1)); return x[0],y[0],x[1],y[1]
def split(rows):
    c=(A[rows]>0.25).any(0); r=[];s=None
    for i,v in enumerate(list(c)+[False]):
        if v and s is None: s=i
        if not v and s is not None: r.append((s,i)); s=None
    return r
def glyph(face,ch):
    f=ImageFont.truetype(F+face,1600); im=Image.new("L",(3200,3200)); ImageDraw.Draw(im).text((700,2300),ch,font=f,fill=255,anchor="ls"); return im.crop(im.getbbox())
out=Image.new("L",(W*K,H*K),0)
def place(face,s,y0,y1,runs):
    for ch,(a,b) in zip(s,runs):
        m=np.zeros_like(A); m[y0:y1,max(a-1,0):b+1]=A[y0:y1,max(a-1,0):b+1]; x0,t,x1,u=edges(m)
        g=glyph(face,ch); print(ch,"size %.2f x %.2f  scale x %.4f y %.4f"%(x1-x0,u-t,(x1-x0)/g.width,(u-t)/g.height))
        g=g.resize((round((x1-x0)*K),round((u-t)*K)),Image.LANCZOS); p=Image.new("L",out.size,0); p.paste(g,(round(x0*K),round(t*K)))
        out.paste(255,(0,0),p)
top=split(slice(0,51)); bot=split(slice(57,H)); print(top)
place("RishgularModel-G3ajm.ttf","Remixby",0,52,top); place("Exsi-yYq5Y.ttf","ZEPHYR",56,H,bot)
lo=np.array(out.resize((W,H),Image.BOX)).astype(float)/255; d=np.abs(lo-A)
print("mean diff inside letters %.4f, worst letter-area share differing by >40%%: %.4f"%(d.sum()/A.sum(),(d>0.4).sum()/(A>0.5).sum()))
im=Image.merge("RGBA",[Image.new("L",out.size,v) for v in (229,222,212)]+[out]); im.save("assets/zephyr_logo.png")
