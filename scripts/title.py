"""The title of the video as a see-through picture, 3840 x 2160, in the same letters and colour as the cover: title, then the artists on the left and the remix logo on the right.

  python3 scripts/title.py                         makes video/title.png
  python3 scripts/title.py --on FOLDER 18 2    also puts it on the stills f0000.png in FOLDER, fading in from second 18 for 2 seconds
"""
import glob, os, sys
from PIL import Image
import cover_text as T

W, H, WIDE = 3840, 2160, 1500                      # WIDE: how broad the block is
def make():
    im = Image.new("RGB", (T.SIZE, T.SIZE)); x = (T.SIZE-WIDE)//2; f = T.font(120); T.put(im, T.TITLE, f, x, 1000, T.fit(T.TITLE, f, WIDE)); T.put(im, T.ARTISTS, T.font(45), x, 1200, 2); T.logo(im, x+WIDE, 1200, 465)
    a = im.getchannel("R").point(lambda v: min(255, round(v*255/T.INK[0]))); full = Image.new("L", (W, H)); full.paste(a.crop((x-20, 840, x+WIDE+20, 1250)), ((W-WIDE)//2-20, round(H*0.84)-160)); out = Image.new("RGBA", (W, H), T.INK+(0,)); out.putalpha(full); return out

if __name__ == "__main__":
    t = make(); t.save(T.ROOT/"video/title.png")
    if "--on" in sys.argv:
        d, a, long_ = sys.argv[sys.argv.index("--on")+1:][:3]
        for p in glob.glob(os.path.join(glob.escape(d), "f*.png")):
            x = (int(os.path.basename(p)[1:5])/24-float(a))/float(long_); x = min(max(x, 0), 1); k = x*x*(3-2*x)
            if k: im = Image.open(p).convert("RGBA"); s = t.resize(im.size, Image.LANCZOS); s.putalpha(s.getchannel("A").point(lambda v: round(v*k))); Image.alpha_composite(im, s).convert("RGB").save(p)
