"""YouTube thumbnails, 1920 x 1080, from the approved cover picture and a lossless picture of the final render, with the artist's lettering.
  python3 scripts/thumbnail.py OUT_FOLDER"""
import os, sys
import numpy as np
from PIL import Image, ImageChops, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lyric_styles as L
ROOT, W, H, K = L.ROOT, 1920, 1080, 1.5; L.W, L.H = W, H          # the layout is written for 1280 x 720 and drawn K times as large
q = lambda v: round(v*K)
asset = lambda k: os.path.join(ROOT, "assets", next(f for f in sorted(os.listdir(os.path.join(ROOT, "assets"))) if k(f)))
def alpha(path): a = Image.open(path).convert("RGBA").getchannel("A"); return a.crop(a.getbbox())
TITLE = alpha(asset(lambda f: f.endswith("Tittle_new.png"))); NAMES = alpha(asset(lambda f: f.startswith("Audien"))); LOGO = alpha(asset(lambda f: f.startswith("jithm")))
def words():                                                    # IT'S and OKAY, cut at the widest gap between them
    on = np.asarray(TITLE).max(0) > 20; gaps = []; s = None
    for x, v in enumerate(on):
        if not v and s is None: s = x
        if v and s is not None: gaps.append((x-s, s, x)); s = None
    _, a, b = max(gaps); cut = lambda m: m.crop(m.getbbox())
    return cut(TITLE.crop((0, 0, a, TITLE.height))), cut(TITLE.crop((b, 0, TITLE.width, TITLE.height)))
def put(im, m, x, y, width=None, height=None, colour=L.INK):
    k = q(width)/m.width if width else q(height)/m.height; m = m.resize((round(m.width*k), round(m.height*k)), Image.LANCZOS)
    full = Image.new("L", (W, H)); full.paste(m, (q(x), q(y)))
    shade = full.filter(ImageFilter.GaussianBlur(q(14))).point(lambda v: min(255, v*2))
    im.paste((4, 6, 18), (0, 0), shade.point(lambda v: round(v*0.55))); im.paste(colour, (0, 0), full); return m.width/K, m.height/K
def remix(im, x, y, size):                                      # JITHMA in the artist's own letters, then REMIX
    w, h = put(im, LOGO, x, y, height=size, colour=L.PEACH); m, _ = L.words("REMIX", q(size*1.25), 0, 0, "l"); r = m.crop(m.getbbox()); put(im, r, x+w+size*0.5, y, height=h)
def cover():
    art = Image.open(os.path.join(ROOT, "renders/poster/poster_front_clean.png")).convert("RGB"); bg = art.getpixel((8, 8))
    x0, y0, x1, y1 = art.point(lambda v: 0 if v < 40 else v).getbbox(); k = q(640)/(y1-y0); art = art.resize((round(art.width*k), round(art.height*k)), Image.LANCZOS)
    at = (round(q(1230)-x1*k), round(q(360)-(y0+y1)/2*k)); top = Image.new("RGB", (W, H), bg); top.paste(art, at); im = ImageChops.lighter(Image.new("RGB", (W, H), bg), top)
    its, okay = words(); k = 500/okay.width
    put(im, its, 70, 130, height=okay.height*k); put(im, okay, 70, 130+okay.height*k+34, width=500)
    remix(im, 72, 455, 50); put(im, NAMES, 72, 550, width=470)
    return im
def bloom():
    im = Image.open(os.path.join(ROOT, "video/frames/final/7_warm/f0354.png")).convert("RGB").crop((173, 99, 1613, 909)).resize((W, H), Image.LANCZOS)
    its, okay = words(); h = 74
    wi = round(its.width*h/its.height); wo = round(okay.width*h/okay.height)
    put(im, its, 162-wi/2, 323, height=h, colour=L.PEACH); put(im, okay, 1118-wo/2, 323, height=h, colour=L.PEACH)
    remix(im, 46, 630, 40); return im
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for name, make in (("thumbnail_A_cover", cover), ("thumbnail_B_bloom", bloom)):
    p = os.path.join(out, name+".jpg"); make().save(p, quality=92, subsampling=0); print(p, Image.open(p).size, os.path.getsize(p)//1024, "KB")
