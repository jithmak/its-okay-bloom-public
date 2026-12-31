"""Puts title E4 on the pictures of the ending (scripts/warm_clip.py): it fades in, and the peach spreads out from the heart through the letters.
  python3 scripts/title_video.py FOLDER_WITH_FRAMES OUT_FOLDER      any 16:9 size. Frames before the title are linked, not copied."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageChops, ImageFilter
from title_designs import INK, ITS, NAMES, OKAY, REMIX, UP, W, H, put
START, FADE, LIT, LIT_LONG = 18.0, 2.0, 18.7, 3.6; HX, HY = 887, 518      # clip seconds; the heart on a 1920 x 1080 picture
ease = lambda x: (lambda x: x*x*(3-2*x))(min(max(x, 0.0), 1.0))
def layer(*what):
    i = Image.new("RGB", (W, H))
    for a, x, y, h, side in what: put(i, a, x, y, h=h, side=side)
    return i.getchannel("R").point(lambda v: min(255, round(v*255/INK[0])))
def titled(im, t):
    k = ease((t-START)/FADE)
    if not k: return im
    size = im.size; words = layer((ITS, HX-380, HY-55, 111, "r"), (OKAY, HX+410, HY-55, 111, "l")); small = layer((NAMES, 900, 926, 28, "m"), (REMIX, 900, 984-33*UP, 33*(1+UP), "m")); full = ImageChops.lighter(words, small).resize(size, Image.LANCZOS)
    im.paste(Image.new("RGB", size, INK), (0, 0), full.point(lambda v: round(v*k))); reach = 330*ease((t-LIT)/LIT_LONG)
    if reach < 1: return im
    g = Image.new("L", (W, 1)); g.putdata([round(255*k*max(0, 1-max(0, abs(x-HX)-370)/reach)**1.4) for x in range(W)]); lit = ImageChops.multiply(words, g.resize((W, H))); halo = lit.filter(ImageFilter.GaussianBlur(16)).point(lambda v: round(v*0.42)).resize(size, Image.LANCZOS); lit = lit.resize(size, Image.LANCZOS)
    im.paste(Image.new("RGB", size, (255, 158, 112)), (0, 0), lit); return ImageChops.screen(im, Image.composite(Image.new("RGB", size, (255, 110, 70)), Image.new("RGB", size), halo))
def one(job):
    a, b, t = job
    if os.path.lexists(b): os.remove(b)
    if t <= START: os.symlink(os.path.abspath(a), b)
    else: titled(Image.open(a).convert("RGB"), t).convert("RGBA").save(b)      # RGBA like the linked ones: ffmpeg drops the rest when the kind changes midway
if __name__ == "__main__":
    src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); jobs = [(os.path.join(src, f), os.path.join(out, f), int(f[1:5])/24) for f in sorted(os.listdir(src)) if f.endswith(".png")]
    with ProcessPoolExecutor(6) as p: list(p.map(one, jobs, chunksize=8))
    print(len(jobs), "pictures with title ->", out)
