"""Three ways to show the lyrics, as stills on pictures of the rough video. The words are stand-ins (the name of the video), not the lyrics.
  python3 scripts/lyric_styles.py FOLDER_WITH_PICTURES OUT.jpg      pictures: p48.png, p57.png, p95.png"""
import os, sys
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); THIN, WIDE = (os.path.join(ROOT, "assets/fonts", f) for f in ("RishgularModel-G3ajm.ttf", "Exsi-yYq5Y.ttf")); W, H = 1920, 1080; INK, PEACH = (232, 226, 240), (255, 158, 112)
def words(line, size, x, y, side="m", font=THIN, track=0.04, gap=0.42):
    """A line of text as a mask, and where each word is. The thin font has no apostrophe, so it is drawn."""
    f = ImageFont.truetype(font, size); m = Image.new("L", (W, H)); d = ImageDraw.Draw(m); pos, cx = [], 0; items = []
    for w in line.split():
        a = cx
        for ch in w: items.append((ch, cx)); cx += (size*0.16 if ch == "'" and font == THIN else f.getlength(ch)) + size*track
        pos.append((a, cx-size*track)); cx += size*gap
    full = cx-size*gap-size*track; x0 = x - {"l": 0, "m": full/2, "r": full}[side]
    for ch, a in items:
        if ch == "'" and font == THIN: d.polygon([(x0+a+size*.03, y+size*.20), (x0+a+size*.11, y+size*.20), (x0+a+size*.07, y+size*.36), (x0+a+size*.02, y+size*.36)], fill=255)
        else: d.text((x0+a, y), ch, font=f, fill=255)
    return m, [(x0+a, x0+b) for a, b in pos]
def lay(im, m, k=1.0, colour=INK, glow=0.0):
    im.paste(Image.new("RGB", im.size, colour), (0, 0), m.point(lambda v: round(v*k)))
    return ImageChops.screen(im, Image.composite(Image.new("RGB", im.size, (255, 110, 70)), Image.new("RGB", im.size), m.filter(ImageFilter.GaussianBlur(18)).point(lambda v: round(v*glow)))) if glow else im
def part(m, a, b): k = Image.new("L", m.size); k.paste(m.crop((int(a)-4, 0, int(b)+6, H)), (int(a)-4, 0)); return k
def sung(im, m, pos, now):
    """The word that is sung now is peach, words before it are white, words to come are faint."""
    for i, (a, b) in enumerate(pos): im = lay(im, part(m, a, b), 0.88 if i <= now else 0.45, PEACH if i == now else INK, 0.22 if i == now else 0)
    return im
def one(im): return sung(im, *words("the one that stayed", 58, 960, 940), 2)                                     # A: quiet line at the bottom
def two(im, x, y, side):                                                                                         # B: in the dark beside the flower, short lines
    for n, (line, now) in enumerate((("the one", 9), ("that", 9), ("stayed", 0))): m, p = words(line, 76, x, y+88*n, side); im = sung(im, m, p, now)
    return im
def three(im, y):                                                                                                # C: left and right of the flower, like the title
    m, p = words("the one", 78, 470, y, "r"); im = sung(im, m, p, 9); m, p = words("stayed", 78, 1510, y, "l"); return sung(im, m, p, 0)
if __name__ == "__main__":
    src, out = sys.argv[1:3]; get = lambda n: Image.open(os.path.join(src, n)).convert("RGB").resize((W, H), Image.LANCZOS); a, b, c = get("p48.png"), get("p57.png"), get("p95.png"); sheet = Image.new("RGB", (1920, 1080*3//2+40), (30, 30, 36))
    rows = [(one(a.copy()), one(c.copy())), (two(a.copy(), 1510, 400, "l"), two(b.copy(), 560, 400, "r")), (three(a.copy(), 480), three(c.copy(), 480))]
    for j, r in enumerate(rows):
        for i, im in enumerate(r): sheet.paste(im.resize((960, 540), Image.LANCZOS), (i*960, j*(540+20)))
    if "--pick" in sys.argv:                                 # the mix that Astra and Claude suggest: beside the flower, and low in close-ups
        sheet = Image.new("RGB", (1920, 1100), (30, 30, 36))
        for i, im in enumerate((two(a.copy(), 1510, 400, "l"), two(b.copy(), 560, 400, "r"), one(get("p42.png")), one(c.copy()))): sheet.paste(im.resize((960, 540), Image.LANCZOS), (i%2*960, i//2*560))
    sheet.save(out, quality=92); print("saved", out)
