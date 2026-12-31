"""1:1 poster drafts with the artist's new title artwork, 3000 x 3000. Never touches renders/cover_final.*.   python3 scripts/poster.py BIG.png SMALL.png OUT_FOLDER      (the two pictures come from scripts/poster_shot.py)"""
import os, sys
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from title_designs import INK, ITS, LOGO, NAMES, OKAY, REMIX, ROOT, TITLE, UP, WORD
N = 3000; M = 220
def sharp(a, h):
    """Enlarges the small artwork with clean edges: enlarge, smooth, then cut the edge hard again."""
    k = h/a.height; w = round(a.width*k); s = max(2, min(4, round(6000/w))); p = 6; q = Image.new("L", (a.width+2*p, a.height+2*p)); q.paste(a, (p, p)); b = q.resize((round(q.width*k*s), round(q.height*k*s)), Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.55*k*s)); b = b.point(lambda v: max(0, min(255, round((v-128)*6+128))))
    return b.resize((b.width//s, b.height//s), Image.LANCZOS), p*k
def put(ink, a, x, y, h, side="l"): b, p = sharp(a, h); w = b.width-2*p; ink.paste(255, (round(x-p-{"l": 0, "m": w/2, "r": w}[side]), round(y-p)), b); return w
def paint(im, ink, near=None):
    im.paste(Image.new("RGB", im.size, INK), (0, 0), ink)
    if near is None: return im
    lit = ImageChops.multiply(ink, near); im.paste(Image.new("RGB", im.size, (255, 158, 112)), (0, 0), lit); halo = lit.filter(ImageFilter.GaussianBlur(27)).point(lambda v: round(v*0.42)); return ImageChops.screen(im, Image.composite(Image.new("RGB", im.size, (255, 110, 70)), Image.new("RGB", im.size), halo))
def near(cx, free, reach, rows): g = Image.new("L", (N, 1)); g.putdata([round(255*max(0, 1-max(0, abs(x-cx)-free)/reach)**1.4) for x in range(N)]); n = Image.new("L", (N, N)); n.paste(g.resize((N, rows[1]-rows[0])), (0, rows[0])); return n
wide = lambda a, w: w*a.height/a.width
def P1(cover, big, small): i = Image.new("L", (N, N)); put(i, TITLE, M, 2250, wide(TITLE, N-2*M)); put(i, NAMES, M, 2706, 76); put(i, REMIX, N-M, 2698, 92, "r"); return paint(cover, i)
def P2(cover, big, small): i = Image.new("L", (N, N)); put(i, TITLE, M, 2360, 178); put(i, NAMES, M, 2622, 68); put(i, LOGO, N-M, 2360-178*UP, 178*(1+UP), "r"); put(i, WORD, N-M, 2614, 84, "r"); return paint(cover, i)
def P3(cover, big, small): i = Image.new("L", (N, N)); h = 172; put(i, ITS, 780, 1500-h/2, h, "r"); put(i, OKAY, 2195, 1500-h/2, h); put(i, NAMES, 1480, 2480, 74, "m"); put(i, REMIX, 1480, 2620, 88, "m"); return paint(small, i, near(1488, 700, 520, (1300, 1700)))
def P4(cover, big, small): i = Image.new("L", (N, N)); put(i, TITLE, M, 2330, wide(TITLE, N-2*M)); put(i, NAMES, M, 2768, 74); put(i, REMIX, N-M, 2761, 88, "r"); return paint(big, i, near(1425, 60, 1150, (2200, 2730)))
NOTE = {"P1": "your cover, new title", "P2": "your cover, with JITHMA logo", "P3": "like E4 in the video", "P4": "warm flower, big lit title"}
if __name__ == "__main__" and sys.argv[1] == "--final":      # --final CLEAN.png OUT.png: poster P2 on the orange picture without the cube
    P2(Image.open(sys.argv[2]).convert("RGB"), None, None).save(sys.argv[3])
elif __name__ == "__main__":
    big, small, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True); load = lambda p: Image.open(p).convert("RGB").resize((N, N), Image.LANCZOS); pics = [load(os.path.join(ROOT, "renders", "cover_clean.png")), load(big), load(small)]; w = 900; sheet = Image.new("RGB", (w*2+20, w*2+20+190), (60, 60, 66)); f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    for j, d in enumerate((P1, P2, P3, P4)):
        im = d(*[p.copy() for p in pics]); k = d.__name__; im.save(os.path.join(out, f"poster_{k}.png")); x, y = (j % 2)*(w+20), (j//2)*(w+20); sheet.paste(im.resize((w, w), Image.LANCZOS), (x, y)); ImageDraw.Draw(sheet).text((x+18, y+14), f"{k}   {NOTE[k]}", font=f, fill="white"); sheet.paste(im.resize((150, 150), Image.LANCZOS), (20+j*170, 2*w+40))      # the row below: how it looks as a small picture on a phone
    sheet.save(os.path.join(out, "all.png"))
