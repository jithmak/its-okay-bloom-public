"""Tries the artist's new title artwork (assets/*_new.png) in different layouts on one still.   python3 scripts/title_designs.py STILL.png OUT_FOLDER"""
import glob, os, sys
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); INK = (229, 222, 212); W, H = 1920, 1080
def art(word): a = Image.open(next(p for p in glob.glob(os.path.join(glob.escape(ROOT), "assets", "*_new.png")) if word in os.path.basename(p))).convert("RGBA").getchannel("A"); return a.crop(a.getbbox())
TITLE, NAMES, OLD = art("OKAY"), art("Audien"), art("remix by")      # OLD: "remix by zephyr", only its first two words are used
def gap(a, k):
    """Cuts a line of artwork at its k-th widest empty column, left and right part."""
    c = [a.crop((x, 0, x+1, a.height)).getextrema()[1] > 40 for x in range(a.width)]; runs, s = [], None
    for x, v in enumerate(c):
        if not v and s is None: s = x
        if v and s is not None: runs.append((x-s, s, x)); s = None
    _, s, e = sorted(runs, reverse=True)[k]; return a.crop((0, 0, s, a.height)), a.crop((e, 0, a.width, a.height))
ITS, OKAY = gap(TITLE, 0)
def put(im, a, x, y, w=None, h=None, side="l", ink=1.0):
    """x: left, middle or right edge (side l, m, r). y: top."""
    k = w/a.width if w else h/a.height; b = a.resize((round(a.width*k), round(a.height*k)), Image.LANCZOS).point(lambda v: round(v*ink)); x = round(x - {"l": 0, "m": b.width/2, "r": b.width}[side]); im.paste(Image.new("RGB", b.size, INK), (x, round(y)), b); return b.size
WORD, REMIX_BY = sorted((gap(OLD, k)[0] for k in (0, 1)), key=lambda a: a.width)      # only "REMIX", and "REMIX BY"
LOGO = Image.open(glob.glob(os.path.join(glob.escape(ROOT), "assets", "jithm*.png"))[0]).convert("RGBA").getchannel("A"); LOGO = LOGO.crop(LOGO.getbbox())      # the artist releases as JITHMA (26 December)
_rows = [LOGO.crop((0, y, LOGO.width, y+1)).getbbox() is not None for y in range(LOGO.height)]; DOTS = next(y for y in range(_rows.index(False), LOGO.height) if _rows[y]); UP = DOTS/(LOGO.height-DOTS)      # the two dots stand above the letters: UP = their part, measured in letter heights
def credit():
    """"REMIX BY" and the logo on one line, letters equally high. The dots stand above it."""
    h = 164; a = REMIX_BY.resize((round(REMIX_BY.width*h/REMIX_BY.height), h), Image.LANCZOS); k = h/(LOGO.height-DOTS); b = LOGO.resize((round(LOGO.width*k), round(LOGO.height*k)), Image.LANCZOS); out = Image.new("L", (a.width+72+b.width, b.height)); out.paste(a, (0, b.height-h)); out.paste(b, (a.width+72, 0)); return out
REMIX = credit()
def A(im): "Title, names left, remix right"; put(im, TITLE, W/2, 832, w=790, side="m"); put(im, NAMES, W/2-395, 984, h=22); put(im, REMIX, W/2+395, 981, h=27, side="r")
def B(im): "All in the middle"; put(im, TITLE, W/2, 806, w=740, side="m"); put(im, NAMES, W/2, 944, h=22, side="m"); put(im, REMIX, W/2, 996, h=26, side="m")
def C(im):
    "Song and ZEPHYR side by side"
    d = ImageDraw.Draw(im); put(im, TITLE, W/2-50, 858, h=88, side="r"); put(im, LOGO, W/2+50, 858, h=88); d.line((W/2, 858, W/2, 1002), fill=tuple(round(v*0.45) for v in INK), width=2)
    put(im, NAMES, W/2-50, 978, h=22, side="r"); put(im, WORD, W/2+50, 976, h=26)
def D(im): "Names in the corners"; put(im, TITLE, W/2, 866, w=797, side="m"); put(im, NAMES, 72, 957, h=20); put(im, REMIX, W-72, 953, h=24, side="r")
def E(im): h = 111; y = 446-h/2; put(im, ITS, 580, y, h=h, side="r"); put(im, OKAY, 1370, y, h=h); put(im, NAMES, W/2, 900, h=22, side="m"); put(im, REMIX, W/2, 952, h=26, side="m"); "The flower between the words"
def old(im): t = Image.open(os.path.join(ROOT, "video", "title.png")).resize((W, H), Image.LANCZOS); im.paste(t, (0, 0), t)
NOTE = {"A": "names left, remix right", "B": "all in the middle", "C": "song and ZEPHYR side by side", "D": "names in the corners", "E": "flower between the words", "old": "what is in the clip now"}
if __name__ == "__main__":
    src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); base = Image.open(src).convert("RGB").resize((W, H), Image.LANCZOS); sheet = Image.new("RGB", (W+20, (H//2+20)*3-20), (60, 60, 66)); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    for i, f in enumerate((A, B, C, D, E, old)):
        im = base.copy(); f(im); im.save(os.path.join(out, f"title_{f.__name__}.png")); x, y = (i % 2)*(W//2+20), (i//2)*(H//2+20); sheet.paste(im.resize((W//2, H//2), Image.LANCZOS), (x, y)); ImageDraw.Draw(sheet).text((x+16, y+14), f"{f.__name__.upper()}   {NOTE[f.__name__]}", font=font, fill=(255, 255, 255))
    sheet.save(os.path.join(out, "all.png"))
