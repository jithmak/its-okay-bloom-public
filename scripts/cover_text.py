"""Sets the cover text over renders/cover_clean.png. Run:  python3 scripts/cover_text.py [A] [B]
A = wide: title spread margin to margin, artists lower left, logo lower right.
B = lockup: tight title with the artists set to the same width underneath, logo lower right."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
TITLE, ARTISTS = "IT\u2019S OKAY", "Audien, Mike Williams & RYVM"
INK = (229, 222, 212)                           # the logo's own colour, used for all text
SIZE, M, SS = 3000, 220, 2                      # canvas, side margin, supersampling
FACE = str(next((p for p in (ROOT/"assets/fonts/RishgularModel-G3ajm.ttf", Path.home()/"Library/Fonts/RishgularModel-G3ajm.ttf") if p.exists()), "RishgularModel-G3ajm.ttf"))
DRAWN = "\u2019,"                               # blank in this font, so drawn here with its stroke width
STROKE = 0.142                                  # stroke width as a share of capital height

def font(cap):
    """Font whose capital letters are `cap` pixels high."""
    b = ImageFont.truetype(FACE, 1000).getbbox("H"); return ImageFont.truetype(FACE, round(1000*cap*SS/(b[3] - b[1])))

def capital(f): b = f.getbbox("H"); return b[3] - b[1]

def ink(c, f):
    """True left and right ink edge of one letter, measured from its pixels."""
    im = Image.new("L", (f.size*3, f.size*3), 0); ImageDraw.Draw(im).text((f.size, f.size*2), c, font=f, fill=255, anchor="ls")
    b = im.point(lambda v: 255*(v > 127)).getbbox(); return b[0] - f.size, b[2] - f.size

def weight(s, i): return 0.5 if "\u2019" in s[i:i+2] else 0.72 if " " in s[i:i+2] else 1.0      # less tracking beside the apostrophe and word spaces

def layout(s, f, track):
    """Pen positions with kerning and tracking (in final pixels), plus the ink's left and right edge."""
    xs, x = [], 0.0
    for i, c in enumerate(s):
        xs.append(x)
        if i + 1 < len(s): x += f.getlength(s[i:i+2]) - f.getlength(s[i+1]) + track*SS*weight(s, i) + (0.045*capital(f) if "\u2019" in s[i:i+2] else 0)      # a little air around the drawn apostrophe
    return xs, ink(s[0], f)[0], xs[-1] + ink(s[-1], f)[1]

def width(s, f, track=0): _, l, r = layout(s, f, track); return (r - l)/SS

def fit(s, f, w): return (w - width(s, f))/sum(weight(s, i) for i in range(len(s) - 1))

def put(img, s, f, x, base, track=0):
    xs, l, r = layout(s, f, track); x0, y, H = x*SS - l, base*SS, capital(f)
    mask = Image.new("L", (SIZE*SS, SIZE*SS), 0); d = ImageDraw.Draw(mask)
    for i, (c, dx) in enumerate(zip(s, xs)):
        if c not in DRAWN: d.text((x0 + dx, y), c, font=f, fill=255, anchor="ls"); continue
        w = STROKE*H
        if c == ",": cx, top, h, lean = x0 + dx + 0.10*H + w/2, y - w, 0.29*H, 0.09*H                 # sits close to its word
        else:                                                                                       # centred between its neighbours' ink
            a = x0 + xs[i-1] + ink(s[i-1], f)[1]; b = x0 + xs[i+1] + ink(s[i+1], f)[0]; cx, top, h, lean = (a + b)/2, y - H, 0.31*H, 0.07*H
        d.polygon([(cx - w/2 + lean/2, top), (cx + w/2 + lean/2, top), (cx + w/2 - lean/2, top + h), (cx - w/2 - lean/2, top + h)], fill=255)
    img.paste(Image.new("RGB", img.size, INK), (0, 0), mask.resize(img.size, Image.LANCZOS))
    print(f"  {s!r}: x {round((x0+l)/SS)}..{round((x0+r)/SS)}, baseline {base}, capitals {round(H/SS)} px, tracking {track:.0f}")

def logo(img, right, bottom, w):
    """Remix by ZEPHYR, from assets/zephyr_logo.png."""
    a = Image.open(ROOT/"assets/zephyr_logo.png").getchannel("A"); a = a.crop(a.getbbox()); h = round(a.height*w/a.width)
    img.paste(Image.new("RGB", (w, h), INK), (right - w, bottom - h), a.resize((w, h), Image.LANCZOS))
    print(f"  logo: x {right-w}..{right}, y {bottom-h}..{bottom}")

def wide(img):
    t = font(235); put(img, TITLE, t, M, 2490, fit(TITLE, t, SIZE - 2*M))
    put(img, ARTISTS, font(62), M, 2780, 3); logo(img, SIZE - M, 2780, 680)

def lockup(img):
    t = font(275); w = width(TITLE, t); put(img, TITLE, t, M, 2608)
    cap = 80; a = font(cap)
    while width(ARTISTS, a) > w: cap -= 1; a = font(cap)
    put(img, ARTISTS, a, M, 2780, fit(ARTISTS, a, w)); logo(img, SIZE - M, 2780, 760)

if __name__ == "__main__":
    for k in sys.argv[1:] or ["A", "B"]:
        img = Image.open(ROOT/"renders/cover_clean.png").convert("RGB"); assert img.size == (SIZE, SIZE)
        print(k); {"A": wide, "B": lockup}[k](img); img.save(ROOT/f"renders/cover_text_{k}.png")
