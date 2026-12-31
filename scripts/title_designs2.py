"""Second round: more versions of C (song and ZEPHYR side by side) and E (flower between the words).   python3 scripts/title_designs2.py STILL.png OUT_FOLDER"""
import os, sys
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from title_designs import INK, ITS, LOGO, NAMES, OKAY, REMIX, TITLE, W, H, WORD, put
PEACH, DIM = (255, 176, 132), tuple(round(v*0.45) for v in INK); HX, HY = 960, 446      # where the heart is on the still
wide = lambda a, h: a.width*h/a.height
def moved(im, dx, dy):
    """The whole picture moved, the way another camera position would show it. The empty edge is filled with the dark next to it."""
    out = im.transform(im.size, Image.AFFINE, (1, 0, -dx, 0, 1, -dy), Image.BICUBIC); d = max(0, dy)
    if d: out.paste(im.crop((0, 0, W, 1)).resize((W, d)), (0, 0))
    if dx < 0: out.paste(out.crop((W+dx-1, 0, W+dx, H)).resize((-dx, H)), (W+dx, 0))
    return out
def spark(im, x, y, r=5):
    """A small warm light, like the heart."""
    g = Image.new("L", im.size); d = ImageDraw.Draw(g); d.ellipse((x-r*3, y-r*3, x+r*3, y+r*3), fill=150); g = g.filter(ImageFilter.GaussianBlur(r*2.4)); d = ImageDraw.Draw(g); im.paste(Image.new("RGB", im.size, (255, 122, 84)), (0, 0), g)
    c = Image.new("L", (r*16, r*16)); ImageDraw.Draw(c).ellipse((0, 0, r*16-1, r*16-1), fill=255); c = c.resize((r*2, r*2), Image.LANCZOS); im.paste(Image.new("RGB", c.size, (255, 214, 190)), (round(x-r), round(y-r)), c)
def C2(im):
    h = 92; g = 46; x = (W - wide(TITLE, h) - wide(LOGO, h) - 2*g)/2; m = x + wide(TITLE, h) + g; put(im, TITLE, x, 850, h=h); put(im, LOGO, m+g, 850, h=h); ImageDraw.Draw(im).line((m, 850, m, 1004), fill=DIM, width=2); put(im, NAMES, x, 980, h=22); put(im, WORD, m+g+wide(LOGO, h), 977, h=27, side="r"); return im
def C3(im): put(im, TITLE, 84, 886, h=88); put(im, NAMES, 84, 996, h=22); put(im, LOGO, W-84, 886, h=88, side="r"); put(im, WORD, W-84, 993, h=27, side="r"); return im
def C4(im):
    h = 92; g = 62; x = (W - wide(TITLE, h) - wide(LOGO, h) - 2*g)/2; m = x + wide(TITLE, h) + g; put(im, TITLE, x, 850, h=h); put(im, LOGO, m+g, 850, h=h); spark(im, m, 850+h/2); put(im, NAMES, x, 980, h=22); put(im, WORD, m+g+wide(LOGO, h), 977, h=27, side="r"); return im
def C5(im): put(im, TITLE, W/2, 772, w=560, side="m"); ImageDraw.Draw(im).line((W/2-280, 872, W/2+280, 872), fill=DIM, width=2); put(im, LOGO, W/2, 894, w=560, side="m"); put(im, NAMES, W/2-280, 1014, h=20); put(im, WORD, W/2+280, 1011, h=25, side="r"); return im
def words(im, x, y, h, gap): put(im, ITS, x-gap[0], y-h/2, h=h, side="r"); put(im, OKAY, x+gap[1], y-h/2, h=h)
def E2(im): im = moved(im, -73, 72); words(im, 887, 518, 111, (380, 410)); put(im, NAMES, 900, 960, h=22, side="m"); put(im, REMIX, 900, 1008, h=26, side="m"); return im
def E3(im):
    im = moved(im, -73, 72); top = im.copy(); mask = im.convert("L").filter(ImageFilter.GaussianBlur(3)).point(lambda v: 0 if v < 26 else min(255, (v-26)*9)); lay = Image.new("L", im.size)      # the flower itself, so the words can go behind it
    ImageDraw.Draw(lay).ellipse((570, 120, 1240, 800), fill=255); mask = ImageChops.multiply(mask, lay); words(im, 887, 518, 152, (236, 272)); im.paste(top, (0, 0), mask); put(im, NAMES, 900, 960, h=22, side="m"); put(im, REMIX, 900, 1008, h=26, side="m"); return im
def E4(im):
    im = moved(im, -73, 72); clean = im.copy(); words(im, 887, 518, 111, (380, 410)); ink = ImageChops.difference(im, clean).convert("L").point(lambda v: min(255, round(v*1.2))); near = Image.new("L", (W, 1)); near.putdata([round(255*max(0, 1-max(0, abs(x-887)-370)/330)**1.4) for x in range(W)]); near = near.resize((W, H)); im.paste(Image.new("RGB", im.size, (255, 158, 112)), (0, 0), ImageChops.multiply(ink, near))
    halo = ImageChops.multiply(ink, near).filter(ImageFilter.GaussianBlur(16)).point(lambda v: round(v*0.42)); im = ImageChops.screen(im, Image.composite(Image.new("RGB", im.size, (255, 110, 70)), Image.new("RGB", im.size), halo)); put(im, NAMES, 900, 926, h=28, side="m"); put(im, REMIX, 900, 984, h=33, side="m"); return im
def E5(im): im = moved(im, -73, 14); words(im, 887, 460, 111, (380, 410)); put(im, LOGO, 900, 842, h=74, side="m"); put(im, WORD, 900, 800, h=22, side="m"); put(im, NAMES, 900, 976, h=22, side="m"); return im
NOTE = {"C2": "one centred line", "C3": "left and right corners", "C4": "a small heart light between", "C5": "stacked, same width", "E2": "everything centred", "E3": "big words, behind the petals", "E4": "words lit by the heart", "E5": "with your ZEPHYR logo"}
if __name__ == "__main__":
    src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); base = Image.open(src).convert("RGB").resize((W, H), Image.LANCZOS); w, h = W//2, H//2; sheet = Image.new("RGB", (W+20, (h+20)*4-20), (60, 60, 66)); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    for i, f in enumerate((C2, E2, C3, E3, C4, E4, C5, E5)):
        im = f(base.copy()); k = f.__name__; im.save(os.path.join(out, f"title_{k}.png")); x, y = (i % 2)*(w+20), (i//2)*(h+20); sheet.paste(im.resize((w, h), Image.LANCZOS), (x, y)); ImageDraw.Draw(sheet).text((x+16, y+14), f"{k}   {NOTE[k]}", font=font, fill=(255, 255, 255))
    sheet.save(os.path.join(out, "all2.png"))
