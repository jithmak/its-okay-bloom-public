"""Puts the picture story on the song: video/picture_story.mp4 (every still held for the length of its shot, the approved break in the middle)
and one overview picture, video/picture_story.png. Needs ffmpeg on the PATH and the stills in video/story.

  python scripts/story_sheet.py
"""
import glob, os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FPS = 24
CUTS = [0, 7.5, 22.5, 37.5, 45, 52.5, 60, 67.5, 71.25, 76.875, 82.5, 86.25, 101.25, 108.75, 116.25, 123.75, 131.25, 136.875, 142.5, 146.25, 153.75, 161.25, 168.75, 176.25, 187.5]      # starts of shots 1 to 24, and the end
NAMES = ["Closed bud", "First petals", "Starts to open", "Between petals", "First bloom", "Edge lets go", "Holds together", "The break", "Tearing away", "Last petals", "It stayed", "A few return", "First new petal", "More follow",
         "Currents form", "All turn home", "River rushes in", "It rebuilds", "Cover view", "Last ones arrive", "Whole", "Warmth goes out", "Warm to the edge", "Rest, title"]
BREAK = os.path.join(ROOT, "video", "frames", "break_small_petals_v3", "f%04d.png"); BREAK_AT = 67.0      # song second of its frame 0
STORY = os.path.join(ROOT, "video", "story"); FONT = os.path.join(ROOT, "assets", "fonts", "RishgularModel-G3ajm.ttf"); PLAIN = "C:/Windows/Fonts/segoeui.ttf" if os.name == "nt" else "/System/Library/Fonts/Helvetica.ttc"
fr = lambda s: round(s*FPS)
esc = lambda p: p.replace("\\", "/").replace(":", "\\\\:")

def ff(*a):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)])
    if r.returncode: sys.exit("[sheet] ffmpeg failed")

def label(n, size): return f"drawtext=fontfile={esc(PLAIN)}:text='{n:02d}  {CUTS[n-1]:g}-{CUTS[n]:g} s  {NAMES[n-1]}':fontsize={size}:fontcolor=0xE5DED4@0.75:x=w*0.02:y=h-{round(size*1.7)}"
TITLE = ",".join([f"drawtext=fontfile={esc(FONT)}:text='IT':fontsize=64:fontcolor=0xE5DED4:x=551-text_w:y=590", "drawbox=x=558:y=592:w=7:h=17:color=0xE5DED4:t=fill", f"drawtext=fontfile={esc(FONT)}:text='S OKAY':fontsize=64:fontcolor=0xE5DED4:x=573:y=590"])      # the font has no apostrophe, so a small bar stands in for it

if __name__ == "__main__":
    still = {n: os.path.join(STORY, f"shot{n:02d}.png") for n in range(1, 25) if not 8 <= n <= 11}
    gone = [n for n, p in still.items() if not os.path.exists(p)]
    if gone: sys.exit(f"[sheet] stills missing: {gone}")
    x264 = ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", FPS]; total = 0
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        def part(n, args, count, extra=""):
            global total
            p = os.path.join(tmp, f"p{len(parts):02d}.mp4"); ff(*args, "-frames:v", count, "-vf", f"scale=1280:720:flags=lanczos,setsar=1{extra},{label(n, 20)}", *x264, p); parts.append(p); total += count
        for n in range(1, 25):
            a, b = fr(CUTS[n-1]), fr(CUTS[n])
            if n not in still: part(n, ["-framerate", FPS, "-start_number", a-fr(BREAK_AT), "-i", BREAK], b-a); continue
            src = ["-loop", 1, "-framerate", FPS, "-i", still[n]]
            if n == 24: t = fr(183.75); part(n, src, t-a); part(n, src, b-t, "," + TITLE)
            else: part(n, src, b-a)
        lst = os.path.join(tmp, "list.txt"); open(lst, "w").write("".join(f"file '{p.replace(os.sep, '/')}'\n" for p in parts))
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from song import SOUND as song
        ff("-f", "concat", "-safe", 0, "-i", lst, "-i", song, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", os.path.join(ROOT, "video", "picture_story.mp4"))
        for n in range(1, 25):      # overview: 4 across, 6 down. For the break, the middle of each shot
            src = still.get(n) or BREAK % (fr((CUTS[n-1]+CUTS[n])/2) - fr(BREAK_AT)); ff("-i", src, "-vf", f"scale=640:360:flags=lanczos,setsar=1,{label(n, 17)}", os.path.join(tmp, f"s{n:02d}.png"))
        ff("-start_number", 1, "-i", os.path.join(tmp, "s%02d.png"), "-vf", "tile=4x6:padding=6:color=0x202028", "-frames:v", 1, os.path.join(ROOT, "video", "picture_story.png"))
    print(f"[sheet] {total} frames, {total/FPS:g} s")
