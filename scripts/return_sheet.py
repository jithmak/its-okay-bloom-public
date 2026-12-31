"""Labelled overview of the stills of one part. Needs ffmpeg on the PATH.

  python scripts/return_sheet.py FOLDER_WITH_STILLS OUT.png [part]      part: 4 (the usual), 1, 2 or 6
"""
import glob, os, subprocess, sys, tempfile
FONT = "C\\\\:/Windows/Fonts/segoeui.ttf" if os.name == "nt" else "/System/Library/Fonts/Helvetica.ttc"
src, out = sys.argv[1:3]; files = sorted(glob.glob(os.path.join(glob.escape(src), "f*.png"))) 
START, cuts = {"4": (86.25, [(37.5, 16), (30, 15), (22.5, 14), (15, 13), (0, 12)]), "2": (37.5, [(22.5, 7), (15, 6), (7.5, 5), (0, 4)]), "6": (161.25, [(15, 24), (7.5, 23), (0, 22)]), "1": (0.0, [(22.5, 3), (7.5, 2), (0, 1)])}[(sys.argv[3:] or ["4"])[0]]
with tempfile.TemporaryDirectory() as tmp:
    for i, f in enumerate(files, 1):
        t = int(os.path.basename(f)[1:5])/24; shot = next(n for a, n in cuts if t >= a)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f, "-vf", f"scale=800:450:flags=lanczos,setsar=1,format=rgb24,drawtext=fontfile={FONT}:text='{i}   shot {shot}   song {START+t:.1f} s':fontsize=20:fontcolor=white:x=14:y={"14" if START > 160 else "h-36"}", os.path.join(tmp, f"s{i:02d}.png")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-start_number", "1", "-i", os.path.join(tmp, "s%02d.png"), "-vf", f"tile=3x{-(-len(files)//3)}:padding=6", "-frames:v", "1", out], check=True)
print(len(files), "stills ->", out)
