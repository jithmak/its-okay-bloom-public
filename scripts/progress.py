"""Live progress bar for a render. Only reads the frames folder; closing it does not stop the render.

  python scripts/progress.py drop2_v1 732
"""
import sys, os, time, glob

name, total = sys.argv[1], int(sys.argv[2])
folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "video", "frames", name)
while True:
    times = []
    for f in glob.glob(os.path.join(glob.escape(folder), "**", "f*.png"), recursive=True):
        try: times.append(os.path.getmtime(f))
        except OSError: pass
    times.sort(); n = len(times); p = min(1.0, n/total); k = int(p*40); left = "working out time left"
    if n > 4:
        recent = times[-60:]; per = (recent[-1]-recent[0])/(len(recent)-1)
        left = f"about {int(per*(total-n)/60)+1} min left"
        if time.time()-recent[-1] > 180: left += "  NO NEW FRAME FOR 3 MIN"
    print(f"\r[{'#'*k}{'-'*(40-k)}] {p*100:3.0f}%  {n}/{total}  {left}".ljust(100), end="", flush=True)
    if n >= total: print("\nAll frames drawn."); break
    time.sleep(5)
