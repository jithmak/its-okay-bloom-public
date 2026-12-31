"""A small, calm progress screen for the final render, with every step. Only reads; closing it does not stop anything.

  python3 scripts/bar.py
"""
import glob, os, subprocess, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, "video")
TOTAL, TITLE, TITLE_FROM = 4500, 630, 433
SIZE = {"final_v1.mp4": 175e6, "final_v1_lyrics.mp4": 155e6}      # about how big each video gets, for the bar only


def read(name):
    try: return open(os.path.join(V, "frames", name), errors="replace").read()
    except OSError: return ""


def when(path):
    try: return os.path.getmtime(path)
    except OSError: return 0


def size(name):
    try: return os.path.getsize(os.path.join(V, name)) / SIZE[name]
    except OSError: return 0


def running(what):
    return subprocess.run(["pgrep", "-f", what], capture_output=True).returncode == 0


def bar(label, share, done, note=""):
    k = 24 if done else int(min(share, 0.99) * 24)
    text = "done" if done else f"{int(min(share, 0.99) * 100):3d}%" if share else "waiting"
    return f"{label:12s} {'█' * k}{'░' * (24 - k)}  {text}{note}"


while True:
    log, lyr = read("final_render.log"), read("final_lyrics.log")
    n = len(glob.glob(os.path.join(glob.escape(V), "frames", "final", "*", "f*.png")))
    saved = "[final] saved" in log
    titled = saved or "pictures with title" in log
    started = when(os.path.join(V, "frames", "final_render.log"))
    new = [f for f in glob.glob(os.path.join(glob.escape(V), "frames", "final_title", "f*.png")) if not os.path.islink(f)]
    sung = saved and "LYRICS DONE" in lyr and when(os.path.join(V, "frames", "final_lyrics.log")) >= started
    title = 0 if n < TOTAL else len(new) / (TITLE - TITLE_FROM)
    rows = ["FINAL VIDEO", "",
            bar("Pictures", n / TOTAL, n >= TOTAL, "" if n >= TOTAL else f"   {n} of {TOTAL}"),
            bar("Title", title, titled),
            bar("Video", size("final_v1.mp4") if titled else 0, saved),
            bar("Lyrics", size("final_v1_lyrics.mp4") if saved else 0, sung), ""]
    if sung: rows.append("ALL FINISHED")
    elif "NOT FINISHED" in log or "Traceback" in log + lyr: rows.append("STOPPED: something went wrong")
    elif not running("scripts/(render_final|lyric_video).py"): rows.append("STOPPED: nothing is running")
    else: rows.append("Working...")
    print("\033[2J\033[3J\033[H" + "\n".join(rows), flush=True)
    if sung: break
    time.sleep(3)
