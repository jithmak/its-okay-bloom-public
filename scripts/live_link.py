"""Lets a visible Blender window play build steps while you watch.

  open -na /Applications/Blender.app --args --factory-startup -P scripts/live_link.py -- <folder>
Every new cmd_*.py in <folder> is run once inside Blender; its result goes to a .log
next to it. If the file defines run() as a generator, each yield is a pause in seconds.
Only this one local folder is read; nothing listens on the network.
"""
import bpy, sys, os, glob, traceback
FOLDER = sys.argv[sys.argv.index("--")+1]
done, job = set(), [None, None]
bpy.context.preferences.view.show_splash = False

def finish(path, msg):
    with open(path[:-3] + ".log", "w") as f: f.write(msg)
    job[:] = [None, None]

def tick():
    try:
        if job[0] is not None:
            try: return max(0.01, float(next(job[0]) or 0.01))
            except StopIteration: finish(job[1], "OK"); return 0.2
        for p in sorted(glob.glob(os.path.join(FOLDER, "cmd_*.py"))):
            if p in done: continue
            done.add(p); job[1] = p; ns = {"bpy": bpy, "__name__": "live"}
            with open(p) as f: exec(compile(f.read(), p, "exec"), ns)
            if "run" in ns: job[0] = ns["run"]()
            else: finish(p, "OK " + str(ns.get("result", "")))
            return 0.05
    except Exception: finish(job[1] or os.path.join(FOLDER, "link.py"), "FAILED\n" + traceback.format_exc())
    return 0.3
bpy.app.timers.register(tick, first_interval=1.0, persistent=True)
