"""The warm flower of the ending as a square picture, for a 1:1 poster.   Blender -b --factory-startup -P scripts/poster_shot.py -- OUT.png [size] [samples] [lens] [heart x] [heart y] [colours]
The word "colours" at the end gives the petals the pink, lilac, blue and teal of poster P2 (scripts/warm_poster_colours.py) instead of peach."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np, bloom_scene as B, picture_story as PS, risk_tests as R, video_test as VT, warm_clip as WC
a = sys.argv[sys.argv.index("--")+1:]; size, samples, lens, x, y = (float(v) for v in a[1:6]); old = WC.camera_at
if "colours" in a: import warm_poster_colours as PC; PC.STRENGTH = 0.85      # importing it swaps the petal colours
def square(t): c = PS.frame_cam([0.26, -1, 0.27], 13.4, lens, (x, y*16/9), 1.8 if "colours" in a else 0.5); return c
WC.camera_at = square; at, _ = WC.build(); VT.look(int(size), int(samples)); sc = bpy.context.scene; sc.render.resolution_y = int(size)
for n in ("Torn petals", "Small heart"): bpy.data.objects[n].pass_index = 1
B.slider("Grain", 0.6); sc.view_settings.exposure += 0.38 if "colours" in a else 0      # brighter, and sharper to the petal edges
sc.frame_set(520); at(21.7); sc.render.filepath = os.path.abspath(a[0]); bpy.ops.render.render(write_still=True); print("[poster] saved", a[0], flush=True)
