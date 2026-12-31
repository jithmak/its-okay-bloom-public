"""For the 1:1 poster only (scripts/poster_shot.py ... colours). The artist keeps the peach ending in the 16:9 video.
The ending (warm_clip.py) with the colours of the 1:1 poster. The peach light still travels out of the heart, but behind it the petals turn pink (upper left and centre), lilac (right), blue (lower left) and teal (lower right) instead of peach.
warm_clip.py itself is not changed.   Blender -b --factory-startup -P scripts/warm_poster_colours.py -- OUTDIR strength seconds,seconds,... [width] [samples]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np, bloom_scene as B, risk_tests as R, video_test as VT, warm_clip as WC
PINK, LILAC, BLUE, TEAL = "#FF8DB2", "#BDB0FF", "#4C78F2", "#74C6D6"; RADIUS = 1.75; STRENGTH = 0.8
view = -np.array([0.26, -1, 0.27]); view = view/np.linalg.norm(view); RIGHT = np.cross(view, [0, 0, 1]); RIGHT = RIGHT/np.linalg.norm(RIGHT); UP = np.cross(RIGHT, view)      # left, right, up and down as the last picture sees them
def colours(mesh, W, much=None):
    m = mesh.materials[0]; t = B.Tree(m.node_tree, "sh"); a = B.shader_attr(t, "arrive"); pos = t.n("ShaderNodeNewGeometry").outputs["Position"]
    def along(d): n = t.n("ShaderNodeVectorMath", operation="DOT_PRODUCT"); t.put(n.inputs[0], pos); n.inputs[1].default_value = tuple(float(v) for v in d/RADIUS); return t.m("SUBTRACT", n.outputs["Value"], float(np.dot(d, WC.CORE)/RADIUS))
    x, y = along(RIGHT), along(UP); col = t.mix(t.step(-0.15, 0.75, t.m("SUBTRACT", x, t.m("MULTIPLY", y, 0.45))), B.lin(PINK), B.lin(LILAC)); low = t.step(0.02, 0.50, t.m("SUBTRACT", t.m("MULTIPLY", y, -1.0), t.m("MULTIPLY", x, 0.35))); col = t.mix(low, col, t.mix(t.step(-0.15, 0.55, x), B.lin(BLUE), B.lin(TEAL)))
    k = t.m("MULTIPLY", STRENGTH, t.step(0.20, 0.95, t.m("SUBTRACT", W, a)))
    for n in [q for q in m.node_tree.nodes if q.type in ("BSDF_PRINCIPLED", "BSDF_TRANSLUCENT")]: i = n.inputs[0]; t.put(i, t.mix(k, i.links[0].from_socket, col))
WC.keep_warm = colours
if __name__ == "__main__" and "--" in sys.argv:
    v = sys.argv[sys.argv.index("--")+1:]; STRENGTH = float(v[1]); at, st = WC.build(); VT.look(int((v[3:] or [960])[0]), int((v[4:] or [24])[0])); sc = bpy.context.scene; sc.render.fps = R.FPS
    for n in ("Torn petals", "Small heart"): bpy.data.objects[n].pass_index = 1
    B.slider("Grain", 0.6); os.makedirs(v[0], exist_ok=True)
    for s in v[2].split(","):
        f = round(float(s)*R.FPS); sc.frame_set(f); at(f/R.FPS); P = st["P"]-WC.CORE
        if s == v[2].split(",")[0]: print("[colour] flower reaches: left/right", np.percentile(P@RIGHT, [1, 99]).round(2), "down/up", np.percentile(P@UP, [1, 99]).round(2), flush=True)
        sc.render.filepath = os.path.join(v[0], f"f{f:04d}.png"); bpy.ops.render.render(write_still=True); print("[colour] saved", f, flush=True)
