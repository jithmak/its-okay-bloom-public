"""Shots 22 to 24 in one piece: the warm ending. Peach light travels from the heart out to every petal, the camera draws back and comes to rest, the flower softens. The title fades in on top (scripts/title.py).
The start is not copied by hand: drop2_clip.py is built first, and this goes on from its very last moment.

  Blender -b --factory-startup -P scripts/warm_clip.py -- --stills 0,4,9 --out DIR [--res 640] [--samples 12]
  ... --range 0,26.25     every frame (skips frames already on disk)      ... --check     is the join exact, is the heart in view
Clip second 0 = song second 161.25. Kicks play until 175.3 (clip 14): the light takes a small step on each one, the heart itself stays calm.
"""
import bpy, sys, os, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B, video_test as VT, risk_tests as R, break_clip as BC, picture_story as PS, kicks as KD, drop2_clip as D2

START, LEN = 161.25, 26.25; CUT23, REST, TITLE = 7.5, 16.5, 18.0      # 168.75, 177.75 and 179.25 in the song. The sound is gone by 177.5, so the title does not wait longer
CORE, AX, lerp, unit = BC.CORE, BC.AX, BC.lerp, PS.unit; ease = lambda x: float(BC.ease(x))
HITS = [(t-START, k) for t, k in KD.kicks(START-1.5, START+15)]; GRID = np.arange(0, LEN+1, 0.01); _s = KD.swell(GRID, HITS); _r = 0.55 + 0.45*_s/max(_s[:1400].mean(), 1e-6)*(GRID < 14) + 0.45*(GRID >= 14); CLOCK = np.cumsum(_r)*0.01      # the light's own clock: a little faster on each kick
clock = lambda t: float(np.interp(t, GRID, CLOCK))

def camera_at(t):
    if t < CUT23: return D2.near_heart(t)      # 22: stays near the heart and slides along the petals with the light; the pull back is kept for 23. Shot 21 glides in to its first picture
    x = ease((t-CUT23+1.2)/(REST-CUT23+1.2)); return PS.frame_cam(lerp(np.array([0.46, -1, 0.20]), np.array([0.26, -1, 0.27]), x), lerp(6.8, 13.4, x), 40, (lerp(-0.10, -0.076, x), lerp(-0.10, -0.003, x)), 0.5)      # 23 and 24 are one take: a slow pull back that comes to rest, with dark room left and right for IT'S and OKAY

def keep_warm(mesh, W, much=0.30):
    """After the light has passed, the petals stay peach instead of going back to violet. The outer ones a little more, because the blue light falls there."""
    m = mesh.materials[0]; t = B.Tree(m.node_tree, "sh"); a = B.shader_attr(t, "arrive"); k = t.m("MULTIPLY", t.m("ADD", much, t.m("MULTIPLY", t.step(0.55, 1.05, a), 0.28)), t.step(0.20, 0.95, t.m("SUBTRACT", W, a)))
    for n in [x for x in m.node_tree.nodes if x.type in ("BSDF_PRINCIPLED", "BSDF_TRANSLUCENT")]: i = n.inputs[0]; t.put(i, t.mix(k, i.links[0].from_socket, B.lin("#FFB48A")))

def build():
    kept = []; Plain = PS.Stage                              # Drop 2 makes its own stage; keep hold of it, without changing that file
    class Keep(Plain):
        def __init__(s): super().__init__(); kept.append(s)
    PS.Stage = Keep
    try: end_at, est = D2.build()
    finally: PS.Stage = Plain
    end_at(D2.HOLD+D2.END); s = kept[0]; p = s.p; vs, vo, me = p["vs"], p["vo"], s.sm; P0 = est["P"].copy(); gone0 = est["gone"].copy(); lights0 = {l.name: l.energy for l in bpy.data.lights}; glow0 = p["glow"].default_value; o0 = D2.openness(D2.END); st = {}; keep_warm(me, s.W)
    def at(t):
        cam = camera_at(t); cp = np.asarray(cam[0], float); beat = float(KD.swell(t, HITS)); rest = ease((t-CUT23-6)/(22.5-CUT23-5)); o = lerp(o0, 0.57, rest) - lerp(0.022, 0.010, ease(t/6))*beat
        P = R.pose(o)[vo]; me.vertices.foreach_set("co", P.astype(np.float32).ravel()); me.attributes["gone"].data.foreach_set("value", gone0.astype(np.float32)); me.attributes["dim"].data.foreach_set("value", np.zeros(len(vs), np.float32)); me.update()
        cm = p["cam"]; cm.data.lens = float(cam[2]); cm.data.dof.aperture_fstop = float(cam[3]); R.aim(cm, cp, cam[1], float(np.linalg.norm(CORE-cp)))
        # the warmth: out of the heart, over the petals, to the outer edges just before the kicks end
        u = clock(t)/clock(14.0); s.W.default_value = lerp(-0.10, 1.75, min(u, 1.0)) if t > 0 else -1.0
        ho = lerp(1.0, 0.82, rest); p["heart"](ho); shut = ease((1-ho)/0.8); low = ease(t/5.5); soft = ease((t-13)/9); leave = ease((t-24.2)/2.2)      # at the very end the moonlight sinks a little and the heart is what stays bright
        for nm, e in p["base"].items(): bpy.data.lights[nm].energy = e*lerp(1.08, 0.80, low)*lerp(1, 0.72, leave)*(1 + (0.14*beat*(1-low) if nm == "Rim" else 0))*math.exp(lerp(0, math.log(p["final"][nm]), 0.22*soft))
        l = bpy.data.lights["Warm heart"]; l.energy = lerp(lights0["Warm heart"], 9, low) + 6*soft; bpy.data.objects["Warm heart"].location = lerp(np.array(R.HEART), B.BASE + AX*0.42, shut).tolist(); p["glow"].default_value = lerp(glow0, 0.46, low)
        st.update(P=P, gone=gone0, vs=vs, F=p["F"], heart=bpy.data.objects["Small heart"], cp=cp, warm=s.W.default_value, o=o)
    st.update(P0=P0, lights0=lights0, end_at=end_at); return at, st

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    at, st = build(); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = R.FPS; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6)
    if "--check" in av:
        def heart(): h = D["Small heart"].data; a = np.empty(len(h.vertices)*3, np.float32); h.vertices.foreach_get("co", a); return a
        st["end_at"](D2.HOLD+D2.END); h0 = heart(); at(0.0); print(f"[check] join to shot 21: petals move {np.linalg.norm(st['P']-st['P0'], axis=1).max():.4f}, heart {np.abs(heart()-h0).max():.4f}, lights {max(abs(st['lights0'][l.name]-l.energy) for l in bpy.data.lights):.4f}, petals missing {int(st['gone'].sum())}, kicks {len(HITS)}", flush=True)
        for t in np.arange(0, LEN, 1.875): at(t); print(f"[check] {t:5.2f}s heart seen {BC.seen(st)*100:3.0f}%  warmth {st['warm']:.2f}  open {st['o']:.3f}", flush=True)
        sys.exit()
    out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True)
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*R.FPS), round(b*R.FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*R.FPS) for x in get("--stills", "0").split(",")]
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        if b < 0.002: os.remove(sc.render.filepath); print("[risk] BLACK FRAME dropped", f, flush=True); os._exit(3)
        print(f"[warm] frame {f} {time.time()-t0:.1f}s light {b:.4f}", flush=True)
