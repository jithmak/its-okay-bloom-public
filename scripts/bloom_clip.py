"""Shots 04 to 07 in one piece: the first bloom. Petals unfold around the camera, the flower looks almost whole, one edge lets go, and everything is pulled in and held.
It ends on the exact first picture of the approved break: break_clip.py draws the last pictures itself.

  Blender -b --factory-startup -P scripts/bloom_clip.py -- --stills 0,4,9 --out DIR [--res 640] [--samples 12]
  ... --range 0,30        every frame (skips frames already on disk)      ... --check     is the join exact, does the camera hit a petal, is the heart in view
Clip second 0 = song second 37.5. No kicks here, so all is slow and smooth. All stands still from 65.6 (clip 28.1).
"""
import bpy, sys, os, math, time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B, video_test as VT, risk_tests as R, break_clip as BC, picture_story as PS

START, LEN = 37.5, 30.0; CUT5, CUT6, CUT7, STILL = 7.5, 15.0, 22.5, 28.1; GROWN = 4.5      # 45, 52.5, 60 and 65.6 in the song
CORE, AX, lerp, unit, sm = BC.CORE, BC.AX, BC.lerp, PS.unit, C.smoothstep
ease = lambda x: float(BC.ease(x))

def soft(x):
    """Like ease, with a longer, gentler landing."""
    x = np.clip(x, 0, 1); return x*x*x*(x*(6*x-15)+10)

def lens4(x):
    """The lens of shot 04. A little longer in the middle, where the flight passes the rim, so the dark outside stays out of the picture."""
    return 22 + 13*float(sm(0.30, 0.58, x))*(1-float(sm(0.74, 0.98, x)))

def find_looks(W, m=16):
    """Where to look on the flight of shot 04: petals in the whole picture at a pleasant distance, turning slowly, and ending on the heart as in the test."""
    grid = [(u, v) for u in np.linspace(-0.92, 0.92, 8) for v in np.linspace(-0.92, 0.92, 5)]; X = np.linspace(0, 1, m); k = np.arange(500)+0.5; z = 1-2*k/500; f = k*math.pi*(3-5**0.5); D_ = np.stack([np.sqrt(1-z*z)*np.cos(f), np.sqrt(1-z*z)*np.sin(f), z], 1); cost, back = None, []
    for i, x in enumerate(X):
        lens = 18/lens4(x); tree = R.tree(R.OPEN4(CUT5*x)); q = R.spline(W, x); score = np.full(500, 9.0); want = R.dir4(W, x)[1]
        for j, d in enumerate(D_):
            if d @ want < 0.0: continue
            r, u = BC.view(d); got = 0.0
            for a, b in grid: h = tree.ray_cast(Vector(q), Vector(unit(d + a*lens*r + b*lens*9/16*u)))[3]; got += 0 if h is None else 1.0 if 0.40 < h < 3.2 else 0.55
            score[j] = 9*(1-got/len(grid)) + 0.25*(1-d @ want)
        if i == m-1: score = 60*(1-D_ @ want)
        turn = 7*np.arccos(np.clip(D_ @ D_.T, -1, 1))**2      # a calm turn is worth more than a perfect view
        if cost is None: cost = score
        else: tot = cost[None] + turn; b = tot.argmin(1); back.append(b); cost = tot[np.arange(500), b] + score
    j = int(cost.argmin()); path = [j]
    for b in back[::-1]: j = int(b[j]); path.append(j)
    L = D_[path[::-1]]; L[-1] = R.dir4(W, 1.0)[1]
    for _ in range(3): L[1:-1] = unit(0.25*L[:-2] + 0.5*L[1:-1] + 0.25*L[2:])
    print("[bloom] camera directions found", flush=True); return L

def build():
    kept = []; plain = BC.build
    def keep(*a, **k): r = plain(*a, **k); kept.append(r); return r
    BC.build = keep                                          # the stage builds the break; keep hold of it, without changing that file
    try: s = PS.Stage()
    finally: BC.build = plain
    end_at, est = kept[0]; p = s.p; n = s.n; vs, vo, first, cnt, A, me = p["vs"], p["vo"], p["first"], p["cnt"][:, None], p["axes"], s.sm; g = np.random.default_rng(306)
    mean = lambda a: np.stack([np.add.reduceat(a[:, i], first) for i in range(3)], 1)/cnt
    # ---- 04: the tested flight between the petals, looking where petals fill the picture, so there is no black opening
    W = R.even4(np.load(os.path.join(C.ROOT, "video/shot04_path.npy")))
    file = os.path.join(C.ROOT, "video/shot04_look.npy"); looks = np.load(file) if os.path.exists(file) else find_looks(W); np.save(file, looks)
    def flight(t):
        x = t/CUT5; q = R.spline(W, x); d = unit(R.spline(looks, x)); return q, q+d, lens4(x), 0.9, lerp(0.8, float(np.linalg.norm(CORE-q)), ease(x))
    # ---- 04: a few outer petals at the lower left are still short, so the heart can be seen from between the petals
    cen, big, lay = p["cen"], p["big"], p["layer"]; NU, NV = B.NU, B.NV; ids = np.unique(big[lay > 0.5]); late = sorted(ids, key=lambda b: -float(s.loose[big == b].mean()))[:6]; at_ = {k: VT.read(B.G["flower"].data, k) for k in ("petal_u", "petal_v")}; full = R.pose(B.OPEN); short = []
    for j, b in enumerate(late):
        m = np.flatnonzero(big[vs] == b); q0 = int(vo[m[0]]//(NU*NV)); assert (vo[m]//(NU*NV) == q0).all(); i = slice(q0*NU*NV, (q0+1)*NU*NV); S = full[i].reshape(NU, NV, 3)
        short.append((m, i, at_["petal_u"][vo[m]]*2-1, at_["petal_v"][vo[m]], at_["petal_v"][i].reshape(NU, NV)[NU//2], np.linalg.norm(np.diff(S, axis=0), axis=2).sum(0), (0.14, 0.24, 0.32, 0.20, 0.38, 0.44)[j]))
    def surface(S, u, v):
        """Any point of a petal: u -1..1 across, v 0..1 from foot to tip."""
        k = math.pi/2*0.94; a = (np.arcsin(np.clip(u, -1, 1)*math.sin(k))/k + 1)/2*(NU-1); b = (1-(1-np.clip(v, 0, 1))**(1/1.7))*(NV-1); i, j = np.minimum(a.astype(int), NU-2), np.minimum(b.astype(int), NV-2); a, b = (a-i)[:, None], (b-j)[:, None]
        return (S[i, j]*(1-a) + S[i+1, j]*a)*(1-b) + (S[i, j+1]*(1-a) + S[i+1, j+1]*a)*b
    def unfinished(V, P, t):
        for m, i, u, v, vv, wd, g0 in short: k = lerp(g0, 1.0, ease(t/GROWN)); thin = np.clip(np.interp(v, vv, wd)*(0.30+0.70*k)/np.maximum(np.interp(v*k, vv, wd), 1e-6), 0, 1); P[m] = surface(V[i].reshape(NU, NV, 3), u*thin, v*k)
    # ---- 05: the edge that is not finished: the last small petals wait just off the lower left edge, almost joined
    # ---- 06 and 07: the same small petals let go one after the other, then all of them are pulled back and held
    shed = np.flatnonzero(s.loose > np.quantile(s.loose, 0.83)); a = np.zeros(n); a[shed] = g.random(len(shed))**1.2; lo = s.loose[shed]; rank = 1-(lo-lo.min())/np.ptp(lo); go, back = np.full(n, 99.0), np.full(n, 99.0); go[shed] = CUT6 - 1.5 + 6.5*np.clip(0.75*rank + 0.25*g.random(len(shed)), 0, 1); back[shed] = CUT7 + 0.2 + 1.5*g.random(len(shed)); home = np.minimum(back + g.uniform(2.6, 3.8, n), STILL-0.45)
    wait = np.zeros(n); wait[shed] = np.where(rank > 0.30, 0.30 + 0.42*g.random(len(shed)), 0)
    way = p["dirn"]*(0.20 + 1.0*a)[:, None] + unit(B.LOOSE_DIR)*(2.3*a*a)[:, None] + g.normal(size=(n, 3))*(0.26*a)[:, None]; axis = unit(g.normal(size=(n, 3))); tumble = g.uniform(0.3, 1.0, n)*g.choice([-1, 1], n)
    def far_out(t):
        """0 = in the flower, 1 = as far out as this petal gets. It leaves slowly and is pulled back faster."""
        if t < CUT6: return wait*(1-0.45*ease((t-CUT5)/(CUT6-CUT5)))*ease((t-4.4)/1.3)      # they come loose while the camera is close to the heart and does not see them
        k = np.clip((t-go)/5.0, 0, 1.3); k = k*k*(3-2*np.minimum(k, 1)); return np.where(go < 90, k*(1-soft((t-back)/np.maximum(home-back, 0.1))), 0)
    end_cam = BC.camera_at(-0.5)
    def camera_at(t):
        if t < CUT5: return flight(t)
        if t < CUT6: x = ease((t-CUT5+1)/(CUT6-CUT5+2)); return PS.frame_cam(lerp(np.array([-0.10, -1, 0.10]), np.array([0.34, -1, 0.24]), x), lerp(9.6, 10.3, x), 36, (0.05, -0.16), 0.45)      # 05: wide, slow turn. Nearer than shot 21
        if t < CUT7: x = ease((t-CUT6+1)/(CUT7-CUT6+2)); return PS.frame_cam(lerp(np.array([0.10, -1, -0.20]), np.array([0.40, -1, -0.12]), x), lerp(9.7, 10.5, x), 36, (0.17, -0.15), 0.45)      # 06: low, moving, with room on the side where petals leave
        x = ease((t-CUT7+0.8)/(STILL-CUT7+0.8)); cp, look = np.array(end_cam[0]), np.array(end_cam[1]); return look + (cp-look)*lerp(1.28, 1.0, x), look, end_cam[2], end_cam[3]      # 07: approach, and stop with the music
    st = {}
    def at(t):
        if t >= STILL: end_at(max(0.0, t-LEN+BC.HOLD)); st.update(est); st.update(vs=vs, F=p["F"]); return
        cam = camera_at(t); cp = cam[0]; o = lerp(R.OPEN4(min(t, CUT5)), lerp(0.655, 0.70, ease((t-CUT5)/7.5)), ease((t-3.0)/6.0)) if t < CUT6 else lerp(0.69, 0.735, ease((t-CUT6)/7.5)) if t < CUT7 else lerp(0.745, B.OPEN, ease((t-CUT7)/(STILL-CUT7)))
        V = R.pose(o); P = V[vo]; gone = np.zeros(len(vs), bool)
        if t < GROWN: unfinished(V, P, t)
        if t > 4.4:
            k = far_out(t); m = (k > 1e-6)[vs]; j = vs[m]; c = mean(P); X = c + way*k[:, None]; own = np.einsum("nij,nj->ni", A[j], P[m]-c[j]); w = 1-sm(0.01, 0.15, k); size = 0.85*np.clip(np.linalg.norm(X-cp, axis=1)/BC.NEAR, 0.12, 1); L = lerp(s.loc[m]*size[j][:, None], own, w[j][:, None])
            P[m] = X[j] + spin(np.einsum("ni,nij->nj", L, A[j]), axis[j], (tumble*k)[j])
        me.vertices.foreach_set("co", P.astype(np.float32).ravel()); me.attributes["gone"].data.foreach_set("value", gone.astype(np.float32)); me.update()
        cm = p["cam"]; cm.data.lens = float(cam[2]); cm.data.dof.aperture_fstop = float(cam[3]); R.aim(cm, cp, cam[1], cam[4] if len(cam) > 4 else float(np.linalg.norm(CORE-cp)))
        # light: soft inside, broad and white for the bloom, bluer and darker while the edge lets go, back to full for the drop
        if t < CUT6: x = ease(t/CUT5); k = ease(t/5.0); heart, calm, lamp, glow = lerp(lerp(0.55, 0.85, x), 0.95, k), lerp(lerp(0.22, 0.10, x), 0.0, k), lerp(lerp(40, 34, x), 13, k), lerp(0.62, 0.35, k)
        elif t < CUT7: heart, calm, lamp, glow = 1.0, lerp(0.06, 0.32, ease((t-CUT6)/7.5)), 14, 0.35
        else: x = ease((t-CUT7)/(STILL-CUT7)); heart, calm, lamp, glow = 1.0, lerp(0.32, 0.0, x), lerp(14, 20, x), 0.35
        p["heart"](heart); shut = ease((1-heart)/0.8)
        for nm, e in p["base"].items(): bpy.data.lights[nm].energy = e*math.exp(lerp(0, math.log(p["final"][nm]), calm))
        bpy.data.lights["Warm heart"].energy = lamp; bpy.data.objects["Warm heart"].location = lerp(np.array(R.HEART), B.BASE + AX*0.42, shut).tolist(); p["glow"].default_value = glow
        st.update(P=P, gone=gone, vs=vs, F=p["F"], heart=bpy.data.objects["Small heart"], cp=cp, away=int((far_out(t) > 0.02).sum()) if t >= CUT5 else 0)
    st["camera_at"] = camera_at; return at, st

def spin(Q, k, a):
    ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]; return Q*ca + np.cross(k, Q)*sa + k*((Q*k).sum(1))[:, None]*(1-ca)

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    at, st = build(); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = R.FPS; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6)
    if "--check" in av:
        def state():
            c = sc.camera; h = D["Small heart"].data; a = np.empty(len(h.vertices)*3, np.float32); h.vertices.foreach_get("co", a); return st["P"].copy(), np.asarray(st["gone"], bool).copy(), a, np.array([*c.location, c.data.lens, c.data.dof.aperture_fstop]), {l.name: l.energy for l in bpy.data.lights}
        at(STILL-1e-3); a = state(); at(STILL); b = state()
        print(f"[check] join to the break: petals move {np.linalg.norm(a[0]-b[0], axis=1).max():.4f}, shown differently {int((a[1] != b[1]).sum())}, heart {np.abs(a[2]-b[2]).max():.4f}, camera {np.abs(a[3]-b[3]).max():.4f}, lights {max(abs(a[4][k]-b[4][k]) for k in a[4]):.4f}", flush=True)
        for t in np.arange(0, CUT5, 0.5): at(t); near = BVHTree.FromPolygons(st["P"].tolist(), st["F"].tolist()).find_nearest(Vector(st["cp"]))[3]; print(f"[check] {t:5.2f}s nearest petal to the camera {near:.2f}", flush=True)
        for t in np.arange(CUT5, LEN, 1.5): at(t); print(f"[check] {t:5.2f}s heart seen {BC.seen(st)*100:3.0f}%  petals away {st['away']}", flush=True)
        sys.exit()
    out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True)
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*R.FPS), round(b*R.FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*R.FPS) for x in get("--stills", "0").split(",")]
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        if b < 0.002: os.remove(sc.render.filepath); print("[risk] BLACK FRAME dropped", f, flush=True); os._exit(3)
        print(f"[bloom] frame {f} {time.time()-t0:.1f}s light {b:.4f}", flush=True)
