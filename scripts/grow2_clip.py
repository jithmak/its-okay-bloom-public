"""Shots 01 to 03 again, as one take without cuts, and with petals that behave like petals (the artist's wish of 26 December).
The petal that flies in IS the petal of the flower: 22 fly home, a few only drift past. On the way: weight, a wind with gusts, air that brakes the broad side more than the edge, so a petal rocks, glides and turns.
Near home the flower draws it in: it slows down, its foot touches first, the blade follows, bends a little too far and settles, and then it grows with the flower.
grow_clip.py is built first and stays as it is; the last picture is the same one, so shot 04 still joins.

  Blender -b --factory-startup -P scripts/grow2_clip.py -- --range 19.5,25.5 --out DIR [--res 640] [--samples 12]      ... --stills 20,22      ... --check
"""
import bpy, sys, os, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bloom_scene as B, video_test as VT, risk_tests as R, break_clip as BC, picture_story as PS, grow_clip as G
LEN = G.LEN; CORE, AX, SIDE, lerp, unit, sm, ease = G.CORE, G.AX, G.SIDE, G.lerp, G.unit, G.sm, G.ease; NU, NV = B.NU, B.NV; DT = 1/120; GATE = 1.7
LAND = [9.6, 11.8, 14.0, 16.0, 18.0,  19.9, 21.3, 22.7, 24.0, 25.2,  26.3, 27.3, 28.2, 29.0, 29.8, 30.5,  31.1, 31.7, 32.2, 32.7, 33.1, 33.5]      # one after the other, so the eye can follow each
AGAIN = {4: 132, 11: 30, 14: 7, 20: 12}      # petal: dice, found with --search
LEAN, REST, SOFT, STIFF = math.radians(56), math.radians(20), 0.70, 4.4      # how far the blade stands off when the foot touches, and the spring that lays it down

# ---- one camera move from the bud to the open flower: seconds, direction, distance, lens, place of the heart
_K = [(-2, SIDE, 4.9, 60, 0, -0.02), (5.0, SIDE, 4.95, 60, 0, -0.02), (11.0, SIDE + [-0.10, 0, 0.0], 7.0, 55, 0, -0.10), (18.5, SIDE + [0.26, 0, 0.10], 7.2, 53, 0, -0.18), (23.0, unit(SIDE*0.45 + unit(np.array([0.62, -1, 0.48]))*0.55), 8.1, 49, 0, -0.12), (28.5, unit(np.array([0.54, -1, 0.48])), 9.0, 46, 0, -0.10), (LEN+3, unit(np.array([0.32, -1, 0.435])), 8.55, 46, 0, -0.205)]
def _path():
    T = np.array([k[0] for k in _K], float); Y = np.array([np.r_[unit(np.asarray(k[1], float)), k[2:]] for k in _K]); h = np.diff(T)[:, None]; d = np.diff(Y, axis=0)/h; m = np.zeros_like(Y)      # smooth curve through the keys that never swings past one
    a, b = d[:-1], d[1:]; w1, w2 = 2*h[1:]+h[:-1], h[1:]+2*h[:-1]; ok = a*b > 0; m[1:-1][ok] = ((w1+w2)/(w1/np.where(ok, a, 1) + w2/np.where(ok, b, 1)))[ok]
    t = np.arange(-2, LEN+3, 1/48); i = np.clip(np.searchsorted(T, t, "right")-1, 0, len(h)-1); s = ((t-T[i])/h[i, 0])[:, None]; H = h[i]; y = (1+2*s)*(1-s)**2*Y[i] + s*(1-s)**2*H*m[i] + s*s*(3-2*s)*Y[i+1] + s*s*(s-1)*H*m[i+1]
    g = np.exp(-0.5*(np.arange(-72, 73)/30)**2); g /= g.sum(); return t, np.stack([np.convolve(np.pad(c, 72, mode="edge"), g, "valid") for c in y.T], 1)
_T, _Y = _path()
def camera_at(t): y = [float(np.interp(t, _T, c)) for c in _Y.T]; return PS.frame_cam(y[:3], y[3], y[4], (y[5], y[6]), 0.8)

# ---- small helpers for turning
def turn(axis, a):
    """Matrix for a turn round axis by angle a."""
    x, y, z = axis; K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + math.sin(a)*K + (1-math.cos(a))*K@K
def homeward(QQ, C_, w):
    """Turns a flying petal bit by bit into its last turn C_. The way round is chosen once and kept, so it can never flip over to the other side."""
    out, old = QQ.copy(), None
    for j in np.flatnonzero(w > 0):
        D = QQ[j].T @ C_; a = math.acos(np.clip((np.trace(D)-1)/2, -1, 1)); v = np.array([D[2, 1]-D[1, 2], D[0, 2]-D[2, 0], D[1, 0]-D[0, 1]]); n = np.linalg.norm(v); v = v/n if n > 1e-6 else (old/np.linalg.norm(old) if old is not None and np.linalg.norm(old) > 1e-6 else np.array([1.0, 0, 0]))
        r = a*v
        if old is not None: r = min((r, (a-2*math.pi)*v, (a+2*math.pi)*v), key=lambda q: np.linalg.norm(q-old))
        old = r; m = np.linalg.norm(r); out[j] = QQ[j] @ turn(r/m, m*w[j]) if m > 1e-9 else QQ[j]
    return out
def spring(x):
    """1 at the touch, 0 at rest, once a little below 0 in between."""
    x = np.maximum(x, 0); w = STIFF*math.sqrt(1-SOFT**2); return np.exp(-SOFT*STIFF*x)*(np.cos(w*x) + SOFT*STIFF/w*np.sin(w*x))

_C = np.array([camera_at(t)[0] for t in np.arange(0, LEN+1, 0.1)]); eye = lambda t: _C[min(max(int(t*10), 0), len(_C)-1)]

def outside(t, a, deep, room=0.75):
    """A place just outside the picture at time t: a = direction on the picture, deep = how far in front of (+) or behind (-) the flower, room = free space to the edge."""
    c, look, lens = camera_at(t)[:3]; v = unit(look-c); e1, e2 = BC.view(v); z = float((CORE-c) @ v) - deep; w, h = 18/lens*z + room, 18/lens*z*9/16 + room; k = 1/max(abs(math.cos(a))/w, abs(math.sin(a))/h); return c + v*z + e1*k*math.cos(a) + e2*k*math.sin(a)
def seen_at(x, t, size):
    """How far a petal of this size reaches into the picture at time t. Below 0 = outside."""
    c, look, lens = camera_at(t)[:3]; v = unit(look-c); e1, e2 = BC.view(v); z = float((x-c) @ v); return -9.0 if z < 0.05 else min(18/lens*z + size - abs(float((x-c) @ e1)), 18/lens*z*9/16 + size - abs(float((x-c) @ e2)))

def hides(X, t0, land):
    """Seconds that the middle of a flying petal hangs in front of the flower, the last second before the touch left out."""
    n = 0
    for j in range(0, len(X)-120, 6):
        c = np.asarray(camera_at(t0+j*DT)[0]); ray = CORE + AX*0.35 - c; z = float((X[j]-c) @ ray/(ray @ ray)); n += z < 1 and np.linalg.norm(X[j]-c-z*ray)/max(z, 0.1) < 0.95
    return n*6*DT

class Wind:
    """A soft wind: a slow stream and gusts that change every one to two seconds, different from place to place."""
    def __init__(s, g): s.k = unit(g.normal(size=(9, 3)))*g.uniform(0.5, 1.3, 9)[:, None]; s.d = unit(np.cross(s.k, g.normal(size=(9, 3)))); s.w = 2*math.pi/g.uniform(2.2, 6.0, 9); s.p = g.uniform(0, 6.28, 9); s.a = g.uniform(0.08, 0.17, 9)
    def __call__(s, x, t): return (s.a*np.sin(s.k @ x + s.w*t + s.p)) @ s.d
def fly(x, Q, t0, t1, wind, g, stream, home=None, others=()):
    """One petal in the air. x: middle of the petal, Q: its turn (columns: foot to tip, across, face). home: (place, speed at the touch). Gives place, turn and bend for every step."""
    n = int(round((t1-t0)/DT)); X, QQ, BB = np.zeros((n+1, 3)), np.zeros((n+1, 3, 3)), np.zeros(n+1); v = stream(x)*0.8; om = g.normal(size=3)*0.35; ph = g.uniform(0, 6.28, 6); fr = g.uniform(0.7, 1.9, 6); heavy = g.uniform(0.85, 1.2); bend = 0.0
    for j in range(n+1):
        t = t0 + j*DT; left = t1-t; X[j], QQ[j], BB[j] = x, Q, bend; face = Q[:, 2]; air = v - wind(x, t) - stream(x); through = float(air @ face); flat = air - through*face
        acc = np.array([0, 0, -0.62*heavy]) - (2.6*abs(through)+0.35)*through*face - (0.22*np.linalg.norm(flat)+0.10)*flat      # weight; the broad side brakes much more than the edge, so it glides sideways
        if home is not None and left > DT/2:
            # first to a gate outside its own place on the flower, then straight in from there, foot first
            s = float(1-sm(2.6, 5.2, left)); gate = left > GATE; to, sp, T_ = (home[2], home[3], left-GATE) if gate else (home[0], home[1], left); T_ = max(T_, 0.12); pull = 6*(to-x-v*T_)/T_**2 - 2*(sp-v)/T_; m = np.linalg.norm(pull); pull *= min(1, 3.0/max(m, 1e-6)) if left > 0.5 else 1; acc = acc*(1-s) + pull*s
            free_ = float(sm(GATE, GATE+0.9, left)); q = x-CORE; r = np.linalg.norm(q); acc = acc + 4.0*max(0, 1.75-r)*q/max(r, 1e-6)*free_      # goes round the flower, never through it
            cp = eye(t); ray = CORE-cp; z = float((x-cp) @ ray/(ray @ ray)); o = x-cp-z*ray; m = np.linalg.norm(o); acc = acc + 5.0*max(0, 1.25-m)*(1-float(sm(0.85, 1.1, z)))*o/max(m, 1e-6)*free_      # leaves the view of the heart free
        for a0, W in others:                                # keeps a little distance from the petals that fly at the same moment
            i = int((t-a0)/DT)
            if 0 <= i < len(W): q = x-W[i]; r = np.linalg.norm(q); acc = acc + 3.0*max(0, 1.05-r)*q/max(r, 1e-6)*float(sm(0.6, 1.8, left))
        gust = np.array([math.sin(fr[i]*t*2+ph[i]) + 0.6*math.sin(fr[i+3]*t*3.1+ph[i+3]) for i in range(3)]); om = om + DT*(3.4*np.cross(face, air)*through + 0.95*gust - 1.05*om)      # the air turns the broad side towards the stream, gusts rock it
        v = v + DT*acc; x = x + DT*v; a = np.linalg.norm(om); Q = turn(om/a, a*DT) @ Q if a > 1e-9 else Q; bend += DT*5*(float(np.clip(-0.55*through, -0.38, 0.38))-bend)
    U, _, Vt = np.linalg.svd(QQ); return X, U @ Vt, BB

def build():
    old, st0 = G.build(); box = dict(zip(old.__code__.co_freevars, [c.cell_contents for c in old.__closure__])); p, me, vs, vo, fm, grown, tip_ = (box[k] for k in ("p", "me", "vs", "vo", "fm", "grown", "tip_")); lights0, end_at = st0["lights0"], st0["end_at"]; g = np.random.default_rng(226); st = {}
    from drop2_clip import quiet as shading; shading(me)
    open_ = lambda t: lerp(lerp(0.02, 0.15, ease((t-10)/14)), R.OPEN4(0.0), ease((t-21)/(LEN-21))*0.5 + 0.5*float(np.clip((t-21)/(LEN-21), 0, 1))**1.5)
    for q, land in zip(grown, LAND): q["land"] = land; ln = np.linalg.norm(R.pose(0.12)[q["i"]].reshape(NU, NV, 3)[NU//2, -1]-CORE); q["k0"] = min(g.uniform(0.74, 0.92)/{0: 1.42, 1: 2.08, 2: 2.65, 3: 2.85}[min(3, int(round(float(p["layer"][vs[q["m"][0]]])*4))-1)], q["end"]*0.92); q["grow"] = min(7.0, LEN-0.6-land)
    size_at = lambda q, t: lerp(q["k0"], q["end"], ease((t-q["land"]-0.5)/q["grow"]))
    def home(q, V, k):
        """The petal in its place on the flower, k = how much of it has grown; its foot; and its frame: foot to tip, across, outward face."""
        thin = np.clip(np.interp(q["v"], q["vv"], q["wd"])*(0.30+0.70*k)/np.maximum(np.interp(q["v"]*k, q["vv"], q["wd"]), 1e-6), 0, 1) if k < 0.99999 or q["cut"] else 1.0; S = V[q["i"]].reshape(NU, NV, 3); P = G.surface(S, q["u"]*thin, q["v"]*k) if k < 0.99999 or q["cut"] else V[vo[q["m"]]]
        f = S[:, 0].mean(0); j = max(3, int((1-(1-k)**(1/1.7))*(NV-1))); mid = S[NU//2, j]; a = unit(mid-f); w = S[-1, j]-S[0, j]; w = unit(w-(w @ a)*a); n = np.cross(a, w); out = S[NU//2, j//2+1]-CORE; out = out-(out @ AX)*AX
        if n @ out < 0: w, n = -w, -n
        return P, f, np.stack([a, w, n], 1)
    # ---- fly every petal once, before any picture is drawn
    wind = Wind(g); e1, e2 = BC.view(-SIDE); half = lambda q: 0.5*q["len"]; others = []
    def journey(c, q, g, others):
        """Flies petal c home once, with the dice g."""
        P, f, H = home(q, R.pose(open_(q["land"])), q["k0"]); q["len"] = float(((P-f) @ H[:, 0]).max()); Q1 = H @ turn(np.array([0, 1.0, 0]), -LEAN); mid1 = f + Q1[:, 0]*half(q); side = H[:, 2]; s1, s2 = side @ e1, side @ e2
        a = math.atan2(s2*0.7+0.75, s1 + 0.35*(-1)**c) + g.uniform(-0.45, 0.45); dur = g.uniform(6.4, 7.4); t0 = q["land"]-dur; x0 = outside(t0, a, g.uniform(-1.0, 0.5))
        stream = lambda x: 0.24*unit(CORE + 0.25*side - x)*float(sm(0.8, 2.2, np.linalg.norm(x-CORE))) + np.array([0.07, 0, 0.10]); X, QQ, BB = fly(x0, np.linalg.qr(g.normal(size=(3, 3)))[0]*[1, 1, 1], t0, q["land"], wind, g, stream, (mid1, unit(-side*0.8 + H[:, 0]*0.35)*0.22, mid1 + side*0.95 - AX*0.30, -unit(side*0.95 - AX*0.30)*0.55), others)
        if np.linalg.det(QQ[0]) < 0: QQ = QQ*np.array([1, 1, -1.0])
        left = q["land"]-(t0+np.arange(len(X))*DT); miss = float(np.linalg.norm(X[-1]-mid1)); X = X + (mid1-X[-1])*(1-sm(0, 0.8, left))[:, None]; w = 1-sm(0.12, 2.9, left)
        return dict(t0=t0, miss=miss, X_=X, X=X, Q=homeward(QQ, Q1, w), B=BB*sm(0.0, 0.6, left))
    for c, q in enumerate(grown): q.update(journey(c, q, g, others)); others.append((q["t0"], q["X_"]))
    # ---- a few that only pass by. They use the old flying mesh, now filled with whole petals
    drift = []; donors = [grown[i] for i in (1, 3, 0, 4, 2)]; V0 = R.pose(0.10); co, fc, at_v = [], [], []; of = vs[p["F"][:, 0]]; back = np.full(len(vs), -1); start = 0
    for c, (q, when) in enumerate(zip(donors, (1.0, 8.5, 15.0, 21.5, 27.0))):
        P, f, H = home(q, V0, 0.62); back[:] = -1; back[q["m"]] = np.arange(len(q["m"])); F = p["F"][(back[p["F"]] >= 0).all(1)]; fc.append(back[F]+start); co.append((P-f) @ H - [0.45, 0, 0]); at_v.append(q["m"]); left_ = (-1)**c; x0 = outside(when, (math.pi if left_ > 0 else 0) + left_*g.uniform(-0.45, -0.15), -g.uniform(0.6, 2.2)); stream = lambda x, l=left_: e1*0.62*l + np.array([0, 0, 0.12])
        X, QQ, BB = fly(x0, np.linalg.qr(g.normal(size=(3, 3)))[0], when, when+20, wind, g, stream, None, others); QQ = QQ*np.array([1, 1, np.sign(np.linalg.det(QQ[0]))]); drift.append(dict(a=start, b=start+len(q["m"]), t0=when, X=X, Q=QQ, B=BB, L=co[-1], v=q["v"], size=g.uniform(0.62, 0.78))); start += len(q["m"])
    # ---- some petals had to hurry to be home in time. Only these fly again, with other dice, so all others keep the flight the artist approved
    for c, seed in AGAIN.items(): grown[c].update(journey(c, grown[c], np.random.default_rng(seed), [(q["t0"], q["X_"]) for i, q in enumerate(grown) if i != c] + [(d["t0"], d["X"]) for d in drift]))
    st["journey"] = lambda c, seed: journey(c, grown[c], np.random.default_rng(seed), [(q["t0"], q["X_"]) for i, q in enumerate(grown) if i != c] + [(d["t0"], d["X"]) for d in drift])
    mat = fm.materials[0]; fm.clear_geometry(); fm.from_pydata(np.concatenate(co).tolist(), [], np.concatenate(fc).tolist()); fm.polygons.foreach_set("use_smooth", [True]*len(fm.polygons)); src = np.concatenate(at_v)
    if not fm.materials: fm.materials.append(mat)
    for k in ("petal_u", "petal_v", "petal_id", "rim", "layer", "tint"): B.attr(fm, k, VT.read(me, k)[src])
    B.attr(fm, "arrive", np.full(len(src), 9.0)); B.attr(fm, "soft", np.ones(len(src))); lamps = [(np.array(bpy.data.objects[k].location), k) for k in ("Key", "Rim", "Top")]
    def bent(L, v, lean, curl):
        """Turns each part of the petal round its foot: lean may differ from foot to tip, curl grows towards the tip."""
        a = lean + curl*v*v; c, s = np.cos(a), np.sin(a); return np.stack([L[:, 0]*c - L[:, 2]*s, L[:, 1], L[:, 0]*s + L[:, 2]*c], 1)
    got = lambda Q: sum(bpy.data.lights[k].energy/max(float(((Q-l)**2).sum()), 0.05) for l, k in lamps); shade = lambda x: float(np.clip((0.95*got(CORE)/got(x))**1.3, 0.04, 1))
    def passing(t):
        """The petals that only drift past."""
        Y = np.tile(CORE, (len(src), 1)); soft = np.ones(len(src), np.float32)
        for d in drift:
            if d["t0"] <= t < d["t0"]+19.9: j = int(round((t-d["t0"])/DT)); Y[d["a"]:d["b"]] = d["X"][j] + bent(d["L"], d["v"], 0.0, d["B"][j])*d["size"] @ d["Q"][j].T; soft[d["a"]:d["b"]] = shade(d["X"][j])*0.85
        fm.vertices.foreach_set("co", Y.astype(np.float32).ravel()); fm.attributes["soft"].data.foreach_set("value", soft); fm.update()
    def at(t):
        cam = camera_at(t); cp = np.asarray(cam[0], float); V = R.pose(open_(t)); P = V[vo].copy(); gone = np.zeros(len(vs), bool); dim = np.zeros(len(vs), np.float32); st["mid"] = np.full((len(grown), 3), np.nan); st["foot"] = st["mid"].copy(); welcome = 0.0
        k3 = ease((t-21.5)/(LEN-21.5)); inner = ease((t-18.5)/6); heart = lerp(0.05*ease((t-10)/12), 0.55, k3); calm = lerp(lerp(1.0, 0.70, ease((t-5)/15)), 0.22, k3); wake = lerp(0.35, 1.0, ease(t/5.5)); breath = 1 + 0.07*math.sin(2*math.pi*t/7.5)*(1-ease((t-22.5)/8))
        for nm_, e in p["base"].items(): bpy.data.lights[nm_].energy = e*math.exp(lerp(0, math.log(p["final"][nm_]), calm))*lerp(0.55, 1.0, ease(t/6))
        for c, q in enumerate(grown):
            if t < q["t0"]: gone[q["m"]] = True; P[q["m"]] = CORE; continue
            Y, f, H = home(q, V, size_at(q, t)); L = (Y-f) @ H; x = t-q["land"]
            if x < 0:
                j = min(int(round((t-q["t0"])/DT)), len(q["X"])-1); Q = q["Q"][j]; foot = q["X"][j] - Q[:, 0]*half(q); near = 1-float(sm(0, 0.8, -x)); foot = foot + (f - (q["X"][-1]-q["Q"][-1][:, 0]*half(q)))*near; L = bent(L, q["v"], 0.0, q["B"][j]); P[q["m"]] = foot + L @ Q.T; st["mid"][c] = foot + Q[:, 0]*half(q); st["foot"][c] = foot; dim[q["m"]] = 1-lerp(shade(st["mid"][c]), 1, near)
            else:
                grown_ = ease((x-0.5)/q["grow"]); L = bent(L, q["v"], REST*(1-grown_) + (LEAN-REST)*spring(x-0.16*q["v"]**1.5), 0.0) if grown_ < 1 else L      # the foot is held and the tip follows a moment later. A young petal rests on the ones below it and closes as it grows
                P[q["m"]] = f + L @ H.T; st["foot"][c] = f; welcome += 0.16*math.exp(-x/0.9)*(1-math.exp(-x/0.12))
        me.vertices.foreach_set("co", P.astype(np.float32).ravel()); me.attributes["gone"].data.foreach_set("value", gone.astype(np.float32)); me.attributes["dim"].data.foreach_set("value", dim); me.update()
        passing(t)
        cm = p["cam"]; cm.data.lens = float(cam[2]); cm.data.dof.aperture_fstop = float(cam[3]); R.aim(cm, cp, cam[1], float(np.linalg.norm(CORE-cp)))
        p["heart"](heart); shut = ease((1-heart)/0.8); bpy.data.lights["Warm heart"].energy = lerp(lerp(10, 16, ease((t-7.5)/12)), 40, k3)*lerp(1, 2.4, inner)*wake*breath*(1+welcome); bpy.data.objects["Warm heart"].location = lerp(np.array(R.HEART), B.BASE + AX*0.42, shut).tolist(); p["glow"].default_value = lerp(0.42, 0.62, k3)*lerp(1, 2.6, inner)*wake*breath*(1+welcome); tip_.default_value = 0.26*ease((t-19.5)/3)*(1-ease((t-28)/(LEN-28)))
        st.update(P=P, gone=gone, vs=vs, F=p["F"], heart=bpy.data.objects["Small heart"], cp=cp, cam=cam)
    st.update(passing=passing, glow=p["glow"], F=p["F"], old=old, st0=st0, grown=grown, vs0=vs, drift=drift); return at, st

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    at, st = build(); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = R.FPS; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6)
    if "--search" in av:                                    # --search 4 --seeds 1,30: which dice give petal 4 a calm flight?
        c = int(get("--search", 0)); lo, hi = map(int, get("--seeds", "1,25").split(",")); q = st["grown"][c]; rows = []
        for seed in range(lo, hi):
            w = st["journey"](c, seed); X = w["X"]; v = np.linalg.norm(np.diff(X, axis=0), axis=1)/DT; near = 9.0
            for i, o in enumerate(st["grown"]):
                if i == c: continue
                k = int(round((w["t0"]-o["t0"])/DT)); a_, b_ = max(0, -k), min(len(X)-120, len(o["X"])-k)
                if b_ > a_: near = min(near, float(np.linalg.norm(X[a_:b_]-o["X"][a_+k:b_+k], axis=1).min()))
            rows.append((round(float(v.max()), 2), seed, round(float(v[-3]), 2), round(near, 2), round(float(np.linalg.norm(X[:-150]-CORE, axis=1).min()), 2), round(seen_at(X[0], w["t0"], 0.6*q["len"]), 2), round(hides(X, w["t0"], q["land"]), 2)))
        for x in sorted(rows, key=lambda x: x[0] + 1.5*x[6] + 2*max(0, 0.6-x[3]))[:6]: print("[search] petal", c, "most speed %.2f dice %d touch %.2f nearest petal %.2f nearest heart %.2f start in view %.2f hides the flower %.2f s" % x, flush=True)
        sys.exit()
    if "--check" in av:
        for i, q in enumerate(st["grown"]): v = np.linalg.norm(np.diff(q["X"], axis=0), axis=1)/DT; print(f"[check] petal {i:2d} lands {q['land']:.1f}s  length {q['len']:.2f}  speed mean {v.mean():.2f} most {v.max():.2f} at the touch {v[-3]:.2f}  guided to {q['miss']:.4f}  nearest to the heart on the way {np.linalg.norm(q['X'][:-150]-CORE, axis=1).min():.2f}", flush=True)
        print("[check] seconds in front of the flower:", {i: round(hides(q["X"], q["t0"], q["land"]), 2) for i, q in enumerate(st["grown"])}, flush=True)
        pop = [("petal", i, round(q["t0"], 2), round(seen_at(q["X"][0], q["t0"], 0.6*q["len"]), 2)) for i, q in enumerate(st["grown"])] + [("passing, start", i, d["t0"], round(seen_at(d["X"][0], d["t0"], 0.5), 2)) for i, d in enumerate(st["drift"])] + [("passing, end", i, d["t0"]+19.9, round(seen_at(d["X"][int(19.9/DT)], d["t0"]+19.9, 0.5), 2)) for i, d in enumerate(st["drift"]) if d["t0"]+19.9 < LEN]
        bad = [q for q in pop if q[3] > 0 and q[2] > 0]; print(f"[check] appear or vanish inside the picture: {len(bad)} of {len(pop)}", bad); print("[check] petals in the picture at once:", [(t, sum(q["t0"] <= t < q["land"] and seen_at(q["X"][int((t-q["t0"])/DT)], t, 0.2) > 0 for q in st["grown"])) for t in range(5, 34, 2)])
        lo, hi = map(float, get("--span", "19.5,25.5").split(",")); ts = np.arange(lo, hi, 1/24); Ps = []
        big_ = np.full(len(st["P"]) if "P" in st else len(st["vs0"]), 0.0)
        for q in st["grown"]: big_[q["m"]] = q["t0"]
        for t in ts: at(t); Ps.append(st["P"][::97].astype(np.float32))
        Ps = np.array(Ps); a = np.linalg.norm(np.diff(Ps, n=2, axis=0), axis=2); a[ts[:-2, None] < big_[::97][None]+0.01] = 0; bad = [(round(float(a[f].max()), 3), round(float(ts[f+1]), 2)) for f in np.argsort(-a.max(1))[:5]]; who = np.full(len(big_), -1); [who.__setitem__(q["m"], i) for i, q in enumerate(st["grown"])]; k_ = int(np.argmax(a.max(1))); print("[check] worst belongs to petal", int(who[::97][np.argmax(a[k_])])); print("[check] sudden changes of a petal point between pictures (units), worst:", bad)
        C_ = np.array([np.r_[camera_at(t)[0], camera_at(t)[2]] for t in np.arange(0, LEN, 1/24)]); s = np.linalg.norm(np.diff(C_[:, :3], axis=0), axis=1)*24; print("[check] camera speed most", s.max().round(2), "biggest change of speed in one picture", np.abs(np.diff(s)).max().round(4)); sys.exit()
    out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True)
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*R.FPS), round(b*R.FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*R.FPS) for x in get("--stills", "0").split(",")]
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        if b < 0.002: os.remove(sc.render.filepath); print("[risk] BLACK FRAME dropped", f, flush=True); os._exit(3)
        print(f"[grow2] frame {f} {time.time()-t0:.1f}s light {b:.4f}", flush=True)
