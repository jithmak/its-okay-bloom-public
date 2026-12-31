"""Shots 12 to 16 in one piece: the quiet return. It starts on the last picture of the break (the small heart alone) and ends on the first picture of Drop 2.
The end is not copied by hand: drop2_clip.py is built first, and every petal here travels to the exact place where Drop 2 picks it up.

  Blender -b --factory-startup -P scripts/return_clip.py -- --stills 0,8,18 --out DIR [--res 640] [--samples 12]
  ... --range 0,45        every frame (skips frames already on disk)      ... --check     are both joins exact, and is the heart in view
Clip second 0 = song second 86.25. The song has no kicks here, so everything is slow and smooth. All stands still from 129.4 (clip 43.15).
"""
import bpy, sys, os, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cp1_composition as C, bloom_scene as B, video_test as VT, risk_tests as R, break_clip as BC, picture_story as PS

START, LEN = 86.25, 45.0; CUT13, CUT14, CUT15, CUT16, STILL = 15.0, 22.5, 30.0, 37.5, 43.15      # 101.25, 108.75, 116.25, 123.75 and 129.4 in the song
CORE, AX, SIDE, lerp, unit, sm = BC.CORE, BC.AX, BC.SIDE, BC.lerp, PS.unit, C.smoothstep
ease = lambda x: float(BC.ease(x))

def build():
    # Drop 2 makes its own stage; keep hold of it, without changing that file
    kept = []; Plain = PS.Stage
    class Keep(Plain):
        def __init__(s): super().__init__(); kept.append(s)
    PS.Stage = Keep
    try:
        import drop2_clip as D2
        end_at, est = D2.build()
    finally: PS.Stage = Plain
    end_at(0.0); s = kept[0]; p = s.p; n = s.n; vs, vo, first, cnt, A, me = p["vs"], p["vo"], p["first"], p["cnt"][:, None], p["axes"], s.sm
    P0, X0 = est["P"].copy(), est["X"].copy(); gone0 = est["gone"].copy(); dim0 = np.empty(len(vs), np.float32); me.attributes["dim"].data.foreach_get("value", dim0); cam0 = D2.camera_at(-0.5); o0 = D2.openness(-0.5)
    lights0 = {l.name: l.energy for l in bpy.data.lights}
    mean = lambda a: np.stack([np.add.reduceat(a[:, i], first) for i in range(3)], 1)/cnt
    g = np.random.default_rng(412); ring1 = p["layer"] < 0.3; E1, E2 = D2.E1, D2.E2
    # ---- the many: they wait as two currents and turn home. k = 1 far out, 0 = where Drop 2 finds them
    d = X0-CORE; r0, f0, z0 = np.hypot(d @ E1, d @ E2), np.arctan2(d @ E2, d @ E1), d @ AX; arm = (dim0[first] > 1e-4).astype(int); many = ~ring1
    turn = np.zeros(n); lift = np.zeros(n)
    for a in (0, 1):
        i = many & (arm == a); mid = math.atan2(np.sin(f0[i]).mean(), np.cos(f0[i]).mean()); w = (f0[i]-mid+math.pi) % (2*math.pi) - math.pi; turn[i] = -0.62*w; lift[i] = -0.62*(z0[i]-np.median(z0[i]))      # gathers each arm into a narrower current
    out = g.uniform(1.2, 3.4, n); axis = unit(g.normal(size=(n, 3))); tumble = g.uniform(0.5, 1.5, n)*g.choice([-1, 1], n)
    # shot 15 is wide: here they fly as currents on fixed lines, the same sides of the picture that Drop 2 uses
    wide = PS.frame_cam([-0.52, -1, 0.37], 12.5, 40, (0.04, -0.05), 0.45); lines = [np.array(K, float) for K in ([(-1.5, -1.25, 0.70), (-1.0, -0.62, 0.82), (-0.55, -0.02, 0.95), (-0.13, 0.06, 1.0)], [(1.6, 1.35, 1.6), (0.98, 0.98, 1.4), (0.50, 0.52, 1.15), (0.17, 0.12, 1.0)])]
    row = np.zeros(n); fill = g.random(n) < 0.72
    for a in (0, 1): i = np.flatnonzero(many & (arm == a)); row[i] = (g.permutation(len(i))+0.5)/len(i)
    off = g.normal(size=(n, 3))*np.array([0.055, 0.095, 0.05]); lean = g.normal(size=(n, 3))*0.30
    def current(s_):
        """Places and flight directions in shot 15. They flow in from the dark edges and stop short of the bud."""
        y = np.clip(row*1.08 - 0.20 + 0.16*(s_-CUT15)/(CUT16-CUT15), -1, 1.0)*np.where(arm == 0, 0.76, 0.88); Q = np.zeros((n, 3)); T_ = np.zeros((n, 3))
        for i in np.flatnonzero(many): K = lines[arm[i]]; h = max(y[i], 0.0); q = R.spline(K, h) + off[i]*(1.25-0.75*h); Q[i] = PS.spot(wide, *q); T_[i] = PS.spot(wide, *R.spline(K, h+0.03)) - PS.spot(wide, *R.spline(K, h))
        return Q, unit(unit(T_ + 1e-9) + lean), many & fill & (y > 0)
    def stream(s_):
        k = 1-ease((s_-28.0)/(STILL-28.0)); f = f0 + turn*k + 1.15*k; r = r0 + out*k; return CORE + (r*np.cos(f))[:, None]*E1 + (r*np.sin(f))[:, None]*E2 + (z0+lift*k)[:, None]*AX, k
    # ---- the new petals: each one grows whole out of its foot, along its own surface, so its edge is smooth all the time and nothing looks torn
    cen = p["cen"]; ids = np.unique(p["big"][ring1]); order = np.array(sorted(ids, key=lambda b: float((cen[p["big"] == b].mean(0)-CORE) @ SIDE)))      # the ones behind the heart first, so it stays in view as long as possible
    born = np.interp(np.arange(len(order)), [0, len(order)-1], [22.7, 33.0]); LONG = 8.5; NU, NV = B.NU, B.NV; at_ = {k: VT.read(B.G["flower"].data, k) for k in ("petal_u", "petal_v")}; full = R.pose(o0); grown = []
    for j, b in enumerate(order):
        m = np.flatnonzero((p["big"][vs] == b) & ring1[vs]); q0 = vo[m]//(NU*NV); assert (q0 == q0[0]).all(); S = full[q0[0]*NU*NV:(q0[0]+1)*NU*NV].reshape(NU, NV, 3); wide_ = np.linalg.norm(np.diff(S, axis=0), axis=2).sum(0); vv = at_["petal_v"][q0[0]*NU*NV:(q0[0]+1)*NU*NV].reshape(NU, NV)[NU//2]
        grown.append((m, int(q0[0]), at_["petal_u"][vo[m]]*2-1, at_["petal_v"][vo[m]], vv, wide_))
    long_at = lambda j, s_: ease((s_-born[j])/LONG)
    def surface(S, u, v):
        """Any point of a petal: u -1..1 across, v 0..1 from foot to tip."""
        k = math.pi/2*0.94; a = (np.arcsin(np.clip(u, -1, 1)*math.sin(k))/k + 1)/2*(NU-1); b = (1-(1-np.clip(v, 0, 1))**(1/1.7))*(NV-1); i, j = np.minimum(a.astype(int), NU-2), np.minimum(b.astype(int), NV-2); a, b = (a-i)[:, None], (b-j)[:, None]
        return (S[i, j]*(1-a) + S[i+1, j]*a)*(1-b) + (S[i, j+1]*(1-a) + S[i+1, j+1]*a)*b
    def grow_ring(V, P, s_):
        for j, (m, q0, u, v, vv, wd) in enumerate(grown):
            g1 = long_at(j, s_)
            if g1 < 1: thin = np.clip(np.interp(v, vv, wd)*(0.30+0.70*g1)/np.maximum(np.interp(v*g1, vv, wd), 1e-6), 0, 1); P[m] = surface(V[q0*NU*NV:(q0+1)*NU*NV].reshape(NU, NV, 3), u*thin, v*max(g1, 1e-3))
    # ---- the few: small petals that come one after the other, lie down on a growing petal and melt into it. Pieces that Drop 2 does not show at its start go first
    pool = np.flatnonzero(many & p["nice"]); pool = pool[np.argsort(~gone0[first][pool] + 0.5*g.random(len(pool)))][:46]; is_few = np.zeros(n, bool); is_few[pool] = True; land = np.full(n, 99.0); land[pool] = np.linspace(24.6, 36.8, len(pool)) + g.uniform(-0.15, 0.15, len(pool)); spot_u, spot_v = g.uniform(-0.45, 0.45, n), g.uniform(0.35, 0.75, n)
    onto = np.zeros(n, int)
    for i in pool: onto[i] = g.choice([j for j in range(len(order)) if born[j] < land[i]-1.2] or [0])
    rank = np.argsort(np.argsort(land)); early = is_few & (rank < 15); fly = np.where(early, 99, g.uniform(11, 13, n))      # the first ones are on their way since the start of the verse, wait round the heart, then come in
    far, sw, hi = g.uniform(1.45, 2.15, n), g.uniform(0.7, 1.7, n), g.uniform(-1.9, 1.9, n); far[early] = g.uniform(1.25, 1.70, int(early.sum())); start_a = g.uniform(0, 2*math.pi, n); start_a[early] = (g.permutation(int(early.sum())) + g.uniform(-0.3, 0.3, int(early.sum())))*2*math.pi/early.sum(); roll, rate = g.uniform(-1.5, 1.5, n), g.uniform(0.12, 0.35, n)*g.choice([-1, 1], n)
    e1, e2 = BC.view(-SIDE)
    def few(c, s_):
        q = np.maximum(land-s_, 0); x = 1-np.exp(-(q/2.2)**1.6); rad = far*x + np.where(early, 3.6*max(0, 1-s_/14)**3, 0.5*q); a = start_a - sw*(1-np.exp(-q/6)); return c + (1.5*rad*np.cos(a))[:, None]*e1 + (0.85*rad*np.sin(a))[:, None]*e2 + (hi*x)[:, None]*SIDE, q      # q: seconds until it is home
    def keep_clear(X, cam, room, w):
        cp, look = cam[:2]; ray = CORE-cp; q = X-cp; z = q @ ray/(ray @ ray); off = q - z[:, None]*ray; m = np.linalg.norm(off, axis=1); X = X + off/np.maximum(m, 1e-3)[:, None]*(np.maximum(0, room*np.clip(z, .05, 1.6)-m)*w)[:, None]      # round the heart
        v = unit(look-cp); q = X-cp; z = q @ v; off = q - z[:, None]*v; m = np.linalg.norm(off, axis=1); return X + off/np.maximum(m, 1e-3)[:, None]*(np.maximum(0, 2.0-m)*(1-sm(1.0, 3.6, z))*w)[:, None]      # and round the camera
    GO, NEAR = (27.0, 32.4), (35.0, 40.6)                       # shots 14 to 16 are one take: out to the wide view, and in again to the camera of Drop 2
    def camera_at(s_):
        quiet = SIDE*8.0
        if s_ < CUT13: x = ease(s_/(CUT13+1.5)); return CORE + lerp(quiet, unit(SIDE + np.array([0.34, 0, 0.04]))*7.2, x), CORE, 60, 0.9      # 12: goes on from the silence without a cut
        if s_ < CUT14: return PS.frame_cam(SIDE, 5.4, 60, (0, -0.04), 0.9)                                                                      # 13: still
        go = lambda w: ease((s_-w[0])/(w[1]-w[0])); cam = None
        if s_ < GO[1]: x = ease((s_-CUT14+0.6)/(CUT15-CUT14+1.2)); cam = PS.frame_cam(SIDE + np.array([-0.10, -0.15, 0.05])*x, lerp(5.8, 7.8, x), 56, (0, -0.06), 0.8)      # 14: slowly wider
        if GO[0] < s_ < NEAR[1]: x = ease((s_-CUT15+0.8)/(CUT16-CUT15+1.6)); w = PS.frame_cam(lerp(np.array([-0.62, -1, 0.40]), np.array([-0.42, -1, 0.34]), x), lerp(13.4, 11.6, x), 40, (0.04, -0.05), 0.45); cam = w if cam is None else PS.between(cam, w, go(GO))      # 15: wide
        if s_ > NEAR[0]: x = ease((s_-CUT16+0.4)/(STILL-CUT16+0.4)); a = PS.frame_cam([-0.46, -1, 0.16], 5.0, 38, (0, 0), 0.5); w = tuple(lerp(np.asarray(a[i], float), np.asarray(cam0[i], float), x) for i in range(4)); cam = w if cam is None else PS.between(cam, w, go(NEAR))      # 16: comes to rest on the camera of Drop 2
        return cam
    # ---- the many, over the whole take: they fly in from the dark as two currents, then every petal leaves the current and turns to the place where Drop 2 finds it
    hand = np.asarray(s.hand, float); SHAPE = P0-X0[vs]; F0 = np.zeros((n, 3, 3))      # how each petal lies at the start of Drop 2
    for i in range(n): a, b = first[i], first[i]+int(cnt[i, 0]); U, _, Vt = np.linalg.svd(SHAPE[a:b].T @ s.loc[a:b]); F0[i] = U @ np.diag([1, 1, hand[i]*np.sign(np.linalg.det(U)*np.linalg.det(Vt))]) @ Vt
    SHAPE = np.einsum("nij,ni->nj", F0[vs], SHAPE); late = g.uniform(0, 0.8, n); reach = np.array([np.linalg.norm(s.loc[first[i]:first[i]+int(cnt[i, 0])], axis=1).max() for i in range(n)])
    def turned(M, k, a): c_, s1 = np.cos(a)[:, None, None], np.sin(a)[:, None, None]; K = np.zeros((n, 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]; return (np.eye(3)*c_ + s1*K + (1-c_)*k[:, :, None]*k[:, None, :]) @ M
    def angle(M):
        """Axis and angle of a turn."""
        Q = np.empty((len(M), 4, 4)); T_ = np.trace(M, axis1=1, axis2=2); Q[:, :3, :3] = M + M.transpose(0, 2, 1) - T_[:, None, None]*np.eye(3); v = np.stack([M[:, 2, 1]-M[:, 1, 2], M[:, 0, 2]-M[:, 2, 0], M[:, 1, 0]-M[:, 0, 1]], 1); Q[:, :3, 3] = Q[:, 3, :3] = v; Q[:, 3, 3] = T_
        q = np.linalg.eigh(Q)[1][:, :, 3]; q = q*np.where(q[:, 3] < 0, -1, 1)[:, None]; m = np.linalg.norm(q[:, :3], axis=1); return np.where(m[:, None] > 1e-12, q[:, :3]/np.maximum(m, 1e-12)[:, None], [1.0, 0, 0]), 2*np.arctan2(m, q[:, 3])
    y15 = lambda t: row*1.08 - 0.20 + 0.16*(t-CUT15)/(CUT16-CUT15); on15 = many & ~is_few & fill & (y15(CUT16) > -0.05)
    def in_current(t):
        Q, tt, _ = current(t); y = np.minimum(y15(t), 0)*np.where(arm == 0, 0.76, 0.88)
        for a in (0, 1): i = on15 & (arm == a); K = lines[a]; v = (PS.spot(wide, *R.spline(K, 0.03)) - PS.spot(wide, *R.spline(K, 0)))/0.03; Q[i] += y[i][:, None]*v      # before the line begins they fly straight
        nn = unit(np.cross(tt, axis)); nn = spin(nn, tt, tumble*0.12*(t-CUT15)); bb = np.cross(nn, tt)*hand[:, None]; return Q, np.stack([tt, bb, nn], 2)
    out_ = unit(in_current(CUT15)[0]-CORE); swing = unit(np.cross(out_, SIDE) + 1e-9); ref = 38.0
    def flown(t, cam, raw=False):
        """Middle, lie and shape of every one of the many, 27 to 43 s."""
        C15, F15 = in_current(t); e = ease_n((t-GO[0]-0.2-late)/5.2); C15 = C15 + (1-e)[:, None]*(6.5*out_ + 1.6*swing)
        Y, k = stream(t); w = np.where(on15, ease_n((t-NEAR[0]-late*0.9)/4.8), 1.0); e2 = ease_n((t-NEAR[0]-0.2-late*0.5)/4.9); far_ = np.where(on15 & ~gone_, 0, np.where(on15, 5*ease_n((t-NEAR[0]-0.6)/4.5), 6*(1-e2))); d = unit(Y-CORE); v = unit(cam[1]-cam[0]); Y = Y + far_[:, None]*unit(d-(d @ v)[:, None]*v)
        X = np.where(on15[:, None], C15, Y)*(1-w)[:, None] + Y*w[:, None]; Z = keep_clear(X, cam, 0.95*(1-w) + 1.25*w, sm(0.0, 0.35, w)*min(1.0, 4*k))
        if raw: return Z, Z-X, w
        i = round((t-GO[0])*R.FPS); X = Z if i >= len(PUSH) else X + PUSH[i]      # the way round the heart, made smooth in time, so nobody is thrown aside
        F16 = turned(F0, axis, tumble*k); T_ = turned(F15, KA, KW); ea, ew = angle(F16 @ T_.transpose(0, 2, 1)); F_ = turned(turned(F15, KA, KW*w), ea, ew*w); return X, F_, w
    ease_n = lambda x: BC.ease(x); gone_ = gone0[first] > 0.5; KA, KW = angle(turned(F0, axis, tumble*stream(ref)[1]) @ in_current(ref)[1].transpose(0, 2, 1))
    tg = np.arange(round(GO[0]*R.FPS), round(41.5*R.FPS))/R.FPS; PUSH = np.stack([flown(t, camera_at(t), True)[1] for t in tg]); K_ = np.exp(-0.5*((np.arange(len(tg))[:, None]-np.arange(len(tg)))/6.0)**2); PUSH = lerp(np.tensordot(K_/K_.sum(1)[:, None], PUSH, 1), PUSH, sm(40.3, 41.4, tg)[:, None, None])
    # when each one is shown: it appears and leaves only while it is outside the picture
    tg = tg[tg < 41]; free = np.zeros((len(tg), n), bool)
    for i, t in enumerate(tg):
        cam = camera_at(t); cp = np.asarray(cam[0], float); X = flown(t, cam)[0]; v = unit(cam[1]-cp); r, u = BC.view(v); z = (X-cp) @ v; h = 18/float(cam[2])*np.maximum(z, 0.05); free[i] = (z < -reach) | (np.abs((X-cp) @ r) > h*1.03+reach) | (np.abs((X-cp) @ u) > h*9/16*1.03+reach)
    show, hide = np.full(n, 99.0), np.full(n, 99.0); bad = []
    for i in np.flatnonzero(many):
        a = np.flatnonzero(free[:, i] & (tg >= (GO[0] if on15[i] else max(NEAR[0], land[i]+0.4 if is_few[i] else 0))))
        if gone_[i] and not on15[i]: continue
        show[i] = tg[a[0]] if len(a) else (GO[0] if on15[i] else 40.9)
        if not len(a): bad.append(int(i))
        if gone_[i]: b = np.flatnonzero(free[:, i] & (tg > CUT16)); hide[i] = tg[b[0]] if len(b) else 40.95; bad += [] if len(b) else [int(i)]
    print("[return] one take from 27 s:", int(on15.sum()), "petals in the currents; never outside the picture when they appear or leave:", bad, "for the new petals", len(pool), flush=True)
    st = {}
    def at(t):
        if t >= STILL: end_at(max(0.0, t-LEN+D2.HOLD)); st.update(est); return      # the last pictures belong to Drop 2, whose first push begins just before the drop
        cam = camera_at(t); cp = cam[0]; grow = ease((t-CUT14)/(STILL-CUT14)); o = lerp(0.24, o0, grow); V = R.pose(o); P = V[vo]; grow_ring(V, P, t); c = mean(P); gone = np.ones(n, bool); X = c.copy(); goal = c.copy()
        for j, (m_, q0, *_r) in enumerate(grown):
            gone[ring1 & (p["big"] == order[j])] = long_at(j, t) < 0.004; i = np.flatnonzero(is_few & (onto == j)); goal[i] = surface(V[q0*NU*NV:(q0+1)*NU*NV].reshape(NU, NV, 3), spot_u[i], spot_v[i]*max(long_at(j, t), 0.02)); goal[i] += 0.05*unit(goal[i]-B.BASE - ((goal[i]-B.BASE) @ AX)[:, None]*AX)
        if t < CUT16:
            Y, q = few(goal, t); Y = keep_clear(Y, cam, lerp(0.80, 0.95, ease((t-GO[0])/(GO[1]-GO[0]))), sm(0.5, 2.6, q)); X[is_few] = Y[is_few]; tip = unit(few(goal, t+0.05)[0]-Y + 1e-6*A[:, 0]); gone[is_few] = ((q >= fly) | (q <= 0))[is_few]
            nm = A[:, 2] - (A[:, 2]*tip).sum(1)[:, None]*tip; nm = unit(nm + 0.02*np.cross(tip, A[:, 0])); an = roll + rate*t; nm = nm*np.cos(an)[:, None] + np.cross(tip, nm)*np.sin(an)[:, None]; b = np.cross(nm, tip)*s.hand[:, None]
            size = 0.80*np.clip(np.linalg.norm(X-cp, axis=1)/BC.NEAR, 0.12, 1)*sm(0.0, 1.5, q); m = is_few[vs]; j = vs[m]; L = s.loc[m]*size[j][:, None]; P[m] = X[j] + L[:, :1]*tip[j] + L[:, 1:2]*b[j] + L[:, 2:]*nm[j]
        if t >= GO[0]:
            Y, F_, w = flown(t, cam); m_ = many & (t >= show) & (t < hide); m = m_[vs]; j = vs[m]; L = s.loc[m]*0.95*(1-w[j])[:, None] + SHAPE[m]*w[j][:, None]; P[m] = Y[j] + np.einsum("nij,nj->ni", F_[j], L); X[m_] = Y[m_]; gone[m_] = np.linalg.norm(Y-cp, axis=1)[m_] < 0.9; mine = many & ~(is_few & (t < land)); gone[mine & ~m_] = True
        g_ = gone[vs]; me.vertices.foreach_set("co", P.astype(np.float32).ravel()); me.attributes["gone"].data.foreach_set("value", g_.astype(np.float32)); me.attributes["dim"].data.foreach_set("value", dim0); me.update()
        cm = p["cam"]; cm.data.lens = float(cam[2]); cm.data.dof.aperture_fstop = float(cam[3]); R.aim(cm, cp, cam[1], float(np.linalg.norm(CORE-cp)))
        # the heart: its light grows a little, one petal opens alone, then the rest follows. The single petal falls back in line while the picture is wide
        ho = lerp(0.18, 0.42, ease((t-CUT14+1)/(STILL-CUT14-1))); lead = 0.85*ease((t-CUT13-0.4)/5.6)*(1-ease((t-CUT15)/7.0)); p["heart"](ho, lead); shut = ease((1-ho)/0.8); calm = lerp(1.0, 0.52, ease((t-4)/(STILL-4))); breath = 0.10*ease(t/9)*(1-ease((t-CUT15)/(STILL-CUT15)))
        for nm_, e in p["base"].items(): bpy.data.lights[nm_].energy = e*math.exp(lerp(0, math.log(p["final"][nm_]), calm))
        l = bpy.data.lights["Warm heart"]; l.energy = lerp(14, lights0["Warm heart"], ease(t/STILL))*(1+breath); bpy.data.objects["Warm heart"].location = lerp(np.array(R.HEART), B.BASE + AX*0.42, shut).tolist(); p["glow"].default_value = lerp(lerp(0.35, 0.32, ease(t/STILL)), 0.60, shut)*(1+breath)
        st.update(P=P, gone=g_, vs=vs, F=p["F"], heart=bpy.data.objects["Small heart"], cp=cp, X=X, shown=int((~gone).sum()), home=int(sum(long_at(j, t) >= 1 for j in range(len(order)))))
    st["ring"] = int(ring1.sum()); st["bigs"] = len(ids); return at, st

def spin(Q, k, a):
    ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]; return Q*ca + np.cross(k, Q)*sa + k*((Q*k).sum(1))[:, None]*(1-ca)

if __name__ == "__main__" and "--" in sys.argv:
    av = sys.argv[sys.argv.index("--")+1:]; get = lambda f, d: av[av.index(f)+1] if f in av else d
    at, st = build(); print("[return] inner pieces", st["ring"], "in big petals", st["bigs"], flush=True); VT.look(int(get("--res", 640)), int(get("--samples", 12))); sc = bpy.context.scene; sc.render.fps = R.FPS; D = bpy.data.objects; D["Torn petals"].pass_index = D["Small heart"].pass_index = 1; B.slider("Grain", 0.6)
    if "--steps" in av:                                      # every frame, without drawing: petals that jump, or that appear or vanish inside the picture
        at(0.0); a, b = (round(float(x)*R.FPS) for x in get("--steps", "").split(",")); old = was = seen_ = in_ = None; jumps, pops, turns_ = [], [], []; first_ = np.flatnonzero(np.r_[True, np.diff(st["vs"]) > 0]); num = np.diff(np.r_[first_, len(st["vs"])])
        for f in range(a, b):
            if f/R.FPS in (CUT13, CUT14): old = was = seen_ = None
            at(f/R.FPS); P = st["P"]; c = np.stack([np.add.reduceat(P[:, i], first_) for i in range(3)], 1)/num[:, None]; on = ~st["gone"][first_]; cam = sc.camera; bpy.context.view_layer.update(); M = np.array(cam.matrix_world.inverted()); q = c @ M[:3, :3].T + M[:3, 3]; z = np.maximum(-q[:, 2], 0.05); h = 18/cam.data.lens*z; inside = (q[:, 2] < 0) & (np.abs(q[:, 0]/h) < 1.05) & (np.abs(q[:, 1]/h) < 0.62); big = np.sqrt(np.add.reduceat(((P-c[np.repeat(np.arange(len(c)), num)])**2).sum(1), first_)/num)/h
            if seen_ is not None: pops += [(round(float(big[i]), 3), f, int(i)) for i in np.flatnonzero((on != seen_) & np.where(on, inside, in_) & (np.where(on, big, big_) > 0.004))]
            v = None if old is None else c-old
            if v is not None and was is not None: j = np.linalg.norm(v-was, axis=1)/h*on*inside; jumps += [(round(float(j[i]), 3), f, int(i)) for i in np.flatnonzero(j > 0.006)]
            q3 = P-c[np.repeat(np.arange(len(c)), num)]
            if v is not None and was is not None: w3 = np.maximum.reduceat(np.linalg.norm(q3-2*q1+q2, axis=1), first_)/h*on*inside; turns_ += [(round(float(w3[i]), 3), f, int(i)) for i in np.flatnonzero(w3 > 0.006)]
            q1, q2 = q3, (q1 if v is not None else q3)
            old, was, seen_, in_, big_ = c.copy(), v, on, inside, big
        turns_.sort(reverse=True); jumps.sort(reverse=True); pops.sort(reverse=True); print(f"[check] frames {a}-{b}: {len(jumps)} jumps by {len(set(x[2] for x in jumps))} petals, worst {jumps[:6]}; {len(pops)} appear or vanish in view, biggest {pops[:6]}; {len(turns_)} sudden turns, worst {turns_[:6]}", flush=True); sys.exit()
    if "--check" in av:
        def state():
            c = sc.camera; h = D["Small heart"].data; a = np.empty(len(h.vertices)*3, np.float32); h.vertices.foreach_get("co", a); return st["P"].copy(), st["gone"].copy(), a, np.array([*c.location, c.data.lens, c.data.dof.aperture_fstop]), {l.name: l.energy for l in bpy.data.lights}
        at(STILL-1e-3); a = state(); at(STILL); b = state(); both = ~a[1] & ~b[1]
        print(f"[check] join to Drop 2: petals move {np.linalg.norm(a[0]-b[0], axis=1)[both].max():.4f}, shown differently {int((a[1] != b[1]).sum())}, heart {np.abs(a[2]-b[2]).max():.4f}, camera {np.abs(a[3]-b[3]).max():.4f}, lights {max(abs(a[4][k]-b[4][k]) for k in a[4]):.4f}", flush=True)
        for t in np.arange(0, LEN, 1.5): at(t); print(f"[check] {t:5.2f}s heart seen {BC.seen(st)*100:3.0f}%  petals in the air or home {st.get('shown')}  new petals grown {st.get('home')}", flush=True)
        if "--stills" not in av: sys.exit()
    out = get("--out", "/tmp/x"); os.makedirs(out, exist_ok=True)
    if "--range" in av: a, b = map(float, get("--range", "").split(",")); fr = [f for f in range(round(a*R.FPS), round(b*R.FPS)) if not os.path.exists(f"{out}/f{f:04d}.png")]
    else: fr = [round(float(x)*R.FPS) for x in get("--stills", "0").split(",")]
    for f in fr:
        t0 = time.time(); sc.frame_set(f); at(f/R.FPS); sc.render.filepath = f"{out}/f{f:04d}.png"; bpy.ops.render.render(write_still=True); b = R.brightness(sc.render.filepath)
        if b < 0.002: os.remove(sc.render.filepath); print("[risk] BLACK FRAME dropped", f, flush=True); os._exit(3)
        print(f"[return] frame {f} {time.time()-t0:.1f}s light {b:.4f}", flush=True)
