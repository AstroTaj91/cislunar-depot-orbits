"""Three-burn tanker transfer: LEO departure (TLI) -> powered burn at lunar periapsis -> depot insertion.
Solved backward from the depot: insertion burn, backward coast to a lunar periapsis, flyby burn,
backward coast to a 200 km Earth periapsis. Cost = |dv_ins| + |dv_fb| + (v_perigee - v_circ)."""
import numpy as np, numba as nb
from cr3bp import shoot, ray, record, target, refine, cone, special_phases, dp, leg

@nb.njit(cache=True)
def moon_back(s, dvi, t1max, mu, tol, res):
    """Depot state s, insertion dv vector dvi (post - pre). Backward coast to the closest lunar periapsis."""
    x = s.copy()
    for i in range(3): x[3 + i] = s[3 + i] - dvi[i]
    shoot(x, -t1max, 1, 0.0, mu, tol, res)
    return res[0]

@nb.njit(cache=True)
def inner(pl, vpre0, t2max, rE, mu, tol, best, dorefine):
    """At perilune state pl (post-flyby), find the flyby burn whose backward coast reaches Earth periapsis rE.
    Warm start: pre-burn velocity vpre0. best <- [J_fb+tli, |dv_fb|, tli, tof2, inc, a(3), b(3), m]."""
    best[0] = 1e9
    target(pl, vpre0.copy(), -t2max, 0, rE, mu, tol, best)
    if best[0] < 1e8 and dorefine:
        refine(pl, -t2max, 0, rE, mu, tol, best)

@nb.njit(cache=True)
def evaluate(s, dvi, t1max, t2max, rE, rmin, mu, tol, vpre_guess, out, full, G, dorefine=False):
    """Total three-burn cost for insertion dv vector dvi. out <- [J, ins, fb, tli, tof1, tof2, vpre(3)].
    full: run the global inner search (grids in G) instead of a warm-started Newton solve."""
    res = np.empty(8); out[0] = 1e9
    rp = moon_back(s, dvi, t1max, mu, tol, res)
    if rp < rmin or rp > 0.05: return
    pl = res[2:8].copy(); t1 = abs(res[1])
    b = np.empty(12); b[0] = 1e9
    if not full:
        inner(pl, vpre_guess.copy(), t2max, rE, mu, tol, b, dorefine)
    else:
        P = np.empty((1, 6)); P[0] = pl
        r = leg(P, G[0], G[1][:, 0] if False else G[1][:, 0], G[2], G[3][:, 0], t2max, 0, rE, mu, tol)
        for i in range(12): b[i] = r[0, i]
    if b[0] > 1e8: return
    ins = np.sqrt(dvi[0] ** 2 + dvi[1] ** 2 + dvi[2] ** 2)
    out[0] = ins + b[0]; out[1] = ins; out[2] = b[1]; out[3] = b[2]; out[4] = t1; out[5] = b[3]
    for i in range(3): out[6 + i] = b[5 + i] + b[11] * b[8 + i]

@nb.njit(cache=True)
def solve_phase(s, dirs, mags, t1max, t2max, rE, rmin, mu, tol, ncand, G, slow=False):
    """Grid over insertion dv; evaluate ncand spread candidates that reach a lunar periapsis; pattern-search the best few."""
    nd = dirs.shape[0]; nm = mags.shape[0]
    cand = np.empty((nd * nm, 4)); nc = 0; res = np.empty(8); dvi = np.empty(3)
    for q in range(nd):
        for j in range(nm):
            for i in range(3): dvi[i] = mags[j] * dirs[q, i]
            rp = moon_back(s, dvi, t1max, mu, tol, res)
            if rp >= rmin and rp < 0.05:              # periapsis within ~19,000 km of the Moon
                cand[nc, 0] = mags[j]; cand[nc, 1] = dvi[0]; cand[nc, 2] = dvi[1]; cand[nc, 3] = dvi[2]; nc += 1
    best = np.empty(9); best[0] = 1e9; bdv = np.zeros(3)
    if nc == 0: return best, bdv
    order = np.argsort(cand[:nc, 0])
    step = max(1, nc // ncand)
    tops = np.full((3, 13), 1e9)                      # keep 3 best seeds: [J, out(9), dvi(3)]
    o = np.empty(9); ng = np.full(3, 1e9)
    for k in range(0, nc, step):
        c = order[k]
        for i in range(3): dvi[i] = cand[c, 1 + i]
        evaluate(s, dvi, t1max, t2max, rE, rmin, mu, tol, ng, o, True, G)
        if o[0] < tops[2, 0]:
            tops[2, 0] = o[0]; tops[2, 1:10] = o; tops[2, 10:13] = dvi
            tops = tops[np.argsort(tops[:, 0])]
    # pattern search on the insertion vector for each seed
    for sd in range(3 if slow else 2):
        if tops[sd, 0] > 1e8: continue
        cur = tops[sd, 10:13].copy(); co = tops[sd, 1:10].copy(); J = co[0]
        delta = 0.03 / 1.0236
        for _lvl in range(7):
            moved = True; it = 0
            while moved and it < 6:
                moved = False; it += 1
                for ax in range(6):
                    tr = cur.copy(); tr[ax // 2] += delta if ax % 2 == 0 else -delta
                    vg = co[6:9].copy()
                    evaluate(s, tr, t1max, t2max, rE, rmin, mu, tol, vg, o, False, G, slow)
                    if o[0] < J - 1e-9:
                        J = o[0]; cur = tr; co = o.copy(); moved = True
            delta *= 0.5
        vg = co[6:9].copy()
        evaluate(s, cur, t1max, t2max, rE, rmin, mu, tol, vg, o, False, G, True)   # final polish of the flyby burn
        if o[0] < J: J = o[0]; co = o.copy()
        if J < best[0]:
            best = co.copy(); bdv = cur.copy()
    return best, bdv

@nb.njit(cache=True, parallel=True)
def flyby_batch(S, T, nph, dirs, mags, t1max, t2max, rE, rmin, mu, tol, ncand, G, slow=False):
    n = S.shape[0]; out = np.full((n, nph + 2, 13), np.nan)
    for w in nb.prange(n * (nph + 2)):
        i = w // (nph + 2); p = w % (nph + 2)
        P, ph = special_phases(S[i], T[i], nph, mu)
        b, dv = solve_phase(P[p], dirs, mags, t1max, t2max, rE, rmin, mu, tol, ncand, G, slow)
        out[i, p, :9] = b; out[i, p, 9:12] = dv; out[i, p, 12] = ph[p]
    return out
