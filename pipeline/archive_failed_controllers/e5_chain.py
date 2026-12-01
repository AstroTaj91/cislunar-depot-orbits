"""Deterministic maintenance cost in the high-fidelity model by chaining ballistic arcs.
Arc = H revolutions converged by multiple shooting (free states and epochs). Each step keeps K revolutions, then starts a new
arc whose first position is fixed to the old arc's state there (velocity free, weighted as expensive). The velocity jump at
each junction is the maneuver needed to stay near the orbit. An orbit with a long ballistic counterpart (NRHO) should need ~0.
Usage: python3 e5_chain.py <id> <days> [H] [K] [ppr] [T0DAYS]"""
import sys, time, numpy as np, pandas as pd
import ephem as E, cr3bp as c

P = E.tables(800); SH = E.SH; TOL = 1e-12; MU = c.MU; VU = E.LU / E.TU * 1e3; VS = 0.1

def fvec(t, x):
    d = np.empty(6); E.rhs(t, x, P, SH, True, False, d); return d

def seg(x, t0, t1):
    out = E.prop(np.concatenate([x, np.eye(6).ravel()]), t0, t1, P, SH, True, True, TOL)
    Phi = out[6:].reshape(6, 6); return out[:6], Phi, fvec(t1, out[:6]), -Phi @ fvec(t0, x)

def shoot(X, ts, fix0=False, maxit=40, tolc=1e-9):
    M = len(ts) - 1; lam = 0.0
    def resid(X, ts):
        R = [seg(X[k], ts[k], ts[k + 1]) for k in range(M)]
        return R, np.concatenate([R[k][0] - X[k + 1] for k in range(M)])
    R, F = resid(X, ts)
    nx = 6 * (M + 1); free = np.ones(nx + M, bool); sc = np.ones(nx + M)
    if fix0: free[:3] = False; sc[3:6] = VS
    def done(F):
        e = np.abs(F).reshape(M, 6); return e[:, :3].max() < 1e-8 and e[:, 3:].max() < 1e-9
    for it in range(maxit):
        if done(F): return X, ts, True
        J = np.zeros((6 * M, nx + M))
        for k in range(M):
            r = slice(6 * k, 6 * k + 6); J[r, 6*k:6*k+6] = R[k][1]; J[r, 6*k+6:6*k+12] = -np.eye(6); J[r, nx + k] = R[k][2]
            if k >= 1: J[r, nx + k - 1] = R[k][3]
        Jf = J[:, free] * sc[free]; JJ = Jf @ Jf.T; f0 = np.linalg.norm(F); acc = False
        for _ in range(12):
            d = np.zeros(nx + M); d[free] = sc[free] * (-Jf.T @ np.linalg.solve(JJ + lam * np.eye(JJ.shape[0]), F))
            t2 = ts + np.concatenate([[0.0], d[nx:]])
            if np.all(np.diff(t2) > 0):
                R2, F2 = resid(X + d[:nx].reshape(M + 1, 6), t2)
                if np.linalg.norm(F2) < f0: acc = True; break
            lam = max(lam * 8, 1e-12)
        if not acc: return X, ts, False
        lam /= 5; X = X + d[:nx].reshape(M + 1, 6); ts = t2; R, F = R2, F2
    return X, ts, done(F)

def patterns(oid, ppr):
    D = pd.read_parquet('catalog.parquet'); r = D.loc[oid]; s0 = np.array([r.x, r.y, r.z, r.vx, r.vy, r.vz]); T = r.period
    tt = np.linspace(0, T, 4001); S = [s0]; s = s0.copy()
    for k in range(4000): s = c.propagate(s, T / 4000, MU, 1e-13); S.append(s)
    S = np.array(S); rm = np.linalg.norm(S[:, :3] - np.array([1 - MU, 0, 0]), axis=1); w = rm ** -1.5
    cum = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(tt))])
    tk = np.interp(np.linspace(0, cum[-1], ppr + 1), cum, tt)[:-1]
    pts = [s0] + [c.propagate(s0, tk[k], MU, 1e-13) for k in range(1, ppr)]
    return T, tk, pts, r

def cr3bp_revs(T, tk, pts, t_start, nrev):
    """Patch guesses for nrev revolutions starting at epoch t_start (phase 0 of the catalog orbit)."""
    ppr = len(tk); ts = np.concatenate([n * T + tk for n in range(nrev)] + [[nrev * T]]) + t_start
    return np.array([E.cr3bp_to_inertial(pts[k % ppr], ts[k], P, MU, True) for k in range(nrev * ppr + 1)]), ts

if __name__ == '__main__':
    oid, days = int(sys.argv[1]), float(sys.argv[2])
    H = int(sys.argv[3]) if len(sys.argv) > 3 else 4; K = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    ppr = int(sys.argv[5]) if len(sys.argv) > 5 else 12; t00 = float(sys.argv[6]) * 86400 / E.TU if len(sys.argv) > 6 else 0.0
    T, tk, pts, r = patterns(oid, ppr); t0 = time.time()
    X, ts = cr3bp_revs(T, tk, pts, t00, H); X, ts, ok = shoot(X, ts)
    if not ok: print(f'{oid}: initial {H}-rev arc failed'); sys.exit()
    dvs, peris, jt = [], [], []; tend = t00 + days * 86400 / E.TU
    while ts[K * ppr] < tend:
        j = K * ppr
        tt_, Y = E.prop_dense(X[0], ts[0], ts[j], 60 * K * ppr, P, SH, True, TOL)
        rr = np.linalg.norm(Y[:, :3], axis=1) * E.LU - 1737.4
        peris += [rr[i] for i in range(1, len(rr) - 1) if rr[i] < rr[i - 1] and rr[i] <= rr[i + 1]]
        xj = X[j].copy(); tj = ts[j]
        # guess: kept tail of old arc (revs K..H) + (H-K) new CR3BP revolutions appended after the old arc end
        Xn, tsn = cr3bp_revs(T, tk, pts, ts[-1], K)
        Xg = np.vstack([X[j:], Xn[1:]]); tg = np.concatenate([ts[j:], tsn[1:]])
        Xs, tss, ok = shoot(Xg, tg, fix0=True)
        if not ok:
            Xs, tss, ok = shoot(Xg, tg, fix0=True, maxit=80)
            if not ok: print(f'  junction at day {tj*E.TU/86400:.0f} failed to converge'); break
        dv = np.linalg.norm(Xs[0, 3:] - xj[3:]) * VU; dvs.append(dv); jt.append(tj * E.TU / 86400)
        X, ts = Xs, tss
    span = (jt[-1] - t00 * E.TU / 86400) if jt else 0
    print(f'{oid} {r.branch} {int(r.idx)} H={H} K={K} start day {t00*E.TU/86400:.0f}: {len(dvs)} junctions over {span:.0f} d ({time.time()-t0:.0f}s)')
    if dvs:
        print(f'  junction dv m/s: ' + ', '.join(f'{d:.3f}' for d in dvs))
        print(f'  total {np.sum(dvs):.2f} m/s -> {np.sum(dvs) / max(span, 1) * 365.25:.2f} m/s per year | perilune alt {min(peris):.0f}..{max(peris):.0f} km')
    np.savez(f'chain_{oid}_{int(t00*E.TU/86400)}.npz', dvs=np.array(dvs), jt=np.array(jt), peris=np.array(peris))
