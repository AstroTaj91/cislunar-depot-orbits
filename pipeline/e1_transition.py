"""Transition CR3BP orbits into the high-fidelity ephemeris model by multiple shooting over ~1 year.
Usage: python3 e1_transition.py <catalog id> [days] [patch points per rev]"""
import sys, time, numpy as np, pandas as pd
from multiprocessing import Pool
import ephem as E, cr3bp as c

import os
P = E.tables(800); SH = E.SH[:0] if os.environ.get("NOSH") else E.SH; TOL = 1e-12

def fvec(t, x):
    d = np.empty(6); E.rhs(t, x, P, SH, True, False, d); return d

def seg(args):
    x, t0, t1 = args
    y = np.concatenate([x, np.eye(6).ravel()])
    out = E.prop(y, t0, t1, P, SH, True, True, TOL)
    Phi = out[6:].reshape(6, 6)
    return out[:6], Phi, fvec(t1, out[:6]), -Phi @ fvec(t0, x)

def resid(X, ts, pool):
    M = len(ts) - 1
    res = pool.map(seg, [(X[k], ts[k], ts[k + 1]) for k in range(M)])
    return res, np.concatenate([res[k][0] - X[k + 1] for k in range(M)])

def solve(X, ts, pool, maxit=60, tolc=1e-9, log=print):
    """Multiple shooting with free patch states and free epochs (t_0 fixed)."""
    M = len(ts) - 1; res, F = resid(X, ts, pool); ts = ts.copy(); lam = 0.0
    for it in range(maxit):
        err = np.abs(F).reshape(M, 6); ep = err[:, :3].max() * E.LU; ev = err[:, 3:].max() * E.LU / E.TU * 1e3
        log(f'  iter {it}: max pos gap {ep:.3e} km, max vel gap {ev:.3e} m/s')
        if (err[:, :3].max() < 1e-8 and err[:, 3:].max() < 1e-7): return X, ts, True, ep, ev
        nx = 6 * (M + 1); J = np.zeros((6 * M, nx + M))
        for k in range(M):
            r = slice(6 * k, 6 * k + 6)
            J[r, 6*k:6*k+6] = res[k][1]; J[r, 6*k+6:6*k+12] = -np.eye(6)
            J[r, nx + k] = res[k][2]                      # d/d t_{k+1}
            if k >= 1: J[r, nx + k - 1] = res[k][3]       # d/d t_k
        JJ = J @ J.T; f0 = np.linalg.norm(F); acc = False
        for _ in range(12):
            d = -J.T @ np.linalg.solve(JJ + lam * np.eye(JJ.shape[0]), F)
            dX = d[:nx].reshape(M + 1, 6); dT = np.concatenate([[0.0], d[nx:]]); t2 = ts + dT
            if np.all(np.diff(t2) > 0):
                r2, F2 = resid(X + dX, t2, pool)
                if np.linalg.norm(F2) < f0: acc = True; break
            lam = max(lam * 8, 1e-12)
        if not acc: return X, ts, False, ep, ev
        lam = lam / 5
        X = X + dX; ts = t2; res, F = r2, F2
    return X, ts, False, ep, ev

if __name__ == '__main__':
    oid = int(sys.argv[1]); days = float(sys.argv[2]) if len(sys.argv) > 2 else 365; ppr = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    D = pd.read_parquet('catalog.parquet'); r = D.loc[oid]; mu = c.MU
    s0 = np.array([r.x, r.y, r.z, r.vx, r.vy, r.vz]); T = r.period
    nrev = int(np.ceil(days * E.DAY / E.TU / T)); M = nrev * ppr
    # patch times uniform in a Kepler-like clock: dtau = dt / r_moon^1.5 (dense near perilune)
    tt = np.linspace(0, T, 4001); S = [s0]; s = s0.copy()
    for k in range(4000):
        s = c.propagate(s, T / 4000, mu, 1e-13); S.append(s)
    S = np.array(S); rm = np.linalg.norm(S[:, :3] - np.array([1 - mu, 0, 0]), axis=1)
    w = rm ** -1.5; cum = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(tt))])
    tk = np.interp(np.linspace(0, cum[-1], ppr + 1), cum, tt)[:-1]
    pts = [s0]
    for k in range(1, ppr): pts.append(c.propagate(s0, tk[k], mu, 1e-13))
    ts = np.concatenate([n * T + tk for n in range(nrev)] + [[nrev * T]]) + float(os.environ.get("T0DAYS", "0")) * 86400 / E.TU
    X = np.array([E.cr3bp_to_inertial(pts[k % ppr], ts[k], P, mu, True) for k in range(M + 1)])
    t0 = time.time(); print(f'{oid} {r.branch} {int(r.idx)}: {nrev} revs, {M} segments, {ts[-1]*E.TU/E.DAY:.0f} days', flush=True)
    STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    with Pool(2) as pool:
        n = min(STEP, nrev); Xc = X[:n * ppr + 1].copy()
        while True:
            Xc, tc, ok, ep, ev = solve(Xc, tsc if n > STEP else ts[:n * ppr + 1], pool, log=lambda m: None); tsc = tc
            print(f"  {n} revs: converged={ok}, gap {ep:.1e} km, {ev:.1e} m/s", flush=True) if (n % 5 == 0 or not ok) else None
            if not ok or n == nrev: break
            n2 = min(nrev, n + STEP)
            Xc = np.vstack([Xc, X[n * ppr + 1:n2 * ppr + 1]]); tsc = np.concatenate([tsc, ts[n * ppr + 1:n2 * ppr + 1] + (tsc[-1] - ts[n * ppr])]); n = n2
    X = Xc; nrev = n; M = nrev * ppr; ts = tsc
    # deviation from CR3BP shape, perilune range
    Xr = np.array([E.inertial_to_rot(X[k], ts[k], P, mu) for k in range(M + 1)])
    dev = np.array([np.linalg.norm(Xr[k, :3] - pts[k % ppr][:3]) for k in range(M + 1)]) * E.LU
    rmin = []
    for k in range(M):
        tt, Y = E.prop_dense(X[k], ts[k], ts[k + 1], 200, P, SH, True, TOL)
        rmin.append(np.linalg.norm(Y[:, :3], axis=1).min() * E.LU - 1737.4)
    rmin = np.array(rmin).reshape(nrev, ppr).min(1)
    print(f'converged={ok} in {time.time()-t0:.0f}s | patch-point deviation from CR3BP shape: median {np.median(dev):.0f} km, max {dev.max():.0f} km')
    print(f'perilune altitude per rev: min {rmin.min():.0f} km, median {np.median(rmin):.0f} km, max {rmin.max():.0f} km (CR3BP {r.perilune_alt_km:.0f} km)')
    np.savez(f'eph_{oid}.npz', X=X, ts=ts, ok=ok, rmin=rmin, dev=dev, ppr=ppr, T=T)
