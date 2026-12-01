"""Receding-horizon station-keeping Monte Carlo in the high-fidelity ephemeris model.
Each cycle (once per revolution, at the slowest point of the orbit): navigation estimate = truth + error;
multiple shooting over H revolutions with the first position fixed and its velocity free, guesses from the CR3BP
orbit phase-matched to the estimate; the velocity change at the first point is the maneuver; applied with execution
errors; truth propagated one revolution in the full model.
Usage: python3 e2_sk.py <id> <trials> <days> [H revs] [ppr]"""
import sys, time, numpy as np, pandas as pd
from multiprocessing import Pool
import ephem as E, cr3bp as c

P = E.tables(800); SH = E.SH; TOL = 1e-12; MU = c.MU
NAV_R, NAV_V = 1.0 / np.sqrt(3), 0.01 / np.sqrt(3)      # per-axis 1-sigma: |pos| ~1 km, |vel| ~1 cm/s
EXE_MAG, EXE_ANG, EXE_FIX, DV_MIN = 0.01, np.radians(1.0), 1e-3, 5e-3   # 1%, 1 deg, 1 mm/s (1-sigma); skip < 5 mm/s
VU = E.LU / E.TU * 1e3                                    # m/s per nondim velocity
import os
VSCALE = float(os.environ.get('VSCALE', '0.03'))

def fvec(t, x):
    d = np.empty(6); E.rhs(t, x, P, SH, True, False, d); return d

def seg(x, t0, t1):
    out = E.prop(np.concatenate([x, np.eye(6).ravel()]), t0, t1, P, SH, True, True, TOL)
    Phi = out[6:].reshape(6, 6); return out[:6], Phi, fvec(t1, out[:6]), -Phi @ fvec(t0, x)

def shoot(X, ts, maxit=25, tolc=1e-9):
    """X[0] position fixed, X[0] velocity free; epochs t1..tM free."""
    M = len(ts) - 1; lam = 0.0
    def resid(X, ts):
        R = [seg(X[k], ts[k], ts[k + 1]) for k in range(M)]
        return R, np.concatenate([R[k][0] - X[k + 1] for k in range(M)])
    R, F = resid(X, ts)
    for it in range(maxit):
        if np.abs(F).max() < tolc: return X, ts, True
        nx = 6 * (M + 1); J = np.zeros((6 * M, nx + M))
        for k in range(M):
            r = slice(6 * k, 6 * k + 6); J[r, 6*k:6*k+6] = R[k][1]; J[r, 6*k+6:6*k+12] = -np.eye(6); J[r, nx + k] = R[k][2]
            if k >= 1: J[r, nx + k - 1] = R[k][3]
        free = np.ones(nx + M, bool); free[:3] = False         # first position fixed
        sc = np.ones(nx + M); sc[3:6] = VSCALE                  # make the maneuver (first velocity) expensive in the norm
        Jf = J[:, free] * sc[free]; JJ = Jf @ Jf.T; f0 = np.linalg.norm(F); acc = False
        for _ in range(10):
            d = np.zeros(nx + M); d[free] = sc[free] * (-Jf.T @ np.linalg.solve(JJ + lam * np.eye(JJ.shape[0]), F))
            t2 = ts + np.concatenate([[0.0], d[nx:]])
            if np.all(np.diff(t2) > 0):
                R2, F2 = resid(X + d[:nx].reshape(M + 1, 6), t2)
                if np.linalg.norm(F2) < f0: acc = True; break
            lam = max(lam * 8, 1e-12)
        if not acc: return X, ts, False
        lam /= 5; X = X + d[:nx].reshape(M + 1, 6); ts = t2; R, F = R2, F2
    return X, ts, np.abs(F).max() < tolc

def setup(oid, ppr):
    D = pd.read_parquet('catalog.parquet'); r = D.loc[oid]
    s0 = np.array([r.x, r.y, r.z, r.vx, r.vy, r.vz]); T = r.period
    n = 4000; S = [s0]; s = s0.copy()
    for k in range(n): s = c.propagate(s, T / n, MU, 1e-13); S.append(s)
    S = np.array(S); tt = np.linspace(0, T, n + 1)
    rm = np.linalg.norm(S[:, :3] - np.array([1 - MU, 0, 0]), axis=1); w = rm ** -1.5
    cum = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(tt))]); cum /= cum[-1]
    tau_apo = tt[np.argmax(rm)]
    return dict(S=S, tt=tt, cum=cum, T=T, tau_apo=tau_apo, ppr=ppr, r=r)

def cr3bp_at(O, tau):
    tau = tau % O['T']; i = int(round(tau / O['T'] * (len(O['tt']) - 1)))
    return c.propagate(O['S'][i], tau - O['tt'][i], MU, 1e-13)

def guess(O, tau0, t0, H):
    """Patch taus (Kepler clock) starting at CR3BP phase tau0 for H revs, mapped to inertial at epochs t0 + (tau - tau0)."""
    T, ppr = O['T'], O['ppr']; c0 = np.interp(tau0 % T, O['tt'], O['cum'])
    cs = c0 + np.arange(H * ppr + 1) / ppr
    taus = np.array([np.floor(x) * T + np.interp(x - np.floor(x), O['cum'], O['tt']) for x in cs]); taus += tau0 - taus[0]
    ts = t0 + (taus - taus[0])
    return np.array([E.cr3bp_to_inertial(cr3bp_at(O, tau), t, P, MU, True) for tau, t in zip(taus, ts)]), ts

def match_phase(O, x, t):
    """CR3BP phase whose state (mapped at epoch t) is nearest to inertial x (position + scaled velocity)."""
    sr = E.inertial_to_rot(x, t, P, MU)
    d = np.linalg.norm(O['S'][:, :3] - sr[:3], axis=1) + 0.05 * np.linalg.norm(O['S'][:, 3:] - sr[3:], axis=1)
    return O['tt'][np.argmin(d)]

def trial(args):
    oid, seed, days, H, ppr = args
    rng = np.random.default_rng(seed); O = setup(oid, ppr); T = O['T']
    # initial state: converge a ballistic H-rev arc from apolune at a random epoch in the first month (all free)
    t0 = rng.uniform(0, 30 * 86400 / E.TU)
    X, ts = guess(O, O['tau_apo'], t0, H)
    X, ts, ok = shoot(X, ts)
    if not ok:
        X, ts = guess(O, O['tau_apo'], t0, 1); X, ts, ok = shoot(X, ts, maxit=40)
        if not ok: return dict(oid=oid, seed=seed, ok=False, dv=[], fail='init')
    x = X[0].copy(); t = t0; tend = t0 + days * 86400 / E.TU; dvs = []; peri = []
    while t < tend:
        est = x + np.concatenate([rng.normal(0, NAV_R / E.LU, 3), rng.normal(0, NAV_V / VU, 3)])
        tau = match_phase(O, est, t)
        Xg, tsg = guess(O, tau, t, H); Xg[0] = est
        Xs, tss, ok = shoot(Xg, tsg)
        if not ok:
            Xg, tsg = guess(O, O['tau_apo'] if abs(tau - O['tau_apo']) > 0.2 * T else tau, t, H); Xg[0] = est
            Xs, tss, ok = shoot(Xg, tsg, maxit=40)
            if not ok: return dict(oid=oid, seed=seed, ok=False, dv=dvs, fail=f'cycle {len(dvs)}', peri=peri)
        dv = (Xs[0, 3:] - est[3:]) * VU                     # m/s
        m = np.linalg.norm(dv)
        if m < DV_MIN: dv = np.zeros(3); m = 0.0
        else:
            ax = np.cross(dv, rng.normal(size=3)); ax /= np.linalg.norm(ax); ang = rng.normal(0, EXE_ANG)
            dvr = dv * np.cos(ang) + np.cross(ax, dv) * np.sin(ang)
            dv = dvr * (1 + rng.normal(0, EXE_MAG)) + rng.normal(0, EXE_FIX / np.sqrt(3), 3)
        x = x.copy(); x[3:] += dv / VU; dvs.append(m)
        # propagate truth to next maneuver: one revolution (time between patch 0 and patch ppr of the solved arc)
        tn = tss[ppr]
        tt_, Y = E.prop_dense(x, t, tn, 300, P, SH, True, TOL)
        peri.append(np.linalg.norm(Y[:, :3], axis=1).min() * E.LU - 1737.4)
        x = Y[-1]; t = tn
    yrs = (t - t0) * E.TU / 86400 / 365.25
    return dict(oid=oid, seed=seed, ok=True, dv=dvs, per_year=np.sum(dvs) / yrs, peri=peri, fail='')

if __name__ == '__main__':
    oid = int(sys.argv[1]); n = int(sys.argv[2]); days = float(sys.argv[3])
    H = int(sys.argv[4]) if len(sys.argv) > 4 else 2; ppr = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    t0 = time.time()
    with Pool(2) as pool:
        out = pool.map(trial, [(oid, s, days, H, ppr) for s in range(n)], chunksize=1)
    ok = [o for o in out if o['ok']]
    print(f'{oid}: {len(ok)}/{n} trials completed {days:.0f} d (H={H}, ppr={ppr}) in {time.time()-t0:.0f}s; failures {[o["fail"] for o in out if not o["ok"]]}')
    if ok:
        py = np.array([o['per_year'] for o in ok]); allm = np.concatenate([o['dv'] for o in ok]); pr = np.concatenate([o['peri'] for o in ok])
        print(f'  SK dv per year: mean {py.mean():.2f} m/s, median {np.median(py):.2f}, 95th pct {np.percentile(py, 95):.2f}, max {py.max():.2f}')
        print(f'  per maneuver: median {np.median(allm)*100:.1f} cm/s, 95th {np.percentile(allm,95)*100:.1f} cm/s; perilune alt range {pr.min():.0f}..{pr.max():.0f} km')
    np.save(f'sk_{oid}_H{H}.npy', np.array(out, dtype=object), allow_pickle=True)
