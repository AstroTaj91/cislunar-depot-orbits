"""Station-keeping Monte Carlo in the high-fidelity ephemeris model, unstable-mode cancellation about local ballistic references.
Every R revolutions a ballistic reference arc of H revolutions is converged (multiple shooting, free states and epochs)
starting from the navigation estimate. Each revolution, at apolune, the burn minimises the growth of the deviation from the
reference along its expanding directions over the next 2 revolutions (least squares on the singular directions of the STM
with singular value > 2). Navigation and execution errors as in e3.
Usage: python3 e4_sk.py <id> <trials> <days> [H] [R] [ppr]"""
import sys, time, numpy as np, pandas as pd
from multiprocessing import Pool
import ephem as E, cr3bp as c

P = E.tables(800); SH = E.SH; TOL = 1e-11; MU = c.MU; VU = E.LU / E.TU * 1e3
NAV_R, NAV_V = 1.0 / np.sqrt(3), 0.01 / np.sqrt(3)
EXE_MAG, EXE_ANG, EXE_FIX, DV_MIN = 0.01, np.radians(1.0), 1e-3, 5e-3

def fvec(t, x):
    d = np.empty(6); E.rhs(t, x, P, SH, True, False, d); return d

def seg(x, t0, t1):
    out = E.prop(np.concatenate([x, np.eye(6).ravel()]), t0, t1, P, SH, True, True, TOL)
    Phi = out[6:].reshape(6, 6); return out[:6], Phi, fvec(t1, out[:6]), -Phi @ fvec(t0, x)

def shoot(X, ts, maxit=40, tolc=2e-9):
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
        J = J[:, np.r_[0:nx, nx:nx + M]]; JJ = J @ J.T; f0 = np.linalg.norm(F); acc = False
        for _ in range(10):
            d = -J.T @ np.linalg.solve(JJ + lam * np.eye(JJ.shape[0]), F); t2 = ts + np.concatenate([[0.0], d[nx:]])
            if np.all(np.diff(t2) > 0):
                R2, F2 = resid(X + d[:nx].reshape(M + 1, 6), t2)
                if np.linalg.norm(F2) < f0: acc = True; break
            lam = max(lam * 8, 1e-12)
        if not acc: return X, ts, False
        lam /= 5; X = X + d[:nx].reshape(M + 1, 6); ts = t2; R, F = R2, F2
    return X, ts, np.abs(F).max() < tolc

def setup(oid, ppr):
    D = pd.read_parquet('catalog.parquet'); r = D.loc[oid]
    s0 = np.array([r.x, r.y, r.z, r.vx, r.vy, r.vz]); T = r.period; n = 4000; S = [s0]; s = s0.copy()
    for k in range(n): s = c.propagate(s, T / n, MU, 1e-13); S.append(s)
    S = np.array(S); tt = np.linspace(0, T, n + 1)
    rm = np.linalg.norm(S[:, :3] - np.array([1 - MU, 0, 0]), axis=1); w = rm ** -1.5
    cum = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(tt))]); cum /= cum[-1]
    return dict(S=S, tt=tt, cum=cum, T=T, ppr=ppr, tau_apo=tt[np.argmax(rm)])

def cr3bp_at(O, tau):
    tau = tau % O['T']; i = int(round(tau / O['T'] * (len(O['tt']) - 1)))
    return c.propagate(O['S'][i], tau - O['tt'][i], MU, 1e-13)

def guess(O, tau0, t0, H):
    T, ppr = O['T'], O['ppr']; c0 = np.interp(tau0 % T, O['tt'], O['cum'])
    cs = c0 + np.arange(H * ppr + 1) / ppr
    taus = np.array([np.floor(x) * T + np.interp(x - np.floor(x), O['cum'], O['tt']) for x in cs]); taus += tau0 - taus[0]
    ts = t0 + (taus - taus[0])
    return np.array([E.cr3bp_to_inertial(cr3bp_at(O, tau), t, P, MU, True) for tau, t in zip(taus, ts)]), ts

def match_phase(O, x, t):
    sr = E.inertial_to_rot(x, t, P, MU)
    d = np.linalg.norm(O['S'][:, :3] - sr[:3], axis=1) + 0.05 * np.linalg.norm(O['S'][:, 3:] - sr[3:], axis=1)
    return O['tt'][np.argmin(d)]

def build_ref(O, x, t, H):
    for h in (H, H - 1, 2):
        Xg, tsg = guess(O, match_phase(O, x, t), t, h); Xg[0] = x
        X, ts, ok = shoot(Xg, tsg)
        if ok: return X, ts
    return None

def ref_state(X, ts, t):
    k = min(np.searchsorted(ts, t, side='right') - 1, len(ts) - 2)
    return E.prop(X[k], ts[k], t, P, SH, True, False, TOL)

def trial(args):
    oid, seed, days, H, R, ppr = args
    rng = np.random.default_rng(seed); O = setup(oid, ppr); T = O['T']
    t = rng.uniform(0, 30 * 86400 / E.TU)
    x0 = E.cr3bp_to_inertial(cr3bp_at(O, O['tau_apo']), t, P, MU, True)
    ref = build_ref(O, x0, t, H)
    if ref is None: return dict(oid=oid, seed=seed, ok=False, dv=[], peri=[], fail='init', rebuilds=0)
    X, ts = ref; x = X[0].copy(); t_start = t; tend = t + days * 86400 / E.TU
    dvs, peris, nb, since = [], [], 1, 0
    while t < tend:
        est = x + np.concatenate([rng.normal(0, NAV_R / E.LU, 3), rng.normal(0, NAV_V / VU, 3)])
        if since >= R or t + 2.2 * T > ts[-1]:
            ref = build_ref(O, est, t, H)
            if ref is None: return dict(oid=oid, seed=seed, ok=False, dv=dvs, peri=peris, fail=f'rebuild {nb}', rebuilds=nb)
            X, ts = ref; nb += 1; since = 0
        xr = ref_state(X, ts, t); dlt = est - xr
        out = E.prop(np.concatenate([xr, np.eye(6).ravel()]), t, t + 2 * T, P, SH, True, True, TOL)
        Phi = out[6:].reshape(6, 6); U, S, Vt = np.linalg.svd(Phi)
        Uu = U[:, S > 2.0]
        A = Uu.T @ Phi[:, 3:]; b = -Uu.T @ (Phi @ dlt)
        dvn = np.linalg.lstsq(np.vstack([A, 1e-3 * np.eye(3)]), np.concatenate([b, np.zeros(3)]), rcond=None)[0]
        dv = dvn * VU; m = np.linalg.norm(dv)
        if m < DV_MIN: applied = np.zeros(3); m = 0.0
        else:
            ax = np.cross(dv, rng.normal(size=3)); ax /= np.linalg.norm(ax); ang = rng.normal(0, EXE_ANG)
            dvr = dv * np.cos(ang) + np.cross(ax, dv) * np.sin(ang)
            applied = dvr * (1 + rng.normal(0, EXE_MAG)) + rng.normal(0, EXE_FIX / np.sqrt(3), 3)
        x = x.copy(); x[3:] += applied / VU; dvs.append(m)
        tt_, Y = E.prop_dense(x, t, t + T, 400, P, SH, True, TOL)
        rr = np.linalg.norm(Y[:, :3], axis=1); peris.append(rr.min() * E.LU - 1737.4)
        if rr.min() * E.LU < 1737.4 + 50: return dict(oid=oid, seed=seed, ok=False, dv=dvs, peri=peris, fail=f'impact cycle {len(dvs)}', rebuilds=nb)
        x = Y[-1]; t = t + T; since += 1
    yrs = (t - t_start) * E.TU / 86400 / 365.25
    return dict(oid=oid, seed=seed, ok=True, dv=dvs, peri=peris, per_year=np.sum(dvs) / yrs, rebuilds=nb, fail='')

if __name__ == '__main__':
    oid, n, days = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    H = int(sys.argv[4]) if len(sys.argv) > 4 else 4; R = int(sys.argv[5]) if len(sys.argv) > 5 else 3; ppr = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    t0 = time.time()
    with Pool(2) as pool: out = pool.map(trial, [(oid, s, days, H, R, ppr) for s in range(n)], chunksize=1)
    ok = [o for o in out if o['ok']]
    print(f'{oid} H={H} R={R}: {len(ok)}/{n} trials held the orbit {days:.0f} d ({time.time()-t0:.0f}s); failures {[o["fail"] for o in out if not o["ok"]]}', flush=True)
    if ok:
        py = np.array([o['per_year'] for o in ok]); pr = np.concatenate([o['peri'] for o in ok]); allm = np.concatenate([o['dv'] for o in ok])
        print(f'  SK m/s per year: mean {py.mean():.2f}, median {np.median(py):.2f}, 95th {np.percentile(py, 95):.2f}, max {py.max():.2f} | per burn median {np.median(allm)*100:.1f} cm/s | perilune alt {pr.min():.0f}..{pr.max():.0f} km | rebuilds/trial {np.mean([o["rebuilds"] for o in ok]):.1f}', flush=True)
    np.save(f'sk4_{oid}_H{H}.npy', np.array(out, dtype=object), allow_pickle=True)
