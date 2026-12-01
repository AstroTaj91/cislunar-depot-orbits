"""Deterministic minimum-delta-v maintenance in the high-fidelity ephemeris model.
Multiple shooting over N revolutions (12 patch points per revolution, dense near perilune, free states and epochs, first
epoch fixed). Position continuity everywhere; velocity continuity everywhere except at one maneuver node per revolution
(the apolune patch point), where a velocity jump (impulsive burn) is allowed. We minimise
    sum |dv_j|^2  +  mu * sum_k |r_k - r_k(nominal)|^2
subject to the continuity constraints, by Gauss-Newton steps on the KKT system. mu sets how tightly the trajectory is held
near the nominal (simplified-model) shape; sweeping it gives maintenance cost versus allowed deviation.
Usage: python3 e6_mindv.py <id> <days> <mu list comma> [T0DAYS]"""
import sys, time, numpy as np, pandas as pd
from multiprocessing import Pool
import ephem as E, cr3bp as c

P = E.tables(800); SH = E.SH; TOL = 1e-12; MU = c.MU; VU = E.LU / E.TU * 1e3

def fvec(t, x):
    d = np.empty(6); E.rhs(t, x, P, SH, True, False, d); return d

def seg(args):
    x, t0, t1 = args
    out = E.prop(np.concatenate([x, np.eye(6).ravel()]), t0, t1, P, SH, True, True, TOL)
    Phi = out[6:].reshape(6, 6); return out[:6], Phi, fvec(t1, out[:6]), -Phi @ fvec(t0, x)

def guess(oid, nrev, ppr, t00):
    D = pd.read_parquet('catalog.parquet'); r = D.loc[oid]; s0 = np.array([r.x, r.y, r.z, r.vx, r.vy, r.vz]); T = r.period
    tt = np.linspace(0, T, 4001); S = [s0]; s = s0.copy()
    for k in range(4000): s = c.propagate(s, T / 4000, MU, 1e-13); S.append(s)
    S = np.array(S); rm = np.linalg.norm(S[:, :3] - np.array([1 - MU, 0, 0]), axis=1); w = rm ** -1.5
    cum = np.concatenate([[0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(tt))])
    tk = np.interp(np.linspace(0, cum[-1], ppr + 1), cum, tt)[:-1]
    pts = [s0] + [c.propagate(s0, tk[k], MU, 1e-13) for k in range(1, ppr)]
    apo = int(np.argmax([np.linalg.norm(p[:3] - np.array([1 - MU, 0, 0])) for p in pts]))
    ts = np.concatenate([n * T + tk for n in range(nrev)] + [[nrev * T]]) + t00
    X = np.array([E.cr3bp_to_inertial(pts[k % ppr], ts[k], P, MU, True) for k in range(nrev * ppr + 1)])
    return X, ts, apo, r

def optimise(X, ts, X0, man, mu, pool, maxit=40, log=print):
    """man: boolean array over patch points 1..M; True where a velocity jump is allowed (node k+1 of segment k)."""
    M = len(ts) - 1; nx = 6 * (M + 1); nv = nx + M; delta = 1e-10
    def evaluate(X, ts):
        R = pool.map(seg, [(X[k], ts[k], ts[k + 1]) for k in range(M)])
        F = np.concatenate([R[k][0] - X[k + 1] for k in range(M)]); return R, F
    obj_rows = np.array([6 * k + 3 + i for k in range(M) if man[k + 1] for i in range(3)], dtype=int)
    con_rows = np.setdiff1d(np.arange(6 * M), obj_rows)
    pos_idx = np.array([6 * k + i for k in range(M + 1) for i in range(3)])
    def merit(F, X):
        return np.sum(F[obj_rows] ** 2) + mu * np.sum((X[:, :3] - X0[:, :3]) ** 2) + 1e12 * np.sum(F[con_rows] ** 2)
    R, F = evaluate(X, ts)
    def jac(R):
        J = np.zeros((6 * M, nv))
        for k in range(M):
            r = slice(6 * k, 6 * k + 6); J[r, 6*k:6*k+6] = R[k][1]; J[r, 6*k+6:6*k+12] = -np.eye(6); J[r, nx + k] = R[k][2]
            if k >= 1: J[r, nx + k - 1] = R[k][3]
        return J
    def restore(X, ts, R, F, iters=15):
        lam = 0.0
        for it in range(iters):
            cv = F[con_rows]
            if np.abs(cv).max() < 1e-9: return X, ts, R, F, True
            C = jac(R)[con_rows]; CC = C @ C.T; f0 = np.linalg.norm(cv); acc = False
            for _ in range(12):
                d = -C.T @ np.linalg.solve(CC + lam * np.eye(CC.shape[0]), cv)
                t2 = ts + np.concatenate([[0.0], d[nx:]])
                if np.all(np.diff(t2) > 0):
                    R2, F2 = evaluate(X + d[:nx].reshape(M + 1, 6), t2)
                    if np.linalg.norm(F2[con_rows]) < f0: acc = True; break
                lam = max(lam * 8, 1e-12)
            if not acc: return X, ts, R, F, False
            lam /= 5; X = X + d[:nx].reshape(M + 1, 6); ts = t2; R, F = R2, F2
        return X, ts, R, F, np.abs(F[con_rows]).max() < 1e-9
    def objective(X, F):
        return np.sum(F[obj_rows] ** 2) + mu * np.sum((X[:, :3] - X0[:, :3]) ** 2)
    X, ts, R, F, ok = restore(X, ts, R, F, 60)
    log(f'   feasible={ok}: gap {np.abs(F[con_rows]).max()*E.LU:.2e} km, dv {(np.linalg.norm(F[obj_rows].reshape(-1,3),axis=1)*VU).sum():.3f} m/s')
    for it in range(maxit):
        J = jac(R); A = J[obj_rows]; a = F[obj_rows]; C = J[con_rows]; cvec = F[con_rows]
        H = A.T @ A + delta * np.eye(nv); g = A.T @ a
        H[pos_idx, pos_idx] += mu; g[pos_idx] += mu * (X[:, :3] - X0[:, :3]).ravel()
        K = np.block([[H, C.T], [C, np.zeros((len(con_rows), len(con_rows)))]])
        d = np.linalg.solve(K, np.concatenate([-g, -cvec]))[:nv]
        f0 = objective(X, F); a_ = 1.0; acc = False
        for _ in range(8):
            t2 = ts + a_ * np.concatenate([[0.0], d[nx:]])
            if np.all(np.diff(t2) > 0):
                X2 = X + a_ * d[:nx].reshape(M + 1, 6); R2, F2 = evaluate(X2, t2)
                X2, t2, R2, F2, feas = restore(X2, t2, R2, F2)
                if feas and objective(X2, F2) < f0: acc = True; break
            a_ *= 0.5
        if not acc: break
        rel = (f0 - objective(X2, F2)) / f0
        X, ts, R, F = X2, t2, R2, F2
        log(f'   it {it}: step {a_:.3g}, dv {(np.linalg.norm(F[obj_rows].reshape(-1,3),axis=1)*VU).sum():.4f} m/s, rel gain {rel:.2e}')
        if rel < 1e-5: break
    dv = np.linalg.norm(F[obj_rows].reshape(-1, 3), axis=1) * VU
    return X, ts, dv, np.abs(F[con_rows]).max()

if __name__ == '__main__':
    oid, days = int(sys.argv[1]), float(sys.argv[2]); mus = [float(m) for m in sys.argv[3].split(',')]
    t00 = float(sys.argv[4]) * 86400 / E.TU if len(sys.argv) > 4 else 0.0; ppr = 12
    D = pd.read_parquet('catalog.parquet'); T = D.loc[oid].period
    nrev = int(round(days * 86400 / E.TU / T)); X0, ts0, apo, r = guess(oid, nrev, ppr, t00)
    man = np.zeros(len(ts0), bool); man[apo::ppr] = True; man[0] = False
    print(f'{oid} {r.branch} {int(r.idx)}: {nrev} revs ({nrev*r.period_d:.0f} d), {man.sum()} burn nodes', flush=True)
    X, ts = X0.copy(), ts0.copy(); out = []
    with Pool(2) as pool:
        for mu in mus:                                   # continuation from tight to loose anchoring
            t1 = time.time(); X, ts, dv, cg = optimise(X, ts, X0, man, mu, pool, log=lambda m: None)
            dev = np.linalg.norm(X[:, :3] - X0[:, :3], axis=1) * E.LU
            rmin = []
            for k in range(len(ts) - 1):
                if (k % ppr) in (0, ppr - 1) or True:
                    _, Y = E.prop_dense(X[k], ts[k], ts[k + 1], 60, P, SH, True, TOL); rmin.append(np.linalg.norm(Y[:, :3], axis=1).min() * E.LU - 1737.4)
            rmin = np.array(rmin).reshape(nrev, ppr).min(1)
            yrs = (ts[-1] - ts[0]) * E.TU / 86400 / 365.25
            out.append(dict(mu=mu, dv_total=dv.sum(), dv_per_year=dv.sum() / yrs, dv_max=dv.max(), dev_med=np.median(dev), dev_max=dev.max(), gap=cg * E.LU, peri_min=rmin.min(), peri_max=rmin.max()))
            print(f'  mu {mu:g}: dv {dv.sum():.3f} m/s total = {dv.sum()/yrs:.2f} m/s/yr (largest burn {dv.max():.3f}); deviation from nominal median {np.median(dev):.0f} km, max {dev.max():.0f} km; perilune alt {rmin.min():.0f}..{rmin.max():.0f} km; gap {cg*E.LU:.1e} ({time.time()-t1:.0f}s)', flush=True)
    pd.DataFrame(out).to_csv(f'mindv_{oid}_{int(days)}d_{int(t00*E.TU/86400)}.csv', index=False)
