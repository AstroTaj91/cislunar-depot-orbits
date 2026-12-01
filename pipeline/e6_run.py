import sys, numpy as np, pandas as pd, time
from multiprocessing import Pool
import e6_mindv as M, ephem as E
oid, days, mu, maxit = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
t00 = float(sys.argv[5]) * 86400 / E.TU if len(sys.argv) > 5 else 0.0
D = pd.read_parquet('catalog.parquet'); T = D.loc[oid].period; nrev = int(round(days * 86400 / E.TU / T))
X0, ts0, apo, r = M.guess(oid, nrev, 12, t00)
man = np.zeros(len(ts0), bool); man[apo::12] = True; man[0] = False
t1 = time.time()
with Pool(2) as pool:
    X, ts, dv, cg = M.optimise(X0.copy(), ts0.copy(), X0, man, mu, pool, maxit=maxit, log=lambda m: print(m, flush=True))
dev = np.linalg.norm(X[:, :3] - X0[:, :3], axis=1) * E.LU; yrs = (ts[-1] - ts[0]) * E.TU / 86400 / 365.25
rmin = []
for k in range(len(ts) - 1):
    _, Y = E.prop_dense(X[k], ts[k], ts[k + 1], 60, M.P, M.SH, True, M.TOL); rmin.append(np.linalg.norm(Y[:, :3], axis=1).min() * E.LU - 1737.4)
rmin = np.array(rmin).reshape(nrev, 12).min(1)
print(f'RESULT {oid} {r.branch} {int(r.idx)} {nrev} revs {nrev*r.period_d:.0f} d mu {mu}: dv {dv.sum():.4f} m/s = {dv.sum()/yrs:.2f} m/s/yr; burns {np.round(dv,3).tolist()}; deviation median {np.median(dev):.0f} max {dev.max():.0f} km; perilune {rmin.min():.0f}..{rmin.max():.0f} km; gap {cg*E.LU:.1e} km; {time.time()-t1:.0f}s', flush=True)
np.savez(f'mindv_{oid}_{int(days)}_{mu:g}.npz', X=X, ts=ts, dv=dv, X0=X0)
