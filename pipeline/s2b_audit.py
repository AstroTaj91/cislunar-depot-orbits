"""Convergence audit: re-solve a subset with a denser, randomly rotated search grid."""
import time, numpy as np, pandas as pd, cr3bp as c
from base import BASE, D
R = pd.read_parquet('ranked_main.parquet'); rng = np.random.default_rng(11)
top = list(R.sort_values('logistics_dv12').head(12).index)
rnd = list(rng.choice(R.index.values, 34, replace=False))
ids = list(dict.fromkeys(list(BASE.values()) + top + rnd)); print('orbits', len(ids), flush=True)
S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
dirs = c.fib_sphere(56) @ q.T; mags = np.geomspace(0.015, 2.6, 15) / c.VU; cd = np.zeros((44, 3)); spd = np.geomspace(0.04, 3.3, 17) / c.VU; nph = 12
rE = (6378.137 + 200) / c.LU; rM = (1737.4 + 100) / c.LU
E = np.full((len(ids), nph + 2, 13), np.nan); M = E.copy(); t0 = time.time()
for a in range(0, len(ids), 10):
    b = min(a + 10, len(ids))
    E[a:b] = c.legs_batch(S[a:b], T[a:b], nph, dirs, mags, cd, spd, 8 * c.DAY, 0, rE, c.MU, 1e-9)
    M[a:b] = c.legs_batch(S[a:b], T[a:b], nph, dirs, mags, cd, spd, 8 * c.DAY, 1, rM, c.MU, 1e-9)
    np.savez('legs_audit.npz', ids=np.array(ids), E=E, M=M, done=b); print('done', b, '%.0fs' % (time.time() - t0), flush=True)
