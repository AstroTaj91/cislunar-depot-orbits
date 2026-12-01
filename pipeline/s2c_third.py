"""Third independent search (new grid rotation, corrected periapsis logic) for the finalists and baselines."""
import time, numpy as np, pandas as pd, cr3bp as c
from base import BASE, D
R = pd.read_parquet('ranked_main.parquet'); rng = np.random.default_rng(23)
ids = list(dict.fromkeys(list(BASE.values()) + list(R.sort_values('logistics_dv12').head(30).index) + list(R[R.pareto].index))); print('orbits', len(ids), flush=True)
S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
dirs = c.fib_sphere(44) @ q.T; mags = np.geomspace(0.015, 2.6, 13) / c.VU; cd = np.zeros((36, 3)); spd = np.geomspace(0.04, 3.3, 15) / c.VU; nph = 12
rE = (6378.137 + 200) / c.LU; rM = (1737.4 + 100) / c.LU; t0 = time.time()
E = c.legs_batch(S, T, nph, dirs, mags, cd, spd, 8.5 * c.DAY, 0, rE, c.MU, 1e-9); print('E %.0fs' % (time.time() - t0), flush=True)
M = c.legs_batch(S, T, nph, dirs, mags, cd, spd, 8.5 * c.DAY, 1, rM, c.MU, 1e-9); print('M %.0fs' % (time.time() - t0), flush=True)
np.savez('legs_third.npz', ids=np.array(ids), E=E, M=M, done=len(ids))
