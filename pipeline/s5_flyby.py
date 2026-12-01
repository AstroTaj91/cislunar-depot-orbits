import sys, time, numpy as np, pandas as pd, cr3bp as c, flyby as f
from base import BASE, D
R = pd.read_parquet('ranked_final.parquet')
best_fam = list(R.loc[R.groupby('branch').logistics_dv12.idxmin()].index)
top = list(R.sort_values('logistics_dv12').head(15).index); par = list(R[R.pareto].index)
ids = list(dict.fromkeys(list(BASE.values()) + top + best_fam + par)); print('orbits', len(ids), flush=True)
S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
dirs = c.fib_sphere(40); mags = np.geomspace(0.03, 1.0, 9) / c.VU
G = (c.fib_sphere(20), (np.geomspace(0.02, 1.6, 8) / c.VU)[:, None], np.zeros((14, 3)), (np.geomspace(0.3, 3.3, 9) / c.VU)[:, None])
rE = (6378.137 + 200) / c.LU; rmin = (1737.4 + 100) / c.LU
import os
F = np.full((len(ids), 14, 13), np.nan); start = 0; t0 = time.time()
if os.path.exists('fb_main.npz'):
    Z = np.load('fb_main.npz')
    if list(Z['ids']) == ids: F = Z['F']; start = int(Z['done']); print('resuming at', start, flush=True)
for a in range(start, len(ids), 4):
    b = min(a + 4, len(ids))
    F[a:b] = f.flyby_batch(S[a:b], T[a:b], 12, dirs, mags, 8.5 * c.DAY, 6.0 * c.DAY, rE, rmin, c.MU, 1e-9, 16, G)
    np.savez('fb_main.npz', ids=np.array(ids), F=F, done=b); print('done %d/%d %.0fs' % (b, len(ids), time.time() - t0), flush=True)
