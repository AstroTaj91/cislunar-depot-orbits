"""Three-burn tanker legs for every sampled orbit (fast mode), skipping those already in fb_main.npz. Resumable."""
import os, time, numpy as np, pandas as pd, cr3bp as c, flyby as f
from base import D
B = np.load('legs_finalP.npz'); allids = [int(x) for x in B['ids']]
done_ids = set()
if os.path.exists('fb_main.npz'):
    Z = np.load('fb_main.npz'); done_ids = set(int(x) for x in Z['ids'][:int(Z['done'])])
ids = [i for i in allids if i not in done_ids]; print('orbits', len(ids), 'skipping', len(done_ids), flush=True)
S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
dirs = c.fib_sphere(40); mags = np.geomspace(0.03, 1.0, 9) / c.VU
G = (c.fib_sphere(20), (np.geomspace(0.02, 1.6, 8) / c.VU)[:, None], np.zeros((14, 3)), (np.geomspace(0.3, 3.3, 9) / c.VU)[:, None])
rE = (6378.137 + 200) / c.LU; rmin = (1737.4 + 100) / c.LU
CH = max(4, (os.cpu_count() or 4) // 2)
F = np.full((len(ids), 14, 13), np.nan); start = 0; t0 = time.time()
if os.path.exists('fb_all.npz'):
    Z = np.load('fb_all.npz')
    if [int(x) for x in Z['ids']] == ids: F = Z['F']; start = int(Z['done']); print('resuming at', start, flush=True)
for a in range(start, len(ids), CH):
    b = min(a + CH, len(ids))
    F[a:b] = f.flyby_batch(S[a:b], T[a:b], 12, dirs, mags, 8.5 * c.DAY, 6.0 * c.DAY, rE, rmin, c.MU, 1e-9, 16, G, False)
    np.savez('fb_all.npz', ids=np.array(ids), F=F, done=b); print('done %d/%d %.0fs' % (b, len(ids), time.time() - t0), flush=True)
