"""Coarse three-burn pass (8 phases) for orbits whose lower bound could still lower a perilune-class minimum. Resumable."""
import os, time, numpy as np, cr3bp as c, flyby as f
from base import D
ids = [int(x) for x in open('todo_bound.txt').read().split()]; print('orbits', len(ids), flush=True)
S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
dirs = c.fib_sphere(32); mags = np.geomspace(0.03, 1.0, 8) / c.VU
G = (c.fib_sphere(18), (np.geomspace(0.02, 1.6, 8) / c.VU)[:, None], np.zeros((12, 3)), (np.geomspace(0.3, 3.3, 8) / c.VU)[:, None])
rE = (6378.137 + 200) / c.LU; rmin = (1737.4 + 100) / c.LU
F = np.full((len(ids), 8, 13), np.nan); start = 0; t0 = time.time()
if os.path.exists('fb_bound.npz'):
    Z = np.load('fb_bound.npz')
    if [int(x) for x in Z['ids']] == ids: F = Z['F']; start = int(Z['done']); print('resuming', start, flush=True)
for a in range(start, len(ids), 2):
    b = min(a + 2, len(ids))
    F[a:b] = f.flyby_batch(S[a:b], T[a:b], 6, dirs, mags, 8.5 * c.DAY, 6.0 * c.DAY, rE, rmin, c.MU, 1e-9, 12, G, False)
    np.savez('fb_bound.npz', ids=np.array(ids), F=F, done=b); print('done %d/%d %.0fs' % (b, len(ids), time.time() - t0), flush=True)
