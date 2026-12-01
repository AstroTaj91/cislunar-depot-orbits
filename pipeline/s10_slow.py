"""High-precision three-burn re-solve (slow mode, more candidates, rotated grid) for the finalists listed in finalists.txt."""
import os, time, numpy as np, cr3bp as c, flyby as f
from base import D
ids = [int(x) for x in open('finalists.txt').read().split()]; print('orbits', len(ids), flush=True)
S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
rng = np.random.default_rng(7); q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
dirs = c.fib_sphere(56) @ q.T; mags = np.geomspace(0.03, 1.1, 11) / c.VU
G = (c.fib_sphere(28) @ q.T, (np.geomspace(0.02, 1.6, 10) / c.VU)[:, None], np.zeros((18, 3)), (np.geomspace(0.3, 3.3, 11) / c.VU)[:, None])
rE = (6378.137 + 200) / c.LU; rmin = (1737.4 + 100) / c.LU
CH = max(4, (os.cpu_count() or 4) // 2); F = np.full((len(ids), 14, 13), np.nan); start = 0; t0 = time.time()
if os.path.exists('fb_slow.npz'):
    Z = np.load('fb_slow.npz')
    if [int(x) for x in Z['ids']] == ids: F = Z['F']; start = int(Z['done'])
for a in range(start, len(ids), CH):
    b = min(a + CH, len(ids))
    F[a:b] = f.flyby_batch(S[a:b], T[a:b], 12, dirs, mags, 8.5 * c.DAY, 6.0 * c.DAY, rE, rmin, c.MU, 1e-9, 24, G, True)
    np.savez('fb_slow.npz', ids=np.array(ids), F=F, done=b); print('done %d/%d %.0fs' % (b, len(ids), time.time() - t0), flush=True)
