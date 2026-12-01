import sys, time, numpy as np, pandas as pd, cr3bp as c
TAG = sys.argv[1]
Z = np.load('legs_%s.npz' % TAG); n = int(Z['done']); ids = Z['ids'][:n]
D = pd.read_parquet('catalog.parquet')
S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
rE = (6378.137 + 200) / c.LU; rM = (1737.4 + 100) / c.LU; t0 = time.time(); k = c.VU * 1e3
E = c.polish_batch(S, T, 12, Z['E'][:n], 8.5 * c.DAY, 0, rE, c.MU, 1e-12); print('E polished %.0fs' % (time.time() - t0), flush=True)
M = c.polish_batch(S, T, 12, Z['M'][:n], 8.5 * c.DAY, 1, rM, c.MU, 1e-12); print('M polished %.0fs' % (time.time() - t0), flush=True)
for nm, A, B in (('Earth legs', Z['E'][:n], E), ('Lunar legs', Z['M'][:n], M)):
    had = A[:, :, 0] < 1e8; ok = B[:, :, 0] < 1e8
    d = (B[:, :, 0] - A[:, :, 0])[had & ok] * k
    print('%s: %d stored, %d re-converged (%.1f%%) | cost change m/s: median %.2f, 5th %.1f, 95th %.1f, max|.| %.0f' % (nm, had.sum(), (had & ok).sum(), 100 * (had & ok).sum() / had.sum(), np.median(d), np.quantile(d, .05), np.quantile(d, .95), np.abs(d).max()))
np.savez('legs_%sP.npz' % TAG, ids=ids, E=E, M=M, done=n)
