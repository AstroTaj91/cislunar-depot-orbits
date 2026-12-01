"""Dense (48-phase) lander-leg sampling to resolve lander wait for NRHO vs axial L4 members (and L5 twins = return legs)."""
import time, numpy as np, pandas as pd, cr3bp as c
from cadence import phase_window
D = pd.read_parquet('catalog.parquet')
def gid(b,i): return int(D[(D.branch==b)&(D.idx==i)].index[0])
names = [('NRHO', 64788)] + [(f'axL4 {i}', gid('axial_L4',i)) for i in (6838, 6888, 6963)] + [(f'axL5 {i}', gid('axial_L5',i)) for i in (6838, 6888, 6963)]
ids = [x[1] for x in names]
S = np.ascontiguousarray(D.loc[ids, ['x','y','z','vx','vy','vz']].values); T = D.loc[ids,'period'].values.copy()
dirs = c.fib_sphere(32); mags = np.geomspace(0.02, 2.5, 11)/c.VU; cd = np.zeros((28,3)); spd = np.geomspace(0.05, 3.2, 13)/c.VU
rM = (1737.4+100)/c.LU; nph = 48; t0 = time.time(); k = c.VU*1e3
M = np.full((len(ids), nph+2, 13), np.nan)
for a in range(0, len(ids), 2):
    b = min(a+2, len(ids)); M[a:b] = c.legs_batch(S[a:b], T[a:b], nph, dirs, mags, cd, spd, 8*c.DAY, 1, rM, c.MU, 1e-9); print('legs', b, '%.0fs' % (time.time()-t0), flush=True)
M = c.polish_batch(S, T, nph, np.nan_to_num(M, nan=1e9), 8.5*c.DAY, 1, rM, c.MU, 1e-12)
np.savez('wait48.npz', ids=np.array(ids), M=M)
for (nm, i), m in zip(names, M):
    cost = np.where(m[:nph,0] < 1e8, m[:nph,0]*k, 1e6); Td = D.loc[i,'period_d']
    best = cost.min(); ok = cost <= best + 100
    mm = np.concatenate([ok, ok]); run = mx = 0
    for v in mm: run = 0 if v else run+1; mx = max(mx, run)
    print(f"{nm:10s} M_min {best:6.1f} m/s | phases within 100 m/s: {ok.sum():2d}/48 | max wait {min(mx,nph)/nph*Td:4.2f} d (grid {Td/nph:.2f} d) | period {Td:.2f} d")
