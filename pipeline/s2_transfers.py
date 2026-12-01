"""Stage 2: Earth-access and polar-LLO-access legs for a stratified sample of every family branch."""
import sys, time, numpy as np, pandas as pd, cr3bp as c
from base import BASE, D
NPER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
TAG = sys.argv[3] if len(sys.argv) > 3 else 'main'
SKIP = {'halo_L1_N', 'halo_L2_N', 'halo_L3_N', 'butterfly_N', 'dragonfly_N'}   # mirror images in z: identical transfer costs
feas = (D.perilune_alt_km >= 100) & (D.perigee_alt_km >= 2000)
ids = []
rng = np.random.default_rng(SEED)
for br, g in D[feas].groupby('branch'):
    if br in SKIP: continue
    ix = g.index.values
    if SEED == 0:
        pick = ix[np.round(np.linspace(0, len(ix) - 1, NPER)).astype(int)]
    else:
        pick = rng.choice(ix, NPER, replace=False)
    ids += list(pick)
if SEED == 0: ids = list(BASE.values()) + ids
ids = list(dict.fromkeys(ids))
print('orbits', len(ids), flush=True)
S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
dirs = c.fib_sphere(32); mags = np.geomspace(0.02, 2.5, 11) / c.VU; cd = np.zeros((28, 3)); spd = np.geomspace(0.05, 3.2, 13) / c.VU; nph = 12
if SEED:   # rotate the direction grid for independent re-runs
    q, _ = np.linalg.qr(rng.normal(size=(3, 3))); dirs = dirs @ q.T
rE = (6378.137 + 200) / c.LU; rM = (1737.4 + 100) / c.LU
E = np.full((len(ids), nph + 2, 13), np.nan); M = E.copy()
t0 = time.time(); CH = 20
for a in range(0, len(ids), CH):
    b = min(a + CH, len(ids))
    E[a:b] = c.legs_batch(S[a:b], T[a:b], nph, dirs, mags, cd, spd, 8 * c.DAY, 0, rE, c.MU, 1e-9)
    M[a:b] = c.legs_batch(S[a:b], T[a:b], nph, dirs, mags, cd, spd, 8 * c.DAY, 1, rM, c.MU, 1e-9)
    np.savez('legs_%s.npz' % TAG, ids=np.array(ids), E=E, M=M, done=b)
    print('done %d/%d  %.0fs' % (b, len(ids), time.time() - t0), flush=True)
