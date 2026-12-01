"""Dense scoring of the axial L4 family end (perilune 300-3000 km) plus L5 twins (lander legs for the return trip). Resumable by stage."""
import os, time, numpy as np, cr3bp as c, flyby as f
from base import D
idx = list(range(6713, 6964, 25)) + [6976, 6988]
L4 = [int(D[(D.branch=='axial_L4')&(D.idx==i)].index[0]) for i in idx]
L5 = [int(D[(D.branch=='axial_L5')&(D.idx==i)].index[0]) for i in idx]
ids = L4 + L5; print('orbits', len(ids), flush=True)
S = np.ascontiguousarray(D.loc[ids, ['x','y','z','vx','vy','vz']].values); T = D.loc[ids,'period'].values.copy()
dirs = c.fib_sphere(32); mags = np.geomspace(0.02, 2.5, 11)/c.VU; cd = np.zeros((28,3)); spd = np.geomspace(0.05, 3.2, 13)/c.VU; nph = 12
rE = (6378.137+200)/c.LU; rM = (1737.4+100)/c.LU; t0 = time.time()
if not os.path.exists('legs_axP.npz'):
    E = np.full((len(ids), 14, 13), np.nan); M = E.copy()
    for a in range(0, len(ids), 2):
        b = min(a+2, len(ids))
        if a < len(L4): E[a:b] = c.legs_batch(S[a:b], T[a:b], nph, dirs, mags, cd, spd, 8*c.DAY, 0, rE, c.MU, 1e-9)
        M[a:b] = c.legs_batch(S[a:b], T[a:b], nph, dirs, mags, cd, spd, 8*c.DAY, 1, rM, c.MU, 1e-9)
        print('legs %d/%d %.0fs' % (b, len(ids), time.time()-t0), flush=True)
    E[len(L4):] = 1e9
    Ep = c.polish_batch(S, T, 12, np.nan_to_num(E, nan=1e9), 8.5*c.DAY, 0, rE, c.MU, 1e-12)
    Mp = c.polish_batch(S, T, 12, np.nan_to_num(M, nan=1e9), 8.5*c.DAY, 1, rM, c.MU, 1e-12)
    np.savez('legs_axP.npz', ids=np.array(ids), E=Ep, M=Mp, done=len(ids)); print('polished %.0fs' % (time.time()-t0), flush=True)
G = (c.fib_sphere(18), (np.geomspace(0.02,1.6,8)/c.VU)[:,None], np.zeros((12,3)), (np.geomspace(0.3,3.3,8)/c.VU)[:,None])
n4 = len(L4); F = np.full((n4, 8, 13), np.nan); start = 0
if os.path.exists('fb_ax.npz'):
    Z = np.load('fb_ax.npz'); F = Z['F'].copy(); start = int(Z['done'])
for a in range(start, n4, 2):
    b = min(a+2, n4)
    F[a:b] = f.flyby_batch(S[a:b], T[a:b], 6, c.fib_sphere(32), np.geomspace(0.03,1.0,8)/c.VU, 8.5*c.DAY, 6.0*c.DAY, rE, rM, c.MU, 1e-9, 12, G, False)
    np.savez('fb_ax.npz', ids=np.array(L4), F=F, done=b); print('fb %d/%d %.0fs' % (b, n4, time.time()-t0), flush=True)
print('ALL DONE', flush=True)
