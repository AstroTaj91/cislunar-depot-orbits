import numpy as np, pandas as pd
from s6_sync import *
from base import BASE
B = np.load('legs_finalP.npz'); bi = list(B['ids'])
F1 = np.load('fb_test.npy'); F2 = np.load('fb_test2.npy'); fi = list(BASE.values()) + [171992]
F = np.where((F2[:, :, 0] < F1[:, :, 0])[:, :, None], F2, F1); src = [('2', bi, B['E']), ('3', fi, F)]
incs = np.arange(26.0, 60.01, 0.5); alts = np.arange(200, 601, 25)
# window spacing for each LEO plane
mu, R, J2 = 398600.4418, 6378.137, 1.08263e-3
def spacing(inc, alt):
    a = R + alt; n = np.sqrt(mu / a ** 3); Od = abs(-1.5 * n * J2 * (R / a) ** 2 * np.cos(np.radians(inc)) * 86400 * 180 / np.pi)
    return 180.0 / (360 / 27.321661 + Od)
SP = np.array([[spacing(i, a) for a in alts] for i in incs])
print('window spacing range %.2f - %.2f d' % (SP.min(), SP.max()))
nm = ['NRHO 9:2', 'DRO 70k', 'L2 halo 14.3', 'L1 halo 12', '3:1 res']
for name, i in zip(nm, fi):
    g = np.load('sync_grid_%d.npy' % i); T = D.loc[i, 'period_d']; r = (SP / T).ravel(); v = g.ravel()
    o = np.argsort(r); r = r[o]; v = v[o]
    # bin by ratio
    bins = np.linspace(r.min(), r.max(), 25); idx = np.digitize(r, bins)
    prof = [(bins[j - 1], v[idx == j].mean(), v[idx == j].max()) for j in range(1, len(bins)) if (idx == j).any()]
    print('\n%s (T %.2f d): ratio spacing/T -> mean, max arrivals/yr' % (name, T))
    print('  ' + '  '.join('%.3f:%.1f/%.1f' % p for p in prof))
