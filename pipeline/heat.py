"""Planetary (non-solar) heat-load index: time-averaged view factor of a small sphere to Earth and Moon over one period."""
import numpy as np, numba as nb, pandas as pd, time, cr3bp as c
from cr3bp import dp
RE_ = 6378.137 / c.LU; RM_ = 1737.4 / c.LU
@nb.njit(cache=True)
def vf(r, R):
    x = R / r
    if x >= 1.0: return 0.5
    return 0.5 * (1.0 - np.sqrt(1.0 - x * x))
@nb.njit(cache=True)
def heat_one(s0, T, mu, tol):
    s = s0.copy(); n = np.empty(6); k = np.empty((7, 6)); t = 0.0; h = 1e-3
    aE = 0.0; aM = 0.0; mxM = 0.0; mxE = 0.0
    for _ in range(2000000):
        if t >= T: break
        if t + h > T: h = T - t
        e = dp(s, h, mu, k, n)
        if e <= tol:
            rE = np.sqrt((n[0] + mu) ** 2 + n[1] ** 2 + n[2] ** 2); rM = np.sqrt((n[0] - 1 + mu) ** 2 + n[1] ** 2 + n[2] ** 2)
            fE = vf(rE, RE_); fM = vf(rM, RM_)
            aE += fE * h; aM += fM * h; mxM = max(mxM, fM); mxE = max(mxE, fE)
            t += h
            for i in range(6): s[i] = n[i]
        h *= min(5.0, max(0.2, 0.9 * (tol / (e + 1e-300)) ** 0.2))
    return aE / T, aM / T, mxE, mxM
@nb.njit(cache=True, parallel=True)
def heat_all(S, T, mu, tol):
    out = np.empty((S.shape[0], 4))
    for i in nb.prange(S.shape[0]):
        a, b, cc, d = heat_one(S[i], T[i], mu, tol); out[i, 0] = a; out[i, 1] = b; out[i, 2] = cc; out[i, 3] = d
    return out
if __name__ == '__main__':
    D = pd.read_parquet('catalog.parquet')
    feas = (D.perilune_alt_km >= 100) & (D.perigee_alt_km >= 2000)
    ids = D.index[feas].values
    S = np.ascontiguousarray(D.loc[ids, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D.loc[ids, 'period'].values.copy()
    heat_all(S[:2], T[:2], c.MU, 1e-10); t0 = time.time()
    H = heat_all(S, T, c.MU, 1e-10); print('%.0fs' % (time.time() - t0))
    # flux at the source surface (W/m2), orbit- and lunar-phase-averaged: Earth OLR 239 + albedo 0.30*1361/4; Moon IR (1-0.12)*1361/4 + albedo 0.12*1361/4
    qE = 239.0 + 0.30 * 1361 / 4; qM = 0.88 * 1361 / 4 + 0.12 * 1361 / 4
    out = pd.DataFrame(H, index=ids, columns=['vfE', 'vfM', 'vfE_max', 'vfM_max'])
    out['q_planet'] = out.vfE * qE + out.vfM * qM          # W/m2 on a small sphere, averaged
    out['q_moon_peak_day'] = out.vfM_max * 1300.0           # worst case: over sunlit lunar surface
    out.to_parquet('heat.parquet')
    j = out.join(D[['branch']]); print(j.groupby('branch').q_planet.describe()[['min', '50%', 'max']].round(3).to_string())
