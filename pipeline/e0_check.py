import numpy as np, time, ephem as E
P = E.tables(800); SH = E.SH
rE = np.empty(3); vE = np.empty(3); rS = np.empty(3); R = np.empty((3, 3))
ds, lon, lat, sund = [], [], [], []
for d in np.arange(0, 730, 0.5):
    t = d * 86400 / E.TU; E.bodies(t, P, rE, vE, rS, R)
    ds.append(np.linalg.norm(rE) * E.LU); sund.append(np.linalg.norm(rS) * E.LU / E.AU)
    p = R @ rE; lon.append(np.degrees(np.arctan2(p[1], p[0]))); lat.append(np.degrees(np.arcsin(p[2] / np.linalg.norm(p))))
print('Earth-Moon km min %.0f max %.0f | Sun dist AU %.4f..%.4f' % (min(ds), max(ds), min(sund), max(sund)))
print('Earth seen in Moon PA frame: lon %.1f..%.1f deg, lat %.1f..%.1f deg' % (min(lon), max(lon), min(lat), max(lat)))
print('mu check: mM/(mM+mE)=%.6f vs CR3BP 0.012151' % (E.mM / (E.mM + E.mE)), 'mE+mM nondim %.5f' % (E.mM + E.mE))
# harmonic acceleration magnitude relative to central at 100 km altitude over pole vs equator
a0 = np.empty(3); a1 = np.empty(3)
for alt in (100, 350, 1500):
    r = np.array([0, 0, (1737.4 + alt) / E.LU]); r = R.T @ r
    E.accel(0.0, r, P, SH, False, a1); E.accel(0.0, r, P, SH[:0], False, a0)
    print('alt %4d km: harmonic/central accel = %.2e' % (alt, np.linalg.norm(a1 - a0) / (E.mM / np.linalg.norm(r)**2)))
s = np.array([0.0, 0, (1737.4 + 1000) / E.LU, 0, 0, 0]); t0 = time.time()
E.prop(np.r_[s[:3], 0.3, 0, 0], 0.0, 1.0, P, SH, True, False, 1e-12); t1 = time.time()
E.prop(np.r_[s[:3], 0.3, 0, 0], 0.0, 1.0, P, SH, True, False, 1e-12); print('compile %.1fs, prop 4.3 days %.3fs' % (t1 - t0, time.time() - t1))
