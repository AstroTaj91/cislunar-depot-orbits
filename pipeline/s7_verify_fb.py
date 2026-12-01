"""Independent re-integration (SciPy DOP853, rtol 1e-12) of the best three-burn tanker leg of each orbit."""
import sys, numpy as np, pandas as pd, cr3bp as c
from scipy.integrate import solve_ivp
FN = sys.argv[1] if len(sys.argv) > 1 else 'fb_main.npz'
Z = np.load(FN); ids = list(Z['ids']); F = Z['F']; n = int(Z['done'])
D = pd.read_parquet('catalog.parquet'); mu = c.MU; k = c.VU * 1e3
rE = (6378.137 + 200) / c.LU
def rhs(t, s):
    x, y, z, vx, vy, vz = s
    d = ((x + mu) ** 2 + y * y + z * z) ** 1.5; r = ((x - 1 + mu) ** 2 + y * y + z * z) ** 1.5
    return [vx, vy, vz, 2 * vy + x - (1 - mu) * (x + mu) / d - mu * (x - 1 + mu) / r, -2 * vx + y - (1 - mu) * y / d - mu * y / r, -(1 - mu) * z / d - mu * z / r]
def peri(x0, T, bx):
    ev = lambda t, s: (s[0] - bx) * s[3] + s[1] * s[4] + s[2] * s[5]
    sol = solve_ivp(rhs, [0, T], x0, method='DOP853', rtol=1e-12, atol=1e-13, events=ev)
    if len(sol.t_events[0]) == 0: return None
    se = sol.y_events[0]; r = np.sqrt((se[:, 0] - bx) ** 2 + se[:, 1] ** 2 + se[:, 2] ** 2); q = np.argmin(r)
    return r[q], sol.t_events[0][q], se[q]
rows = []
for a in range(n):
    i = ids[a]; L = F[a]; ok = np.isfinite(L[:, 0]) & (L[:, 0] < 1e8)
    if not ok.any(): continue
    j = int(np.argmin(np.where(ok, L[:, 0], np.inf))); b = L[j]
    s0 = D.loc[i, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values.astype(float); T = D.loc[i, 'period']
    s = c.special_phases(s0, T, F.shape[1] - 2, mu)[0][j]
    x = s.copy(); x[3:] = s[3:] - b[9:12]
    p1 = peri(x, -(b[4] + 0.2), 1 - mu)
    if p1 is None: rows.append((i, np.nan, np.nan, np.nan, np.nan)); continue
    rm, t1, st = p1
    y = st.copy(); y[3:] = b[6:9]
    dvfb = np.linalg.norm(st[3:] - b[6:9])
    p2 = peri(y, -(b[5] + 0.2), -mu)
    if p2 is None: rows.append((i, (rm - 0) * c.LU, np.nan, np.nan, np.nan)); continue
    re_, t2, se = p2
    v, vc, inc = c.peri_cost(se, 0, mu)
    J = np.linalg.norm(b[9:12]) + dvfb + (v - vc)
    rows.append((i, rm * c.LU - 1737.4, (re_ - rE) * c.LU, (J - b[0]) * k, (dvfb - b[2]) * k))
V = pd.DataFrame(rows, columns=['id', 'flyby_alt_km', 'perigee_err_km', 'dJ_ms', 'dfb_ms'])
V.to_csv(FN.replace('.npz', '_verify.csv'), index=False)
print('legs', len(V), '| failed', V.perigee_err_km.isna().sum(), '| |perigee error| km median %.3f 95th %.3f max %.3f' % (V.perigee_err_km.abs().median(), V.perigee_err_km.abs().quantile(.95), V.perigee_err_km.abs().max()),
      '| |cost diff| m/s median %.3f max %.3f | within 2 km: %d' % (V.dJ_ms.abs().median(), V.dJ_ms.abs().max(), (V.perigee_err_km.abs() < 2).sum()), '| flyby altitude km min %.0f median %.0f' % (V.flyby_alt_km.min(), V.flyby_alt_km.median()))
