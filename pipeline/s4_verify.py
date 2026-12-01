"""Stage 4a: independent re-propagation of every best leg with SciPy DOP853 (rtol 1e-12) and event-based periapsis detection."""
import sys, numpy as np, pandas as pd, cr3bp as c
from scipy.integrate import solve_ivp
TAG = sys.argv[1] if len(sys.argv) > 1 else 'main'
Z = np.load('legs_%sP.npz' % TAG); n = int(Z['done']); ids = Z['ids'][:n]
D = pd.read_parquet('catalog.parquet'); mu = c.MU
def rhs(t, s):
    x, y, z, vx, vy, vz = s
    d = ((x + mu) ** 2 + y * y + z * z) ** 1.5; r = ((x - 1 + mu) ** 2 + y * y + z * z) ** 1.5
    return [vx, vy, vz, 2 * vy + x - (1 - mu) * (x + mu) / d - mu * (x - 1 + mu) / r, -2 * vx + y - (1 - mu) * y / d - mu * y / r, -(1 - mu) * z / d - mu * z / r]
out = []
for body, key, rt in ((0, 'E', (6378.137 + 200) / c.LU), (1, 'M', (1737.4 + 100) / c.LU)):
    bx = -mu if body == 0 else 1 - mu; A = Z[key][:n]
    for a, i in enumerate(ids):
        L = A[a]; ok = L[:, 0] < 1e8
        if not ok.any(): continue
        j = np.argmin(np.where(ok, L[:, 0], np.inf)); b = L[j]
        s0 = D.loc[i, ['x', 'y', 'z', 'vx', 'vy', 'vz']].values.astype(float); T = D.loc[i, 'period']
        sp = c.special_phases(s0, T, 12, mu)[0][j]     # same depot state the solver used; the leg itself is re-integrated independently
        x0 = np.concatenate([sp[:3], b[5:8] + b[11] * b[8:11]])
        dv = np.linalg.norm(x0[3:] - sp[3:])
        tm = (-1 if body == 0 else 1) * (b[3] + 0.2)
        ev = lambda t, s: (s[0] - bx) * s[3] + s[1] * s[4] + s[2] * s[5]
        sol = solve_ivp(rhs, [0, tm], x0, method='DOP853', rtol=1e-12, atol=1e-13, events=ev, dense_output=True)
        if len(sol.t_events[0]) == 0: out.append((key, i, np.nan, np.nan, np.nan, np.nan)); continue
        se = sol.y_events[0]; r = np.sqrt((se[:, 0] - bx) ** 2 + se[:, 1] ** 2 + se[:, 2] ** 2); q = np.argmin(r)
        res = np.concatenate([[r[q], sol.t_events[0][q]], se[q]])
        J, oth, inc = c.leg_cost(dv, res, body, mu)
        out.append((key, i, (r[q] - rt) * c.LU, (J - b[0]) * c.VU * 1e3, (dv - b[1]) * c.VU * 1e3, (abs(sol.t_events[0][q]) - b[3]) / c.DAY))
V = pd.DataFrame(out, columns=['leg', 'id', 'dr_km', 'dJ_ms', 'ddv_ms', 'dtof_d'])
V.to_csv('verify_%sP.csv' % TAG, index=False)
for kk, g in V.groupby('leg'):
    print(kk, 'n', len(g), 'failed', g.dr_km.isna().sum(), '| |periapsis radius error| km: median %.3f  95th %.3f  max %.3f' % (g.dr_km.abs().median(), g.dr_km.abs().quantile(.95), g.dr_km.abs().max()),
          '| |cost diff| m/s: median %.3f  95th %.3f  max %.3f' % (g.dJ_ms.abs().median(), g.dJ_ms.abs().quantile(.95), g.dJ_ms.abs().max()), '| within 2 km: %d' % (g.dr_km.abs() < 2).sum())
