"""Final scoring: pool every solved tanker leg (two-burn + three-burn passes) per orbit; recompute cost, cadence, lander wait."""
import numpy as np, pandas as pd, cr3bp as c
from cadence import earth_side_windows, phase_window, departure_mask, cadence
from base import BASE, D
k = c.VU * 1e3; YRS = 6.0
tk, _, _ = earth_side_windows(i_moon=28.0, tol_deg=1.0, years=YRS)
_L = [np.load(fn) for fn in ('legs_finalP.npz', 'legs_axP.npz') if __import__('os').path.exists(fn)]
B = {'ids': np.concatenate([z['ids'] for z in _L]), 'E': np.concatenate([z['E'] for z in _L]), 'M': np.concatenate([z['M'] for z in _L])}
_, _u = np.unique(B['ids'], return_index=True); _u = np.sort(_u); B = {k: v[_u] for k, v in B.items()}
ids = [int(x) for x in B['ids']]
pts = {i: [] for i in ids}           # (phase, cost m/s, tof d, kind)
for a, i in enumerate(ids):
    for p in range(14):
        e = B['E'][a, p]
        if e[0] < 1e8: pts[i].append((e[12] % 1, e[0] * k, e[3] / c.DAY, 2))
fb_ids = set()
for fn in ('fb_main.npz', 'fb_all.npz', 'fb_bound.npz', 'fb_slow.npz', 'fb_ax.npz'):
    try: Z = np.load(fn)
    except FileNotFoundError: continue
    n = int(Z['done'])
    for a, i in enumerate(Z['ids'][:n]):
        i = int(i); fb_ids.add(i)
        for f in Z['F'][a]:
            if i in pts and np.isfinite(f[0]) and f[0] < 1e8: pts[i].append((f[12] % 1, f[0] * k, (f[4] + f[5]) / c.DAY, 3))
rows = []
for a, i in enumerate(ids):
    P = np.array(pts[i]) if pts[i] else np.zeros((0, 4))
    m = B['M'][a]; okM = m[:, 0] < 1e8
    if not okM.any(): continue
    T_d = D.loc[i, 'period_d']
    two = P[P[:, 3] == 2]; thr = P[P[:, 3] == 3]
    E2 = two[:, 1].min() if len(two) else np.nan; E3 = thr[:, 1].min() if len(thr) else np.nan
    E = np.nanmin([E2, E3]) if len(P) else np.nan
    # cadence: arrivals/yr within budget slack of this orbit's best, using every solved phase point
    def cad(slack, Q):
        w, mk = phase_window(Q[:, 0], Q[:, 1], slack)
        return cadence(tk, T_d, departure_mask(Q[:, 0], Q[:, 2], mk, T_d), YRS)[0]
    Mt = m[okM, 0].min() * k
    w, mk = phase_window(m[:, 12], np.where(okM, m[:, 0] * k, 1e6), 100.0)
    mm = np.concatenate([mk, mk]); run = 0; mx = 0
    for v in mm:
        run = 0 if v else run + 1; mx = max(mx, run)
    rows.append(dict(id=i, E2=E2, E3=E3, E=E, M=Mt, L2=E2 + 2 * Mt, L=E + 2 * Mt, cad2=cad(100, two) if len(two) else np.nan, cad=cad(100, P) if len(P) else np.nan,
                     wait=min(mx, len(mk)) / len(mk) * T_d, has3=i in fb_ids))
R = pd.DataFrame(rows).set_index('id').join(D[['branch', 'idx', 'period_d', 'efold_d', 'stability', 'perilune_alt_km', 'perigee_alt_km', 'sp_frac', 'occ_frac']])
H = pd.read_parquet('heat.parquet'); R = R.join(H[['q_planet', 'vfM_max']])
inv = {v: kk for kk, v in BASE.items()}; R['name'] = [inv.get(i, '') for i in R.index]
R['bound'] = np.minimum(R.E2, 3000) + 2 * R.M
R = R[np.isfinite(R.M)]; R.to_parquet('final_scores.parquet'); R.round(3).to_csv('final_scores.csv')
pd.set_option('display.width', 250)
print('orbits', len(R), '| with three-burn solved', R.has3.sum())
print('\nBASELINES'); print(R[R.name != ''][['name', 'E2', 'E3', 'M', 'L2', 'L', 'cad2', 'cad', 'wait', 'efold_d']].round(0).to_string())
bins = [0, 300, 1000, 3000, 10000, 30000, 1e7]; R['cls'] = pd.cut(R.perilune_alt_km, bins)
g = R.groupby('cls', observed=True)
T1 = g.agg(n=('L', 'size'), L2_min=('L2', 'min'), L_min=('L', 'min'), L_med=('L', 'median'), bound_min=('bound', 'min'), cad_med=('cad', 'median'), cad2_med=('cad2', 'median'))
T1['best_orbit'] = [f"{R.loc[R[R.cls == b].L.idxmin(), 'branch']} {int(R.loc[R[R.cls == b].L.idxmin(), 'idx'])}" for b in T1.index]
print('\nBY PERILUNE CLASS'); print(T1.round(0).to_string())
print('\nspread of class minima: two-burn %.0f m/s, with flybys %.0f m/s' % (T1.L2_min.max() - T1.L2_min.min(), T1.L_min.max() - T1.L_min.min()))
print('\nTOP 15'); print(R.sort_values('L').head(15)[['branch', 'idx', 'period_d', 'perilune_alt_km', 'E2', 'E3', 'M', 'L', 'cad', 'wait', 'efold_d', 'q_planet']].round(1).to_string())
x = R.dropna(subset=['cad2', 'cad'])
print('\ncadence (arrivals/yr within 100 m/s): two-burn median %.1f [range %.1f-%.1f]  pooled median %.1f [range %.1f-%.1f]' % (x.cad2.median(), x.cad2.min(), x.cad2.max(), x.cad.median(), x.cad.min(), x.cad.max()))
