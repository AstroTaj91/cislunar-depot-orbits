"""Stage 1: load the JPL catalog, re-propagate every orbit, audit closure, compute geometry metrics."""
import json, glob, os, time, numpy as np, pandas as pd
import cr3bp as c

rows = []
for fn in sorted(glob.glob('data/*.json')):
    d = json.load(open(fn)); br = os.path.basename(fn)[:-5]
    assert abs(float(d['system']['mass_ratio']) - c.MU) < 1e-15
    a = np.array(d['data'], dtype=float)
    df = pd.DataFrame(a, columns=d['fields']); df['branch'] = br; df['idx'] = np.arange(len(df))
    rows.append(df)
D = pd.concat(rows, ignore_index=True)
print('orbits', len(D), 'branches', D.branch.nunique())
S = np.ascontiguousarray(D[['x', 'y', 'z', 'vx', 'vy', 'vz']].values); T = D['period'].values.copy()
c.all_metrics(S[:4], T[:4], c.MU, 1e-11)
t0 = time.time(); M = c.all_metrics(S, T, c.MU, 1e-11); print('propagated in %.0fs' % (time.time() - t0))
cols = ['close_pos', 'close_vel', 'min_rE', 'max_rE', 'min_rM', 'max_rM', 'occ_frac', 'sp_frac', 'max_z']
for i, k in enumerate(cols): D[k] = M[:, i]
D['period_d'] = D.period * c.TU / 86400
D['close_km'] = D.close_pos * c.LU
D['perilune_alt_km'] = D.min_rM * c.LU - 1737.4
D['perigee_alt_km'] = D.min_rE * c.LU - 6378.137
# stability index nu = (|lam|+1/|lam|)/2 -> dominant multiplier and e-folding time
nu = np.maximum(D.stability.values, 1.0)
lam = nu + np.sqrt(nu * nu - 1)
D['efold_d'] = np.where(lam > 1 + 1e-9, D.period_d / np.log(np.maximum(lam, 1 + 1e-12)), np.inf)
D.to_parquet('catalog.parquet')
print(D.groupby('branch').agg(n=('x', 'size'), Tmin=('period_d', 'min'), Tmax=('period_d', 'max'), close_med_km=('close_km', 'median'),
      close_max_km=('close_km', 'max'), stab_med=('stability', 'median')).round(3).to_string())
