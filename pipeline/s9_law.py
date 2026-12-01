"""Does logistics delta-v collapse onto perilune altitude across families?"""
import numpy as np, pandas as pd
R = pd.read_parquet('ranked_fb.parquet'); Z1 = np.load('fb_main.npz'); done = set(int(x) for x in Z1['ids'])
try:
    Z2 = np.load('fb_all.npz'); done |= set(int(x) for x in Z2['ids'][:int(Z2['done'])])
except FileNotFoundError: pass
R = R.loc[[i for i in R.index if i in done]].copy()
R['peri_alt'] = R.perilune_alt_km; R['lx'] = np.log10(R.peri_alt)
for col in ('logistics_dv', 'logistics_dv12', 'E_total', 'M_total'):
    x = R.lx.values; y = R[col].values; ok = np.isfinite(y)
    p = np.polyfit(x[ok], y[ok], 2); res = y[ok] - np.polyval(p, x[ok])
    ss = 1 - res.var() / y[ok].var()
    print('%-15s n=%d  quadratic in log10(perilune alt km): R^2=%.2f  residual sd %.0f m/s  (raw sd %.0f)' % (col, ok.sum(), ss, res.std(), y[ok].std()))
R['resid'] = R.logistics_dv - np.polyval(np.polyfit(R.lx, R.logistics_dv, 2), R.lx)
print(R.groupby('branch').resid.agg(['count', 'mean']).round(0).sort_values('mean').to_string())
bins = [0, 300, 1000, 3000, 10000, 30000, 1e6]
print(R.groupby(pd.cut(R.peri_alt, bins)).agg(n=('logistics_dv', 'size'), L=('logistics_dv', 'median'), Lmin=('logistics_dv', 'min'), cad=('cad100', 'median'), wait=('M_wait100', 'median')).round(0).to_string())
