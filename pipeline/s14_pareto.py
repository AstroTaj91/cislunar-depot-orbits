import pandas as pd, numpy as np
d = pd.read_parquet('final_scores.parquet')
d = d[np.isfinite(d.L)].copy()
# objectives: minimise L, maximise efold, minimise wait, maximise cad
X = np.c_[d.L, -np.minimum(d.efold_d, 1e3), d.wait, -d.cad]
n = len(X); pareto = np.ones(n, bool)
for i in range(n):
    dom = np.all(X <= X[i], 1) & np.any(X < X[i], 1)
    if dom.any(): pareto[i] = False
d['pareto'] = pareto
P = d[pareto].sort_values('L')
print('pareto size', len(P), 'of', n)
print(P[['branch','idx','perilune_alt_km','L','efold_d','wait','cad']].round(1).to_string())
for i in [64788, 171992, 48674]:
    if i in d.index:
        r = d.loc[i]; dom = d[(d.L<=r.L)&(np.minimum(d.efold_d,1e3)>=min(r.efold_d,1e3))&(d.wait<=r.wait)&(d.cad>=r.cad)&((d.L<r.L)|(d.wait<r.wait)|(d.cad>r.cad)|(np.minimum(d.efold_d,1e3)>min(r.efold_d,1e3)))]
        print(i, 'pareto', r.pareto, 'L', round(r.L), 'efold', round(r.efold_d,1), 'wait', round(r.wait,1), 'cad', round(r.cad,1), '| dominated by', len(dom), list(dom.index[:5]))
d.to_parquet('final_scores.parquet')
