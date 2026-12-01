import numpy as np, pandas as pd
d = pd.read_parquet('final_scores.parquet')
cat = pd.read_parquet('catalog.parquet')
# honest round trip for L4/L5: return leg = mirror twin's departure leg
twin = {'axial_L4':'axial_L5','axial_L5':'axial_L4','short_L4':'short_L5','short_L5':'short_L4','long_L4':'long_L5','long_L5':'long_L4','vertical_L4':'vertical_L5','vertical_L5':'vertical_L4'}
key = {(b,i):k for k,(b,i) in zip(d.index, zip(d.branch,d.idx))}
d['M_ret'] = d.M; d['sym'] = 'xz'
for k,r in d.iterrows():
    if r.branch in twin:
        t = key.get((twin[r.branch], r.idx))
        d.loc[k,'sym'] = 'twin' if t is not None else 'unknown'
        if t is not None: d.loc[k,'M_ret'] = d.loc[t,'M']
    elif r.branch.startswith('dragonfly'): d.loc[k,'sym']='unknown'
d['Lh'] = d.E + d.M + d.M_ret
d = d[np.isfinite(d.Lh)].copy()
print(d[d.sym!='xz'][['branch','idx','perilune_alt_km','M','M_ret','L','Lh']].round(0).to_string())
def pareto(D, cols):
    X = D[cols].values; keep = np.ones(len(X),bool)
    for i in range(len(X)):
        if (np.all(X<=X[i],1)&np.any(X<X[i],1)).any(): keep[i]=False
    return keep
d['ef'] = -np.minimum(d.efold_d,1e3); d['nc'] = -d.cad
print('\nNRHO (64788) status by perilune floor, objectives Lh, efold, wait, cadence')
for floor in [100, 300, 500, 1000, 1400]:
    D = d[(d.perilune_alt_km>=floor)|(d.index==64788)]
    k = pareto(D, ['Lh','ef','wait','nc'])
    nr = D.loc[64788]
    dom = D[(D.Lh<=nr.Lh)&(D.ef<=nr.ef)&(D.wait<=nr.wait)&(D.nc<=nr.nc)&(D.index!=64788)]
    print(f"  floor {floor:5d} km: NRHO pareto={k[list(D.index).index(64788)]}, dominated by {[(D.loc[j,'branch'],int(D.loc[j,'idx']),round(D.loc[j,'Lh'])) for j in dom.index]}")
# what about without efold?
for floor in [100, 1000]:
    D = d[(d.perilune_alt_km>=floor)|(d.index==64788)]; nr=D.loc[64788]
    dom = D[(D.Lh<=nr.Lh)&(D.wait<=nr.wait)&(D.nc<=nr.nc)&(D.index!=64788)]
    print(f"  (no efold) floor {floor}: dominated by {len(dom)}: {[(D.loc[j,'branch'],int(D.loc[j,'idx']),round(D.loc[j,'Lh']),round(D.loc[j,'efold_d'],1)) for j in dom.index[:6]]}")
# scored axial L4/L5 members
print('\naxial L4/L5 scored members'); print(d[d.branch.isin(['axial_L4','axial_L5'])][['branch','idx','period_d','perilune_alt_km','Lh','efold_d','wait','cad']].round(1).sort_values(['branch','idx']).to_string())
d.to_parquet('final_scores.parquet'); d.drop(columns=['ef','nc']).to_csv('final_scores.csv')
