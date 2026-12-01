"""Stage 3: assemble scores, cadence, Pareto front."""
import sys, numpy as np, pandas as pd, cr3bp as c
from cadence import earth_side_windows, phase_window, cadence, departure_mask
from base import BASE, D
TAG = sys.argv[1] if len(sys.argv) > 1 else 'main'
Z = np.load('legs_%sP.npz' % TAG); n = int(Z['done']); ids = Z['ids'][:n]; E = Z['E'][:n]; M = Z['M'][:n]
k = c.VU * 1e3
YRS = 6.0
SLACKS = [0, 10, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1500]
tk, du, _ = earth_side_windows(i_moon=28.0, tol_deg=1.0, years=YRS)
rows = []
for a, i in enumerate(ids):
    e = E[a]; m = M[a]; okE = e[:, 0] < 1e8; okM = m[:, 0] < 1e8
    r = dict(id=int(i))
    if okE.any():
        j = np.nanargmin(np.where(okE, e[:, 0], np.inf))
        r.update(E_total=e[j, 0] * k, E_ins=e[j, 1] * k, E_tli=e[j, 2] * k, E_tof=e[j, 3] / c.DAY, E_inc=np.degrees(e[j, 4]), E_phase=e[j, 12],
                 E_ins_med=np.median(e[okE, 1]) * k, E_found=okE.mean())
        cost = np.where(okE, e[:, 0] * k, 1e6)
        T_d = D.loc[i, 'period_d']
        w, mask = phase_window(e[:, 12], cost, 100.0); r['w100'] = w
        # cadence vs delta-v budget (LEO-depot-staged tankers): cheapest total budget that gives >= N arrivals/yr
        r['E_any'] = float(np.max(cost)) if okE.all() else np.nan
        curve = []
        for sl in SLACKS:
            w_, m_ = phase_window(e[:, 12], cost, sl)
            nb, gap, nmean, nmin = cadence(tk, T_d, departure_mask(e[:, 12], np.where(okE, e[:, 3] / c.DAY, 5.0), m_, T_d), YRS)
            curve.append((sl, nb, gap, w_))
        curve = np.array(curve); r['cad100'] = curve[SLACKS.index(100), 1]; r['gap100'] = curve[SLACKS.index(100), 2]
        for N in (6, 12, 24):
            hit = np.flatnonzero(curve[:, 1] >= N)
            r['E_cad%d' % N] = r['E_total'] + SLACKS[hit[0]] if len(hit) else np.nan
            r['gap_cad%d' % N] = curve[hit[0], 2] if len(hit) else np.nan
    if okM.any():
        j = np.nanargmin(np.where(okM, m[:, 0], np.inf))
        r.update(M_total=m[j, 0] * k, M_dep=m[j, 1] * k, M_loi=m[j, 2] * k, M_tof=m[j, 3] / c.DAY, M_phase=m[j, 12],
                 M_total_med=np.median(m[okM, 0]) * k, M_found=okM.mean())
        # lander departure windows: fraction of the period within 100 m/s of the best, and the longest wait between windows
        w, mk = phase_window(m[:, 12], np.where(okM, m[:, 0] * k, 1e6), 100.0)
        mm = np.concatenate([mk, mk]); run = 0; mx = 0
        for v in mm:
            run = 0 if v else run + 1; mx = max(mx, run)
        r['M_w100'] = w; r['M_wait100'] = min(mx, len(mk)) / len(mk) * D.loc[i, 'period_d']
    rows.append(r)
R = pd.DataFrame(rows).set_index('id')
R = R.join(D[['branch', 'idx', 'jacobi', 'period_d', 'stability', 'efold_d', 'perilune_alt_km', 'perigee_alt_km', 'occ_frac', 'sp_frac', 'max_rM', 'min_rM']])
R['logistics_dv'] = R.E_total + 2 * R.M_total          # LEO -> depot, then depot -> polar LLO -> depot (best phase)
R['logistics_dv12'] = R.E_cad12 + 2 * R.M_total       # same, with the tanker budget sized for >= 12 arrivals/yr
R['efold_cap'] = np.minimum(R.efold_d, 1000.0)
inv = {v: kk for kk, v in BASE.items()}
R['name'] = [inv.get(i, '') for i in R.index]
R.to_parquet('scores_%s.parquet' % TAG)
ok = R.dropna(subset=['logistics_dv12'])
# Pareto: minimise logistics_dv12, maximise efold_cap, minimise occ_frac
obj = np.stack([ok.logistics_dv12.values, -ok.efold_cap.values, ok.occ_frac.values, ok.M_wait100.values], 1)
nd = np.ones(len(ok), bool)
for a in range(len(ok)):
    dom = np.all(obj <= obj[a] + 1e-12, 1) & np.any(obj < obj[a] - 1e-12, 1)
    if dom.any(): nd[a] = False
ok = ok.assign(pareto=nd)
ok.to_parquet('ranked_%s.parquet' % TAG)
pd.set_option('display.width', 250)
cols = ['branch', 'idx', 'period_d', 'efold_d', 'E_total', 'E_tof', 'E_cad12', 'E_cad24', 'E_any', 'cad100', 'gap100', 'M_total', 'M_tof', 'M_wait100', 'logistics_dv', 'logistics_dv12', 'occ_frac', 'sp_frac', 'perigee_alt_km', 'perilune_alt_km']
print('scored', len(ok), 'of', len(R), '| Pareto set', nd.sum())
print('\nBASELINES'); print(ok[ok.name != ''][['name'] + cols + ['pareto']].round(2).to_string())
print('\nBY BRANCH (medians; n)'); G = R.groupby('branch').agg(n=('E_total', 'size'), scored=('logistics_dv12', 'count'), E_best=('E_total', 'min'), E_med=('E_total', 'median'), E12_min=('E_cad12', 'min'), E12_med=('E_cad12', 'median'), M_min=('M_total', 'min'), M_med=('M_total', 'median'),
      L12_min=('logistics_dv12', 'min'), L12_med=('logistics_dv12', 'median'), efold_med=('efold_d', 'median'), cad100=('cad100', 'median'), Mwait=('M_wait100', 'median'))
G = G.join(ok.groupby('branch').pareto.sum().rename('npareto')); print(G.round(1).to_string()); G.to_csv('by_branch_%s.csv' % TAG)
print('\nTOP 25 by logistics_dv12'); print(ok.sort_values('logistics_dv12').head(25)[cols + ['pareto']].round(2).to_string())
