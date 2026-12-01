"""Synchronization of LEO-depot departure windows with the cislunar depot period."""
import sys, numpy as np, pandas as pd, cr3bp as c
from cadence import earth_side_windows, phase_window, departure_mask, cadence
k = c.VU * 1e3; D = pd.read_parquet('catalog.parquet')
def profile(i, sources):
    """Pool every solved phase point (two-burn and three-burn) for depot i: arrays ph, cost (m/s), tof (d)."""
    ph = []; cost = []; tof = []
    for kind, ids, A in sources:
        if i not in ids: continue
        L = A[ids.index(i)]
        for p in range(L.shape[0]):
            if np.isfinite(L[p, 0]) and L[p, 0] < 1e8:
                ph.append(L[p, 12] % 1.0); cost.append(L[p, 0] * k)
                tof.append((L[p, 3] if kind == '2' else L[p, 4] + L[p, 5]) / c.DAY)
    return np.array(ph), np.array(cost), np.array(tof)
def cad(ph, cost, tof, T_d, slack, **kw):
    tk, du, Od = earth_side_windows(**kw)
    w, m = phase_window(ph, cost, slack)
    dep = departure_mask(ph, tof, m, T_d)
    yrs = kw.get('years', 6.0)
    best, gap, mean, mn = cadence(tk, T_d, dep, yrs)
    return best, gap, mean, len(tk) / yrs, w
if __name__ == '__main__':
    from base import BASE
    B = np.load('legs_finalP.npz'); bi = list(B['ids'])
    F1 = np.load('fb_test.npy'); F2 = np.load('fb_test2.npy'); fi = list(BASE.values()) + [171992]
    F = np.where((F2[:, :, 0] < F1[:, :, 0])[:, :, None], F2, F1)
    src = [('2', bi, B['E']), ('3', fi, F)]
    names = dict(zip(fi, list(BASE.keys()) + ['3:1 resonant']))
    incs = np.arange(26.0, 60.01, 0.5); alts = np.arange(200, 601, 25)
    rows = []
    for i in fi:
        ph, cost, tof = profile(i, src); T_d = D.loc[i, 'period_d']
        b0 = cad(ph, cost, tof, T_d, 100, i_leo=28.5, alt=300)
        grid = np.zeros((len(incs), len(alts)))
        for a, inc in enumerate(incs):
            for b, alt in enumerate(alts):
                grid[a, b] = cad(ph, cost, tof, T_d, 100, i_leo=inc, alt=alt)[0]
        ia, ib = np.unravel_index(np.argmax(grid), grid.shape)
        sub = grid[incs <= 33.0]; ja, jb = np.unravel_index(np.argmax(sub), sub.shape)
        print('%-18s T=%.2f d best %.0f m/s window %.2f | default 28.5deg/300km: %.1f /yr (of %.1f windows) | best any: %.1f /yr at %.1f deg %d km | best with inc<=33: %.1f at %.1f deg %d km' %
              (names[i], T_d, cost.min(), b0[4], b0[0], b0[3], grid.max(), incs[ia], alts[ib], sub.max(), incs[ja], alts[jb]), flush=True)
        np.save('sync_grid_%d.npy' % i, grid)
