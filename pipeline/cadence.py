"""Tanker cadence model: Earth-side departure opportunities x depot phase windows."""
import numpy as np

def earth_side_windows(i_leo=28.5, alt=300.0, i_moon=28.0, years=6.0, tol_deg=1.0, dt_h=0.25, lead_d=0.0, ecc=0.0, node0=0.0):
    """Times (days) when the Moon's direction lies within tol of the regressing LEO depot plane (coplanar TLI).
    Circular Moon orbit inclined i_moon to the equator; J2 nodal regression of the LEO plane. Returns window centres, durations."""
    mu, R, J2 = 398600.4418, 6378.137, 1.08263e-3
    a = R + alt; n = np.sqrt(mu / a ** 3)
    Odot = -1.5 * n * J2 * (R / a) ** 2 * np.cos(np.radians(i_leo)) * 86400.0      # rad/day
    t = np.arange(0, years * 365.25, dt_h / 24.0)
    Om = Odot * t; iL = np.radians(i_leo)
    nL = np.stack([np.sin(iL) * np.sin(Om), -np.sin(iL) * np.cos(Om), np.cos(iL) * np.ones_like(t)], 1)
    M = 2 * np.pi * (t + lead_d) / 27.321661; u = M + 2 * ecc * np.sin(M) + 1.25 * ecc ** 2 * np.sin(2 * M); iM = np.radians(i_moon)
    Om = Om + np.radians(node0)
    nL = np.stack([np.sin(iL) * np.sin(Om), -np.sin(iL) * np.cos(Om), np.cos(iL) * np.ones_like(t)], 1)
    m = np.stack([np.cos(u), np.sin(u) * np.cos(iM), np.sin(u) * np.sin(iM)], 1)
    off = np.degrees(np.arcsin(np.sum(nL * m, 1)))
    inside = np.abs(off) <= tol_deg
    edges = np.flatnonzero(np.diff(inside.astype(int)))
    if inside[0]: edges = edges[1:]
    if len(edges) % 2: edges = edges[:-1]
    st = t[edges[0::2] + 1]; en = t[edges[1::2]]
    return 0.5 * (st + en), en - st, Odot

def phase_window(ph, cost, slack):
    """Fraction of the period (and boolean mask on a fine grid) where cost <= min + slack. ph in [0,1), periodic linear interpolation."""
    o = np.argsort(ph); p = ph[o]; cst = cost[o]
    p = np.concatenate([p, [p[0] + 1]]); cst = np.concatenate([cst, [cst[0]]])
    g = (np.arange(720) + 0.5) / 720
    gg = np.where(g < p[0], g + 1, g)
    ci = np.interp(gg, p, cst)
    mask = ci <= np.nanmin(cst) + slack
    return mask.mean(), mask

def departure_mask(ph, tof_d, mask, T_d, tol_d=0.25):
    """Map the cheap-arrival phase window to the set of depot phases at tanker DEPARTURE, using each phase's own time of flight.
    A tanker leaving when the depot is at phase psi arrives at phase psi + tof/T; mask marks arrival phases that are affordable."""
    n = len(mask); g = (np.arange(n) + 0.5) / n
    d = np.abs(g[:, None] - (ph % 1.0)[None, :]); d = np.minimum(d, 1 - d)
    tof = tof_d[np.argmin(d, 1)]                       # nearest sampled phase (no interpolation across solution families)
    dep = np.zeros(n, bool); half = max(1, int(round(tol_d / T_d * n)))
    for a in np.flatnonzero(mask):
        c0 = int(((g[a] - tof[a] / T_d) % 1.0) * n)
        for q in range(-half, half + 1): dep[(c0 + q) % n] = True
    return dep

def cadence(tk, T_d, dep, years):
    """Tanker arrivals per year and longest gap (days), maximised over the depot's initial phase.
    Earth-side opportunity k succeeds if the depot's phase at departure lies in dep."""
    n = len(dep); best = (-1, 1e9, 0.0); cnts = []
    for j in range(72):
        ph = (j / 72 + tk / T_d) % 1.0
        ok = dep[np.minimum((ph * n).astype(int), n - 1)]
        cnt = int(ok.sum()); cnts.append(cnt)
        if cnt == 0: continue
        ts = tk[ok]; gap = np.max(np.diff(np.concatenate([[tk[0]], ts, [tk[-1]]])))
        if (cnt, -gap) > (best[0], -best[1]): best = (cnt, gap, j / 72)
    return max(best[0], 0) / years, best[1], np.mean(cnts) / years, np.min(cnts) / years

if __name__ == '__main__':
    for im in (18.3, 23.4, 28.0):
        for tol in (1.0, 3.0):
            tc, du, Od = earth_side_windows(i_moon=im, tol_deg=tol)
            d = np.diff(tc)
            print('i_moon %.1f tol %.0f deg: regression %.2f deg/d | %d windows in 6 y = %.1f /yr | spacing mean %.2f d, min %.2f, max %.2f | duration median %.1f h' % (im, tol, np.degrees(Od), len(tc), len(tc) / 6, d.mean(), d.min(), d.max(), np.median(du) * 24))
