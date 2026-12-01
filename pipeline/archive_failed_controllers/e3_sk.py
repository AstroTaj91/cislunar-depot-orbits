"""Perilune-targeting station-keeping Monte Carlo in the high-fidelity ephemeris model (the NRHO 'x-axis crossing'
control of Davis et al. 2017 / Guzzetti et al. 2017, generalized: target the reference CR3BP value of the
rotating-frame x-velocity at the k-th perilune ahead).
Usage: python3 e3_sk.py <id> <trials> <days> <k>"""
import sys, time, numpy as np, pandas as pd
from multiprocessing import Pool
import ephem as E, cr3bp as c

P = E.tables(800); SH = E.SH; TOL = 1e-11; MU = c.MU; VU = E.LU / E.TU * 1e3
NAV_R, NAV_V = 1.0 / np.sqrt(3), 0.01 / np.sqrt(3)          # km, m/s per axis 1-sigma (|err| ~1 km, ~1 cm/s)
EXE_MAG, EXE_ANG, EXE_FIX, DV_MIN = 0.01, np.radians(1.0), 1e-3, 5e-3

def orbit(oid):
    D = pd.read_parquet('catalog.parquet'); r = D.loc[oid]; s0 = np.array([r.x, r.y, r.z, r.vx, r.vy, r.vz]); T = r.period
    n = 2000; S = [s0]; s = s0.copy()
    for k in range(n): s = c.propagate(s, T / n, MU, 1e-13); S.append(s)
    S = np.array(S); rm = np.linalg.norm(S[:, :3] - np.array([1 - MU, 0, 0]), axis=1)
    ip = np.argmin(rm); ia = np.argmax(rm)
    return dict(T=T, S=S, tt=np.linspace(0, T, n + 1), peri=S[ip], apo=S[ia], tau_p=ip * T / n, tau_a=ia * T / n, vx_ref=S[ip][3])

def peri_after(x, t, k, T):
    """Propagate to the k-th perilune after time t; return (rotating vx at perilune, time, state, min altitude list)."""
    span = (k + 0.6) * T; ts, Y = E.prop_dense(x, t, t + span, int(400 * (k + 0.6)), P, SH, True, TOL)
    r = np.linalg.norm(Y[:, :3], axis=1)
    mins = [i for i in range(1, len(r) - 1) if r[i] < r[i - 1] and r[i] <= r[i + 1]]
    if len(mins) < k: return None
    i = mins[k - 1]; tp = ts[i]; xp = Y[i]
    for _ in range(4):                                          # refine r.v = 0
        a = np.empty(3); E.accel(tp, xp[:3], P, SH, True, a)
        g = xp[:3] @ xp[3:]; dg = xp[3:] @ xp[3:] + xp[:3] @ a
        dt = -g / dg; xp = E.prop(xp, tp, tp + dt, P, SH, True, False, TOL); tp += dt
    sr = E.inertial_to_rot(xp, tp, P, MU)
    return sr[3], tp, xp, [r[j] * E.LU - 1737.4 for j in mins[:k]]

def trial(args):
    oid, seed, days, k = args
    rng = np.random.default_rng(seed); O = orbit(oid); T = O['T']
    t = rng.uniform(0, 30 * 86400 / E.TU); t_start = t
    x = E.cr3bp_to_inertial(O['apo'], t, P, MU, True)
    tend = t + days * 86400 / E.TU; dvs = []; peris = []; h = 2e-6
    while t < tend:
        est = x + np.concatenate([rng.normal(0, NAV_R / E.LU, 3), rng.normal(0, NAV_V / VU, 3)])
        dv = np.zeros(3); ok = True
        for it in range(3):                                      # Newton on the scalar target
            base = peri_after(est + np.r_[0, 0, 0, dv / VU], t, k, T)
            if base is None: ok = False; break
            g = base[0] - O['vx_ref']
            if abs(g) * VU < 1e-4: break
            G = np.empty(3)
            for j in range(3):
                e = np.zeros(3); e[j] = h * VU
                pj = peri_after(est + np.r_[0, 0, 0, (dv + e) / VU], t, k, T)
                if pj is None: ok = False; break
                G[j] = (pj[0] - base[0]) / h
            if not ok: break
            dv = dv - g * G / (G @ G) * VU                        # G: d(nondim vx)/d(nondim dv); dv in m/s
        if not ok: return dict(oid=oid, seed=seed, ok=False, dv=dvs, peri=peris, fail=f'cycle {len(dvs)}')
        m = np.linalg.norm(dv)
        if m < DV_MIN: applied = np.zeros(3); m = 0.0
        else:
            ax = np.cross(dv, rng.normal(size=3)); ax /= np.linalg.norm(ax); ang = rng.normal(0, EXE_ANG)
            dvr = dv * np.cos(ang) + np.cross(ax, dv) * np.sin(ang)
            applied = dvr * (1 + rng.normal(0, EXE_MAG)) + rng.normal(0, EXE_FIX / np.sqrt(3), 3)
        x = x.copy(); x[3:] += applied / VU; dvs.append(m)
        # coast to the next apolune (one revolution later): next perilune then half a revolution search for max r
        nxt = peri_after(x, t, 1, T)
        if nxt is None: return dict(oid=oid, seed=seed, ok=False, dv=dvs, peri=peris, fail=f'coast {len(dvs)}')
        peris.append(nxt[3][0]); tp, xp = nxt[1], nxt[2]
        ts, Y = E.prop_dense(xp, tp, tp + T, 400, P, SH, True, TOL)
        ia = np.argmax(np.linalg.norm(Y[:, :3], axis=1)); x = Y[ia]; t = ts[ia]
    yrs = (t - t_start) * E.TU / 86400 / 365.25
    return dict(oid=oid, seed=seed, ok=True, dv=dvs, peri=peris, per_year=np.sum(dvs[2:]) / yrs, acq=np.sum(dvs[:2]), fail='')

if __name__ == '__main__':
    oid, n, days, k = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    t0 = time.time()
    with Pool(2) as pool: out = pool.map(trial, [(oid, s, days, k) for s in range(n)], chunksize=1)
    ok = [o for o in out if o['ok']]
    print(f'{oid} k={k}: {len(ok)}/{n} trials kept the orbit for {days:.0f} d ({time.time()-t0:.0f}s); failures {[o["fail"] for o in out if not o["ok"]]}', flush=True)
    if ok:
        py = np.array([o['per_year'] for o in ok]); pr = np.concatenate([o['peri'] for o in ok]); allm = np.concatenate([o['dv'][2:] for o in ok])
        print(f'  SK m/s per year (after 2 acquisition burns): mean {py.mean():.2f}, median {np.median(py):.2f}, 95th {np.percentile(py, 95):.2f}, max {py.max():.2f}')
        print(f'  acquisition burns median {np.median([o["acq"] for o in ok]):.2f} m/s; per-maneuver median {np.median(allm)*100:.1f} cm/s; perilune altitude {pr.min():.0f}..{pr.max():.0f} km')
    np.save(f'sk3_{oid}_k{k}.npy', np.array(out, dtype=object), allow_pickle=True)
