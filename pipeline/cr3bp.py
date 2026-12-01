"""CR3BP core: adaptive Dormand-Prince propagator and depot screening kernels (numba)."""
import numpy as np, numba as nb

MU = 0.01215058560962404
LU = 384400.0                  # km (standard mean Earth-Moon distance; JPL file uses 389703 km)
TU = (LU**3 / 403503.2355) ** 0.5   # s, consistent with GM_E+GM_M (375,190 s; sidereal month 27.284 d)
VU = LU / TU                   # km/s
DAY = 86400.0 / TU             # one day in TU
RM = 1737.4 / LU
RE = 6378.137 / LU

@nb.njit(cache=True)
def f(s, mu, o):
    x, y, z, vx, vy, vz = s[0], s[1], s[2], s[3], s[4], s[5]
    d = ((x + mu) ** 2 + y * y + z * z) ** 1.5
    r = ((x - 1 + mu) ** 2 + y * y + z * z) ** 1.5
    o[0] = vx; o[1] = vy; o[2] = vz
    o[3] = 2 * vy + x - (1 - mu) * (x + mu) / d - mu * (x - 1 + mu) / r
    o[4] = -2 * vx + y - (1 - mu) * y / d - mu * y / r
    o[5] = -(1 - mu) * z / d - mu * z / r

@nb.njit(cache=True)
def dp(s, h, mu, k, out):
    """One Dormand-Prince 5(4) step. k: (7,6) work array. Returns error norm (abs+rel scaled)."""
    t = np.empty(6)
    f(s, mu, k[0])
    for i in range(6): t[i] = s[i] + h * (0.2 * k[0, i])
    f(t, mu, k[1])
    for i in range(6): t[i] = s[i] + h * (3/40 * k[0, i] + 9/40 * k[1, i])
    f(t, mu, k[2])
    for i in range(6): t[i] = s[i] + h * (44/45 * k[0, i] - 56/15 * k[1, i] + 32/9 * k[2, i])
    f(t, mu, k[3])
    for i in range(6): t[i] = s[i] + h * (19372/6561 * k[0, i] - 25360/2187 * k[1, i] + 64448/6561 * k[2, i] - 212/729 * k[3, i])
    f(t, mu, k[4])
    for i in range(6): t[i] = s[i] + h * (9017/3168 * k[0, i] - 355/33 * k[1, i] + 46732/5247 * k[2, i] + 49/176 * k[3, i] - 5103/18656 * k[4, i])
    f(t, mu, k[5])
    for i in range(6): out[i] = s[i] + h * (35/384 * k[0, i] + 500/1113 * k[2, i] + 125/192 * k[3, i] - 2187/6784 * k[4, i] + 11/84 * k[5, i])
    f(out, mu, k[6])
    err = 0.0
    for i in range(6):
        e = h * (71/57600 * k[0, i] - 71/16695 * k[2, i] + 71/1920 * k[3, i] - 17253/339200 * k[4, i] + 22/525 * k[5, i] - 1/40 * k[6, i])
        sc = 1.0 + max(abs(s[i]), abs(out[i]))
        err = max(err, abs(e) / sc)
    return err

@nb.njit(cache=True)
def propagate(s0, T, mu, tol):
    """Propagate for time T (signed). Returns final state."""
    s = s0.copy(); n = np.empty(6); k = np.empty((7, 6))
    t = 0.0; sg = 1.0 if T >= 0 else -1.0; h = sg * 1e-3; Ta = abs(T)
    for _ in range(2000000):
        if abs(t) >= Ta: break
        if abs(t + h) > Ta: h = sg * (Ta - abs(t))
        e = dp(s, h, mu, k, n)
        if e <= tol:
            t += h
            for i in range(6): s[i] = n[i]
        fac = 0.9 * (tol / (e + 1e-300)) ** 0.2
        h *= min(5.0, max(0.2, fac))
    return s

@nb.njit(cache=True)
def orbit_metrics(s0, T, mu, tol):
    """One period. Returns [close_pos, close_vel, min_rE, max_rE, min_rM, max_rM, occ_frac, sp_frac, max|z|]
    occ_frac: time fraction Earth centre hidden behind the Moon's disc as seen from the spacecraft.
    sp_frac: time fraction spacecraft is >10 deg above horizon at the lunar south pole."""
    s = s0.copy(); n = np.empty(6); k = np.empty((7, 6))
    t = 0.0; h = 1e-3
    mnE = 1e9; mxE = 0.0; mnM = 1e9; mxM = 0.0; occ = 0.0; sp = 0.0; mz = 0.0
    s10 = np.sin(np.radians(10.0))
    for _ in range(2000000):
        if t >= T: break
        if t + h > T: h = T - t
        e = dp(s, h, mu, k, n)
        if e <= tol:
            x, y, z = n[0], n[1], n[2]
            rE = np.sqrt((x + mu) ** 2 + y * y + z * z); rM = np.sqrt((x - 1 + mu) ** 2 + y * y + z * z)
            mnE = min(mnE, rE); mxE = max(mxE, rE); mnM = min(mnM, rM); mxM = max(mxM, rM); mz = max(mz, abs(z))
            # Earth occultation by Moon: closest approach of line (sc -> Earth) to Moon centre
            ux = -mu - x; uy = -y; uz = -z; L = np.sqrt(ux * ux + uy * uy + uz * uz)
            ux /= L; uy /= L; uz /= L
            wx = 1 - mu - x; wy = -y; wz = -z
            a = wx * ux + wy * uy + wz * uz
            if a > 0 and a < L:
                p2 = wx * wx + wy * wy + wz * wz - a * a
                if p2 < RM * RM: occ += h
            # south pole elevation: pole at Moon centre + (0,0,-RM), local up = -z
            dx = x - (1 - mu); dy = y; dz = z + RM
            dn = np.sqrt(dx * dx + dy * dy + dz * dz)
            if (-dz) / dn > s10: sp += h
            t += h
            for i in range(6): s[i] = n[i]
        fac = 0.9 * (tol / (e + 1e-300)) ** 0.2
        h *= min(5.0, max(0.2, fac))
    cp = np.sqrt((s[0] - s0[0]) ** 2 + (s[1] - s0[1]) ** 2 + (s[2] - s0[2]) ** 2)
    cv = np.sqrt((s[3] - s0[3]) ** 2 + (s[4] - s0[4]) ** 2 + (s[5] - s0[5]) ** 2)
    return np.array([cp, cv, mnE, mxE, mnM, mxM, occ / T, sp / T, mz])

@nb.njit(cache=True, parallel=True)
def all_metrics(S, T, mu, tol):
    out = np.empty((S.shape[0], 9))
    for i in nb.prange(S.shape[0]):
        out[i] = orbit_metrics(S[i], T[i], mu, tol)
    return out

@nb.njit(cache=True)
def sample_orbit(s0, T, nph, mu, tol):
    out = np.empty((nph, 6))
    for j in range(nph):
        out[j] = propagate(s0, T * j / nph, mu, tol)
    return out

@nb.njit(cache=True)
def shoot(s0, tmax, body, rstop, mu, tol, res):
    """Propagate for signed time tmax; find global minimum distance to body (0 Earth, 1 Moon).
    res <- [dmin, t_at_min, state_at_min(6)]. Stops early if distance < rstop."""
    bx = -mu if body == 0 else 1 - mu
    s = s0.copy(); n = np.empty(6); k = np.empty((7, 6)); m = np.empty(6)
    t = 0.0; sg = 1.0 if tmax >= 0 else -1.0; h = sg * 1e-3; Ta = abs(tmax)
    dx = s[0] - bx
    dmin = 1e3; tm = 0.0          # only true periapsis passages count (no endpoint minima)
    for i in range(6): res[2 + i] = s[i]
    g0 = sg * (dx * s[3] + s[1] * s[4] + s[2] * s[5])
    for _ in range(200000):
        if abs(t) >= Ta: break
        if abs(t + h) > Ta: h = sg * (Ta - abs(t))
        e = dp(s, h, mu, k, n)
        if e <= tol:
            dx = n[0] - bx
            g1 = sg * (dx * n[3] + n[1] * n[4] + n[2] * n[5])
            if g0 < 0 and g1 >= 0:
                lo = 0.0; hi = 1.0
                for _b in range(40):
                    mid = 0.5 * (lo + hi)
                    dp(s, h * mid, mu, k, m)
                    gm = sg * ((m[0] - bx) * m[3] + m[1] * m[4] + m[2] * m[5])
                    if gm < 0: lo = mid
                    else: hi = mid
                dp(s, h * 0.5 * (lo + hi), mu, k, m)
                d = np.sqrt((m[0] - bx) ** 2 + m[1] ** 2 + m[2] ** 2)
                if d < dmin:
                    dmin = d; tm = t + h * 0.5 * (lo + hi)
                    for i in range(6): res[2 + i] = m[i]
            d1 = np.sqrt(dx * dx + n[1] ** 2 + n[2] ** 2)
            t += h; g0 = g1
            for i in range(6): s[i] = n[i]
            if d1 < rstop: break
        fac = 0.9 * (tol / (e + 1e-300)) ** 0.2
        h *= min(5.0, max(0.2, fac))
    res[0] = dmin; res[1] = tm

@nb.njit(cache=True)
def peri_cost(st, body, mu):
    """At a periapsis state (rotating frame): inertial speed, circular speed, inclination (rad) to Earth-Moon plane."""
    bx = -mu if body == 0 else 1 - mu
    gm = 1 - mu if body == 0 else mu
    rx = st[0] - bx; ry = st[1]; rz = st[2]
    vx = st[3] - ry; vy = st[4] + rx; vz = st[5]
    r = np.sqrt(rx * rx + ry * ry + rz * rz); v = np.sqrt(vx * vx + vy * vy + vz * vz)
    hx = ry * vz - rz * vy; hy = rz * vx - rx * vz; hz = rx * vy - ry * vx
    inc = np.arccos(hz / np.sqrt(hx * hx + hy * hy + hz * hz))
    return v, np.sqrt(gm / r), inc

@nb.njit(cache=True)
def leg_cost(mag, res, body, mu):
    """Total cost of a leg given the solved periapsis state. Earth: insertion + TLI. Moon: departure + LOI + plane change to polar."""
    v, vc, inc = peri_cost(res[2:8], body, mu)
    if body == 0:
        return mag + (v - vc), v - vc, inc
    pc = 2 * vc * np.sin(abs(np.pi / 2 - inc) / 2)
    return mag + (v - vc) + pc, (v - vc) + pc, inc

@nb.njit(cache=True)
def cone(d, ang, n, out):
    """n unit vectors within half-angle ang of d, denser near the axis."""
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.empty(3); e2 = np.empty(3)
    e1[0] = d[1] * a[2] - d[2] * a[1]; e1[1] = d[2] * a[0] - d[0] * a[2]; e1[2] = d[0] * a[1] - d[1] * a[0]
    e1 /= np.sqrt(e1[0] ** 2 + e1[1] ** 2 + e1[2] ** 2)
    e2[0] = d[1] * e1[2] - d[2] * e1[1]; e2[1] = d[2] * e1[0] - d[0] * e1[2]; e2[2] = d[0] * e1[1] - d[1] * e1[0]
    for i in range(n):
        th = ang * ((i + 0.5) / n) ** 0.8; ph = i * 2.399963229728653
        for c in range(3):
            out[i, c] = np.cos(th) * d[c] + np.sin(th) * (np.cos(ph) * e1[c] + np.sin(ph) * e2[c])

@nb.njit(cache=True)
def ray(s, a, b, m, tm, body, rt, mu, tol, res, x):
    """Shoot with burn-side velocity = a + m*b; returns (min distance - target)."""
    for i in range(3):
        x[i] = s[i]; x[3 + i] = a[i] + m * b[i]
    shoot(x, tm, body, 0.02 * rt, mu, tol, res)
    return res[0] - rt

@nb.njit(cache=True)
def record(s, a, b, m, res, body, mu, best):
    mag = 0.0
    for i in range(3): mag += (a[i] + m * b[i] - s[3 + i]) ** 2
    mag = np.sqrt(mag)
    J, oth, inc = leg_cost(mag, res, body, mu)
    if J < best[0] - 1e-10:
        best[0] = J; best[1] = mag; best[2] = oth; best[3] = abs(res[1]); best[4] = inc
        for i in range(3): best[5 + i] = a[i]; best[8 + i] = b[i]
        best[11] = m
        return True
    return False

@nb.njit(cache=True)
def scan_ray(s, a, b, ms, fv, tm, body, rt, mu, tol, best, nearF, nearV):
    res = np.empty(8); x = np.empty(6); nm = ms.shape[0]
    for j in range(nm):
        fv[j] = ray(s, a, b, ms[j], tm, body, rt, mu, tol, res, x)
        k = np.argmax(nearF)
        if abs(fv[j]) < nearF[k]:
            nearF[k] = abs(fv[j])
            for i in range(3): nearV[k, i] = a[i] + ms[j] * b[i]
    for j in range(nm - 1):
        if fv[j] * fv[j + 1] < 0:
            lo = ms[j]; hi = ms[j + 1]; flo = fv[j]
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                fm = ray(s, a, b, mid, tm, body, rt, mu, tol, res, x)
                if fm * flo < 0: hi = mid
                else: lo = mid; flo = fm
            mid = 0.5 * (lo + hi)
            fm = ray(s, a, b, mid, tm, body, rt, mu, tol, res, x)
            if abs(fm) < 3e-6: record(s, a, b, mid, res, body, mu, best)

@nb.njit(cache=True)
def rot(b, e, ang, out):
    """rotate vector b toward unit vector e (perp to b) by ang"""
    n = np.sqrt(b[0] ** 2 + b[1] ** 2 + b[2] ** 2)
    for i in range(3): out[i] = np.cos(ang) * b[i] + np.sin(ang) * n * e[i]

@nb.njit(cache=True)
def refine(s, tm, body, rt, mu, tol, best):
    """Pattern search over the ray direction; magnitude re-solved by secant so the periapsis constraint holds."""
    if best[0] > 1e8: return
    res = np.empty(8); x = np.empty(6); a = best[5:8].copy(); nb_ = np.empty(3); e1 = np.empty(3); e2 = np.empty(3)
    delta = 0.12
    for _lvl in range(8):
        for _it in range(4):
            b = best[8:11].copy(); m = best[11]; improved = False
            bn = np.sqrt(b[0] ** 2 + b[1] ** 2 + b[2] ** 2)
            t = np.array([1.0, 0, 0]) if abs(b[0]) < 0.9 * bn else np.array([0, 1.0, 0])
            e1[0] = b[1] * t[2] - b[2] * t[1]; e1[1] = b[2] * t[0] - b[0] * t[2]; e1[2] = b[0] * t[1] - b[1] * t[0]
            e1 /= np.sqrt(e1[0] ** 2 + e1[1] ** 2 + e1[2] ** 2)
            e2[0] = (b[1] * e1[2] - b[2] * e1[1]) / bn; e2[1] = (b[2] * e1[0] - b[0] * e1[2]) / bn; e2[2] = (b[0] * e1[1] - b[1] * e1[0]) / bn
            for q in range(4):
                if q == 0: rot(b, e1, delta, nb_)
                elif q == 1: rot(b, e1, -delta, nb_)
                elif q == 2: rot(b, e2, delta, nb_)
                else: rot(b, e2, -delta, nb_)
                m0 = m; f0 = ray(s, a, nb_, m0, tm, body, rt, mu, tol, res, x)
                m1 = m * (1 + 1e-4) + 1e-7; ok = abs(f0) < 1e-6
                if not ok:
                    f1 = ray(s, a, nb_, m1, tm, body, rt, mu, tol, res, x)
                    for _s in range(12):
                        if abs(f1) < 1e-6: ok = True; m0 = m1; break
                        if f1 == f0: break
                        m2 = m1 - f1 * (m1 - m0) / (f1 - f0)
                        if not (m2 > 0.2 * m and m2 < 5 * m): break
                        m0 = m1; f0 = f1; m1 = m2
                        f1 = ray(s, a, nb_, m1, tm, body, rt, mu, tol, res, x)
                if ok:
                    if record(s, a, nb_, m0, res, body, mu, best): improved = True
            if not improved: break
        delta *= 0.5

@nb.njit(cache=True)
def target(s, v, tm, body, rt, mu, tol, best):
    """Minimum-norm Newton correction of the burn-side velocity v until periapsis radius = rt; then record."""
    res = np.empty(8); x = np.empty(6); zero = np.zeros(3); g = np.empty(3); w = np.empty(3); one = 1.0
    f0 = ray(s, zero, v, one, tm, body, rt, mu, tol, res, x)
    for _ in range(25):
        if abs(f0) < 1e-6:
            n = np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
            for i in range(3): w[i] = v[i] / n
            ray(s, zero, w, n, tm, body, rt, mu, tol, res, x)
            record(s, zero, w, n, res, body, mu, best)
            return
        g2 = 0.0
        for i in range(3):
            for c in range(3): w[c] = v[c]
            w[i] += 1e-6
            g[i] = (ray(s, zero, w, one, tm, body, rt, mu, tol, res, x) - f0) / 1e-6; g2 += g[i] * g[i]
        if g2 < 1e-12: return
        step = -f0 / g2; sn = abs(step) * np.sqrt(g2)
        if sn > 0.03: step *= 0.03 / sn
        okk = False
        for _ls in range(8):
            for c in range(3): w[c] = v[c] + step * g[c]
            f1 = ray(s, zero, w, one, tm, body, rt, mu, tol, res, x)
            if abs(f1) < abs(f0):
                for c in range(3): v[c] = w[c]
                f0 = f1; okk = True; break
            step *= 0.5
        if not okk: return

@nb.njit(cache=True)
def leg(P, dirs, mags, cdirs, spd, tmax, body, rt, mu, tol):
    """For each phase state in P: cheapest single-burn leg (<= tmax) to a periapsis of radius rt at the body.
    body 0: tanker LEO -> depot (integrated backward; burn = orbit insertion; other = TLI from circular LEO).
    body 1: depot -> polar low lunar orbit (forward; burn = departure; other = LOI + plane change to 90 deg)."""
    nph = P.shape[0]; out = np.empty((nph, 12))
    sgn = -1.0 if body == 0 else 1.0
    tm = -tmax if body == 0 else tmax
    fv = np.empty(mags.shape[0]); fv2 = np.empty(spd.shape[0])
    zero = np.zeros(3); u = np.empty(3); e = np.empty(3); cd = np.empty((cdirs.shape[0], 3))
    for p in range(nph):
        s = P[p]; bestA = np.empty(12); bestA[0] = 1e9; bestB = np.empty(12); bestB[0] = 1e9; bestC = np.empty(12); bestC[0] = 1e9
        nearF = np.full(4, 1e9); nearV = np.zeros((4, 3)); nearF2 = np.full(4, 1e9); nearV2 = np.zeros((4, 3))
        a = s[3:6].copy()
        for q in range(dirs.shape[0]):
            for i in range(3): e[i] = sgn * dirs[q, i]
            scan_ray(s, a, e, mags, fv, tm, body, rt, mu, tol, bestA, nearF, nearV)
        vn = np.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
        for i in range(3): u[i] = a[i] / vn
        cone(u, 1.3, cdirs.shape[0], cd)
        for q in range(cdirs.shape[0]):
            scan_ray(s, zero, cd[q], spd, fv2, tm, body, rt, mu, tol, bestB, nearF2, nearV2)
        refine(s, tm, body, rt, mu, tol, bestA); refine(s, tm, body, rt, mu, tol, bestB)
        for k in range(4):
            if bestA[0] < 1e8 or bestB[0] < 1e8: break
            cand = np.empty(12); cand[0] = 1e9
            if nearF[k] < 1e8:
                target(s, nearV[k].copy(), tm, body, rt, mu, tol, cand); refine(s, tm, body, rt, mu, tol, cand)
                if cand[0] < bestC[0]: bestC = cand.copy()
            cand[0] = 1e9
            if nearF2[k] < 1e8:
                target(s, nearV2[k].copy(), tm, body, rt, mu, tol, cand); refine(s, tm, body, rt, mu, tol, cand)
                if cand[0] < bestC[0]: bestC = cand.copy()
        o = bestA
        if bestB[0] < o[0]: o = bestB
        if bestC[0] < o[0]: o = bestC
        out[p] = o
    return out

@nb.njit(cache=True)
def special_phases(s0, T, nph, mu):
    """nph uniform-in-time states plus the closest-Moon and closest-Earth states. Returns (states, phase fractions)."""
    res = np.empty(8); out = np.empty((nph + 2, 6)); ph = np.empty(nph + 2)
    for j in range(nph):
        out[j] = propagate(s0, T * j / nph, mu, 1e-11); ph[j] = j / nph
    shoot(s0, T, 1, 0.0, mu, 1e-11, res); out[nph] = res[2:8]; ph[nph] = res[1] / T
    shoot(s0, T, 0, 0.0, mu, 1e-11, res); out[nph + 1] = res[2:8]; ph[nph + 1] = res[1] / T
    return out, ph

@nb.njit(cache=True, parallel=True)
def legs_batch(S, T, nph, dirs, mags, cdirs, spd, tmax, body, rt, mu, tol):
    n = S.shape[0]; out = np.empty((n, nph + 2, 13))
    for i in nb.prange(n):
        P, ph = special_phases(S[i], T[i], nph, mu)
        R = leg(P, dirs, mags, cdirs, spd, tmax, body, rt, mu, tol)
        out[i, :, :12] = R; out[i, :, 12] = ph
    return out

@nb.njit(cache=True, parallel=True)
def polish_batch(S, T, nph, L, tmax, body, rt, mu, tol):
    """Re-converge every stored leg at tight integration tolerance (Newton on periapsis radius). Unconverged -> J = 1e9."""
    n = S.shape[0]; out = np.empty((n, nph + 2, 13))
    tm = -tmax if body == 0 else tmax
    for i in nb.prange(n):
        P, ph = special_phases(S[i], T[i], nph, mu)
        for p in range(nph + 2):
            cand = np.empty(12); cand[0] = 1e9
            if L[i, p, 0] < 1e8:
                v = np.empty(3)
                for c_ in range(3): v[c_] = L[i, p, 5 + c_] + L[i, p, 11] * L[i, p, 8 + c_]
                target(P[p], v, tm, body, rt, mu, tol, cand)
                refine(P[p], tm, body, rt, mu, tol, cand)
            out[i, p, :12] = cand; out[i, p, 12] = ph[p]
    return out

def fib_sphere(n):
    i = np.arange(n) + 0.5
    ph = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
