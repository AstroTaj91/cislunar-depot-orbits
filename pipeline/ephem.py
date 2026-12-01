"""High-fidelity cislunar force model.
Moon-centred inertial frame (ICRF axes). Units: LU = 384,400 km, TU = 375,190 s (same as the CR3BP code).
Forces: Moon point mass + lunar gravity field to degree/order 3 (GRAIL-class coefficients, principal-axis frame
from DE421 librations), Earth and Sun third-body point masses from JPL DE421.
"""
import os, numpy as np, numba as nb, de421

LU = 384400.0; TU = 375190.0; DAY = 86400.0
_p = os.path.dirname(de421.__file__)
_c = {(k.decode() if isinstance(k, bytes) else k): v for k, v in np.load(_p + '/constants.npy', allow_pickle=True)}
JA, JO, EMRAT, AU = float(_c['jalpha']), float(_c['jomega']), float(_c['EMRAT']), float(_c['AU'])
GM_EMB = float(_c['GMB']) * AU**3 / DAY**2; GM_SUN = float(_c['GMS']) * AU**3 / DAY**2
GM_E = GM_EMB * EMRAT / (1 + EMRAT); GM_M = GM_EMB / (1 + EMRAT)
K = LU**3 / TU**2                      # km^3/s^2 per nondim GM
mE, mM, mS = GM_E / K, GM_M / K, GM_SUN / K
R_MOON = 1738.0 / LU                   # gravity reference radius
JD0 = 2461406.5                        # 2027-01-01 00:00 TDB (epoch of t = 0)

# GRAIL-class normalized coefficients (GL0660B-like), degree/order 3: (n, m, Cnm, Snm)
_NORM = [(2, 0, -9.0880e-5, 0.0), (2, 2, 3.4673e-5, 0.0), (3, 0, -3.1975e-6, 0.0), (3, 1, 2.6359e-5, 5.4507e-6),
         (3, 2, 1.4174e-5, 4.8829e-6), (3, 3, 1.2282e-5, -1.7752e-6)]
from math import factorial, sqrt
def _unnorm(n, m):
    return sqrt((2 - (m == 0)) * (2 * n + 1) * factorial(n - m) / factorial(n + m))
SH = np.array([[n, m, C * _unnorm(n, m), S * _unnorm(n, m)] for n, m, C, S in _NORM])

def _slice(name, jd_a, jd_b):
    A = np.load(_p + f'/jpl-{name}.npy'); n = A.shape[0]; dps = (JO - JA) / n
    i0 = int((jd_a - JA) // dps); i1 = int((jd_b - JA) // dps) + 1
    return np.ascontiguousarray(A[i0:i1]), JA + i0 * dps, dps

def tables(days=800.0):
    out = []
    for nm in ('moon', 'earthmoon', 'sun', 'librations'):
        A, j0, dps = _slice(nm, JD0 - 10, JD0 + days + 10)
        out += [A, np.array([j0, dps])]
    return tuple(out)

@nb.njit(cache=True)
def cheb(A, info, jd, out, dout):
    """Position (km or rad) and derivative per day."""
    dps = info[1]; idx = int((jd - info[0]) // dps); off = jd - info[0] - idx * dps
    if idx < 0: idx = 0
    if idx >= A.shape[0]: idx = A.shape[0] - 1; off = jd - info[0] - idx * dps
    x = 2.0 * off / dps - 1.0; nc = A.shape[2]
    T = np.empty(nc); dT = np.empty(nc); T[0] = 1.0; T[1] = x; dT[0] = 0.0; dT[1] = 1.0
    for i in range(2, nc):
        T[i] = 2 * x * T[i-1] - T[i-2]; dT[i] = 2 * T[i-1] + 2 * x * dT[i-1] - dT[i-2]
    for a in range(A.shape[1]):
        p = 0.0; d = 0.0
        for i in range(nc): p += A[idx, a, i] * T[i]; d += A[idx, a, i] * dT[i]
        out[a] = p; dout[a] = d * 2.0 / dps
    return

@nb.njit(cache=True)
def bodies(t, P, rE, vE, rS, Rpa):
    """Earth and Sun relative to Moon (nondim pos/vel), PA rotation matrix ICRF->PA at nondim time t."""
    jd = JD0 + t * TU / DAY
    m = np.empty(3); dm = np.empty(3); b = np.empty(3); db = np.empty(3); s = np.empty(3); ds = np.empty(3); l = np.empty(3); dl = np.empty(3)
    cheb(P[0], P[1], jd, m, dm); cheb(P[2], P[3], jd, b, db); cheb(P[4], P[5], jd, s, ds); cheb(P[6], P[7], jd, l, dl)
    f = EMRAT / (1 + EMRAT)
    for i in range(3):
        rE[i] = -m[i] / LU; vE[i] = -dm[i] / DAY * TU / LU
        moon = b[i] + m[i] * f
        rS[i] = (s[i] - moon) / LU
    phi, th, psi = l[0], l[1], l[2]
    c1, s1, c2, s2, c3, s3 = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(psi), np.sin(psi)
    # R = Rz(psi) Rx(theta) Rz(phi)
    Rpa[0, 0] = c3 * c1 - s3 * c2 * s1; Rpa[0, 1] = c3 * s1 + s3 * c2 * c1; Rpa[0, 2] = s3 * s2
    Rpa[1, 0] = -s3 * c1 - c3 * c2 * s1; Rpa[1, 1] = -s3 * s1 + c3 * c2 * c1; Rpa[1, 2] = c3 * s2
    Rpa[2, 0] = s2 * s1; Rpa[2, 1] = -s2 * c1; Rpa[2, 2] = c2

@nb.njit(cache=True)
def _U(x, y, z, SHc):
    """Non-central lunar potential (nondim) in PA frame, degree<=3 via explicit associated Legendre."""
    r2 = x * x + y * y + z * z; r = np.sqrt(r2); u = z / r; lam = np.arctan2(y, x); sq = np.sqrt(max(0.0, 1 - u * u))
    U = 0.0
    for k in range(SHc.shape[0]):
        n = int(SHc[k, 0]); m = int(SHc[k, 1]); C = SHc[k, 2]; S = SHc[k, 3]
        if n == 2:
            P = (1.5 * u * u - 0.5) if m == 0 else (3 * u * sq if m == 1 else 3 * sq * sq)
        else:
            if m == 0: P = 0.5 * (5 * u**3 - 3 * u)
            elif m == 1: P = 1.5 * (5 * u * u - 1) * sq
            elif m == 2: P = 15 * u * sq * sq
            else: P = 15 * sq**3
        U += (R_MOON / r)**n * P * (C * np.cos(m * lam) + S * np.sin(m * lam))
    return mM / r * U

@nb.njit(cache=True)
def accel(t, r, P, SHc, sun, out):
    rE = np.empty(3); vE = np.empty(3); rS = np.empty(3); R = np.empty((3, 3))
    bodies(t, P, rE, vE, rS, R)
    d = np.sqrt(r[0]**2 + r[1]**2 + r[2]**2)
    dE = np.empty(3); dS = np.empty(3)
    for i in range(3): dE[i] = rE[i] - r[i]; dS[i] = rS[i] - r[i]
    nE = np.sqrt(dE[0]**2 + dE[1]**2 + dE[2]**2); nE0 = np.sqrt(rE[0]**2 + rE[1]**2 + rE[2]**2)
    nS = np.sqrt(dS[0]**2 + dS[1]**2 + dS[2]**2); nS0 = np.sqrt(rS[0]**2 + rS[1]**2 + rS[2]**2)
    for i in range(3):
        out[i] = -mM * r[i] / d**3 + mE * (dE[i] / nE**3 - rE[i] / nE0**3)
        if sun: out[i] += mS * (dS[i] / nS**3 - rS[i] / nS0**3)
    if SHc.shape[0] > 0:
        p = R @ r; g = np.empty(3); h = 1e-7
        for i in range(3):
            q1 = p.copy(); q2 = p.copy(); q1[i] += h; q2[i] -= h
            g[i] = (_U(q1[0], q1[1], q1[2], SHc) - _U(q2[0], q2[1], q2[2], SHc)) / (2 * h)
        gi = R.T @ g
        for i in range(3): out[i] += gi[i]

@nb.njit(cache=True)
def rhs(t, s, P, SHc, sun, stm, ds):
    a = np.empty(3); accel(t, s[:3], P, SHc, sun, a)
    for i in range(3): ds[i] = s[3 + i]; ds[3 + i] = a[i]
    if stm:
        # point-mass gravity gradient (Moon, Earth, Sun); harmonics omitted from the STM only
        rE = np.empty(3); vE = np.empty(3); rS = np.empty(3); R = np.empty((3, 3)); bodies(t, P, rE, vE, rS, R)
        G = np.zeros((3, 3))
        for (c, m) in ((np.zeros(3), mM), (rE, mE), (rS, mS)):
            if m == mS and not sun: continue
            dd = s[:3] - c; n = np.sqrt(dd[0]**2 + dd[1]**2 + dd[2]**2)
            for i in range(3):
                for j in range(3):
                    G[i, j] += m * (3 * dd[i] * dd[j] / n**5 - (1.0 if i == j else 0.0) / n**3)
        Phi = s[6:].reshape(6, 6); dPhi = np.empty((6, 6))
        for j in range(6):
            for i in range(3): dPhi[i, j] = Phi[3 + i, j]
            for i in range(3):
                acc = 0.0
                for k in range(3): acc += G[i, k] * Phi[k, j]
                dPhi[3 + i, j] = acc
        ds[6:] = dPhi.ravel()

@nb.njit(cache=True)
def prop(s0, t0, t1, P, SHc, sun, stm, tol):
    """Adaptive RK Dormand-Prince 5(4). Returns final state (6 or 42)."""
    n = s0.shape[0]; s = s0.copy(); k = np.empty((7, n)); tmp = np.empty(n); out = np.empty(n)
    t = t0; sg = 1.0 if t1 >= t0 else -1.0; h = sg * 1e-3
    for _ in range(5000000):
        if sg * (t1 - t) <= 1e-14: break
        if sg * (t + h - t1) > 0: h = t1 - t
        rhs(t, s, P, SHc, sun, stm, k[0])
        for i in range(n): tmp[i] = s[i] + h * 0.2 * k[0, i]
        rhs(t + 0.2 * h, tmp, P, SHc, sun, stm, k[1])
        for i in range(n): tmp[i] = s[i] + h * (3/40 * k[0, i] + 9/40 * k[1, i])
        rhs(t + 0.3 * h, tmp, P, SHc, sun, stm, k[2])
        for i in range(n): tmp[i] = s[i] + h * (44/45 * k[0, i] - 56/15 * k[1, i] + 32/9 * k[2, i])
        rhs(t + 0.8 * h, tmp, P, SHc, sun, stm, k[3])
        for i in range(n): tmp[i] = s[i] + h * (19372/6561 * k[0, i] - 25360/2187 * k[1, i] + 64448/6561 * k[2, i] - 212/729 * k[3, i])
        rhs(t + 8/9 * h, tmp, P, SHc, sun, stm, k[4])
        for i in range(n): tmp[i] = s[i] + h * (9017/3168 * k[0, i] - 355/33 * k[1, i] + 46732/5247 * k[2, i] + 49/176 * k[3, i] - 5103/18656 * k[4, i])
        rhs(t + h, tmp, P, SHc, sun, stm, k[5])
        for i in range(n): out[i] = s[i] + h * (35/384 * k[0, i] + 500/1113 * k[2, i] + 125/192 * k[3, i] - 2187/6784 * k[4, i] + 11/84 * k[5, i])
        rhs(t + h, out, P, SHc, sun, stm, k[6])
        err = 0.0
        for i in range(6):
            e = h * (71/57600 * k[0, i] - 71/16695 * k[2, i] + 71/1920 * k[3, i] - 17253/339200 * k[4, i] + 22/525 * k[5, i] - 1/40 * k[6, i])
            err = max(err, abs(e) / (1.0 + max(abs(s[i]), abs(out[i]))))
        if err <= tol:
            t += h
            for i in range(n): s[i] = out[i]
        h *= min(4.0, max(0.2, 0.9 * (tol / (err + 1e-300)) ** 0.2))
    return s

@nb.njit(cache=True)
def prop_dense(s0, t0, t1, npts, P, SHc, sun, tol):
    """States at npts equally spaced times in [t0, t1]."""
    ts = np.linspace(t0, t1, npts); Y = np.empty((npts, 6)); Y[0] = s0; s = s0.copy()
    for i in range(1, npts):
        s = prop(s, ts[i-1], ts[i], P, SHc, sun, False, tol); Y[i] = s
    return ts, Y

def rot_frame(t, P):
    """Instantaneous Earth-Moon rotating frame at nondim time t: (C, l, ldot, thdot) with C columns = x,y,z axes in ICRF."""
    rE = np.empty(3); vE = np.empty(3); rS = np.empty(3); R = np.empty((3, 3)); bodies(t, P, rE, vE, rS, R)
    r = -rE; v = -vE; l = np.linalg.norm(r); x = r / l; hvec = np.cross(r, v); z = hvec / np.linalg.norm(hvec); y = np.cross(z, x)
    return np.column_stack([x, y, z]), l, np.dot(r, v) / l, np.linalg.norm(hvec) / l**2

def cr3bp_to_inertial(st, t, P, mu, pulsate=False):
    """CR3BP rotating state (barycentric, nondim) -> Moon-centred inertial nondim state at time t.
    pulsate=False keeps Moon-centred distances fixed (best near the Moon); True scales by the instantaneous Earth-Moon distance."""
    C, l, ld, w = rot_frame(t, P)
    if not pulsate: l, ld = 1.0, 0.0
    rho = np.array([st[0] - (1 - mu), st[1], st[2]]); rhod = st[3:6]
    pos = C @ (l * rho)
    vel = C @ (ld * rho + l * w * rhod) + np.cross(w * C[:, 2], pos)
    return np.concatenate([pos, vel])

def inertial_to_rot(s, t, P, mu):
    C, l, ld, w = rot_frame(t, P)
    pos = C.T @ s[:3]; vel = C.T @ (s[3:] - np.cross(w * C[:, 2], s[:3]))
    rho = pos / l; rhod = (vel - ld * rho) / (l * w)
    return np.concatenate([rho + np.array([1 - mu, 0, 0]), rhod])
