import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = pd.read_parquet('final_scores.parquet'); R = R[np.isfinite(R.Lh)].copy(); R['L'] = R.Lh
R.loc[171992, 'name'] = '3:1 resonant'; R.loc[18533, 'name'] = 'Axial L4 #6838'
R.loc[R.name == 'NRHO 9:2 (L2 S)', 'name'] = 'NRHO 9:2'
OFF = {'NRHO 9:2': (8, 10), 'DRO 70,000 km': (10, 14), 'L2 halo (14.3 d)': (10, -16), 'L1 halo (12 d)': (8, 10), '3:1 resonant': (-70, 10), 'Axial L4 #6838': (8, -16)}
grp = {'halo': 'Halo (incl. NRHO)', 'lyap': 'Lyapunov', 'axia': 'Axial', 'vert': 'Vertical', 'butt': 'Butterfly / dragonfly', 'drag': 'Butterfly / dragonfly',
       'dro': 'DRO / DPO / LPO', 'dpo': 'DRO / DPO / LPO', 'lpo': 'DRO / DPO / LPO', 'res': 'Resonant', 'long': 'L4/L5 planar', 'shor': 'L4/L5 planar'}
def gp(b):
    for kk in sorted(grp, key=len, reverse=True):
        if b.startswith(kk): return grp[kk]
    return 'Other'
R['grp'] = [gp(b) for b in R.branch]
cols = dict(zip(sorted(R.grp.unique()), ['#2a6fdb', '#e8590c', '#2f9e44', '#9c36b5', '#c2255c', '#1098ad', '#f59f00', '#5c5f66']))
base = R[R.name != '']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
# Fig 1: logistics floor vs perilune altitude
fig, ax = plt.subplots(figsize=(8, 4.8))
for g, d in R.groupby('grp'):
    ax.scatter(d.perilune_alt_km, d.L / 1000, s=16, color=cols[g], alpha=0.75, label=g, lw=0)
bins = [100, 300, 1000, 3000, 10000, 30000, 1e6]
R['cls'] = pd.cut(R.perilune_alt_km, bins, include_lowest=True)
m2 = R.groupby('cls', observed=True).L2.min(); m3 = R.groupby('cls', observed=True).L.min()
xc = [np.sqrt(b.left * b.right) for b in m3.index]
ax.step(bins[:-1] + [bins[-1]], list(m3.values / 1000) + [m3.values[-1] / 1000], where='post', color='k', lw=1.5, label='Best in class, with flyby')
ax.step(bins[:-1] + [bins[-1]], list(m2.values / 1000) + [m2.values[-1] / 1000], where='post', color='k', lw=1, ls='--', label='Best in class, two-burn only')
for _, b in base.iterrows():
    ax.annotate(b['name'], (b.perilune_alt_km, b.L / 1000), xytext=OFF.get(b['name'], (6, 8)), textcoords='offset points', fontsize=8.5)
    ax.scatter(b.perilune_alt_km, b.L / 1000, s=40, facecolor='none', edgecolor='k', lw=1.2)
ax.set_xscale('log'); ax.set_ylim(4.6, 7.0); ax.set_xlabel('Closest approach to the Moon (perilune altitude, km)'); ax.set_ylabel('Logistics delta-v (km/s)')
ax.set_title('The best depot orbit costs about the same at every distance from the Moon', loc='left', fontsize=11)
ax.legend(fontsize=7.5, ncol=2, frameon=False, loc='upper left'); fig.tight_layout(); fig.savefig('fig1_floor.png', dpi=170)
# Fig 2: trade logistics vs lander wait, colour = stability
fig, ax = plt.subplots(figsize=(8, 4.6))
ef = np.clip(R.efold_d.replace(np.inf, 1e4), 1, 1e4)
sc = ax.scatter(R.wait.clip(0.05), R.L / 1000, c=np.log10(ef), cmap='viridis', s=18, lw=0)
for _, b in base.iterrows():
    ax.annotate(b['name'], (max(b.wait, 0.05), b.L / 1000), xytext=OFF.get(b['name'], (6, 6)), textcoords='offset points', fontsize=8.5)
    ax.scatter(max(b.wait, 0.05), b.L / 1000, s=40, facecolor='none', edgecolor='k', lw=1.2)
ax.set_xscale('log'); ax.set_ylim(4.6, 7.0); ax.set_xlabel('Longest lander wait for a cheap departure (days)'); ax.set_ylabel('Logistics delta-v (km/s)')
cb = fig.colorbar(sc, ax=ax); cb.set_label('log10 e-folding time of errors (days); higher = more stable')
ax.set_title('With fuel cost flat, lander wait and stability decide the depot orbit', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig('fig2_trade.png', dpi=170)
# Fig 3: flyby saving vs perilune
d = R[R.has3 & R.E3.notna()]
fig, ax = plt.subplots(figsize=(8, 4))
for g, dd in d.groupby('grp'):
    ax.scatter(dd.perilune_alt_km, (dd.E2 - np.minimum(dd.E2, dd.E3)), s=16, color=cols[g], label=g, lw=0, alpha=0.8)
ax.set_xscale('log'); ax.set_xlabel('Perilune altitude (km)'); ax.set_ylabel('Tanker saving from a powered flyby (m/s)')
ax.set_title('A powered lunar flyby saves up to ~800 m/s, unevenly across families', loc='left', fontsize=11)
ax.legend(fontsize=7.5, ncol=2, frameon=False); fig.tight_layout(); fig.savefig('fig3_flyby_gain.png', dpi=170)

# Fig 4: axial L4 family end vs NRHO
A = R[(R.branch == 'axial_L4') & (R.perilune_alt_km < 12000)].sort_values('perilune_alt_km'); n = R.loc[64788]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
a1.plot(A.perilune_alt_km, A.Lh, 'o-', color='#2f9e44', ms=4, label='Axial L4 family, near-Moon end')
a1.scatter([n.perilune_alt_km], [n.Lh], color='#2a6fdb', s=50, zorder=3, label='NRHO 9:2'); a1.axhline(n.Lh, color='#2a6fdb', lw=0.8, ls=':')
a1.set_xscale('log'); a1.set_xlabel('Perilune altitude (km)'); a1.set_ylabel('Logistics delta-v, round trip (m/s)'); a1.legend(frameon=False, fontsize=8)
a2.plot(A.perilune_alt_km, A.efold_d, 'o-', color='#2f9e44', ms=4); a2.scatter([n.perilune_alt_km], [n.efold_d], color='#2a6fdb', s=50, zorder=3)
a2.axhline(n.efold_d, color='#2a6fdb', lw=0.8, ls=':'); a2.set_xscale('log'); a2.set_xlabel('Perilune altitude (km)'); a2.set_ylabel('Error e-folding time (days)')
fig.suptitle('Near the Moon, axial L4 orbits are about 100 m/s cheaper than the NRHO and more stable below ~2,700 km perilune', x=0.02, ha='left', fontsize=10.5)
fig.tight_layout(); fig.savefig('fig4_axial.png', dpi=170)
# Fig 5: geometry of NRHO, axial L4 #6838, 3:1 resonant (rotating frame, Moon-centred, 1000 km)
import cr3bp as c
from scipy.integrate import solve_ivp
from s19_efold import f as rhs
D = pd.read_parquet('catalog.parquet'); mu = c.MU; LU = c.LU
fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.4))
for i, nm, col in ((64788, 'NRHO 9:2', '#2a6fdb'), (18533, 'Axial L4 #6838', '#2f9e44'), (171992, '3:1 resonant', '#e8590c')):
    r = D.loc[i]; Y = solve_ivp(rhs, [0, r.period], [r.x, r.y, r.z, r.vx, r.vy, r.vz], method='DOP853', rtol=1e-11, atol=1e-12, dense_output=True).sol(np.linspace(0, r.period, 4000))
    X = (Y[0] - 1 + mu) * LU / 1e3; Yy = Y[1] * LU / 1e3; Z = Y[2] * LU / 1e3
    axs[0].plot(X, Yy, color=col, lw=1.1, label=nm); axs[1].plot(X, Z, color=col, lw=1.1)
for a, yl in zip(axs, ('y (1000 km)', 'z (1000 km)')):
    a.scatter([0], [0], s=30, color='#868e96', zorder=3); a.scatter([-LU / 1e3], [0], s=60, color='#1c7ed6', zorder=3)
    a.set_xlabel('x from Moon (1000 km)'); a.set_ylabel(yl); a.set_aspect('equal', 'datalim')
axs[0].set_xlim(-420, 120); axs[1].set_xlim(-120, 120); axs[1].set_ylim(-90, 130)
axs[0].legend(frameon=False, fontsize=8, loc='lower left')
fig.suptitle('Orbit shapes in the Earth-Moon rotating frame (grey dot Moon, blue dot Earth)', x=0.02, ha='left', fontsize=10.5)
fig.tight_layout(); fig.savefig('fig5_geometry.png', dpi=170)
print('figures written')
