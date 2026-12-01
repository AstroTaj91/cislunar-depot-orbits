import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
import cr3bp as c; cat = pd.read_parquet("catalog.parquet"); MU = c.MU
d = pd.read_parquet('final_scores.parquet')
mu = MU
def f(t, s):
    x,y,z,vx,vy,vz = s
    r1 = np.sqrt((x+mu)**2+y*y+z*z); r2 = np.sqrt((x-1+mu)**2+y*y+z*z)
    ax = 2*vy + x - (1-mu)*(x+mu)/r1**3 - mu*(x-1+mu)/r2**3
    ay = -2*vx + y - (1-mu)*y/r1**3 - mu*y/r2**3
    az = -(1-mu)*z/r1**3 - mu*z/r2**3
    return [vx,vy,vz,ax,ay,az]
LU=384400.; TU=375190.
for i in [18694, 25697, 64788, 171992]:
    r = cat.loc[i]
    s0 = np.array([r.x,r.y,r.z,r.vx,r.vy,r.vz]); T = r.period
    sol = solve_ivp(f,[0,T],s0,method='DOP853',rtol=1e-13,atol=1e-14,dense_output=True)
    err = np.linalg.norm(sol.y[:3,-1]-s0[:3])*LU
    tt = np.linspace(0,T,20001); Y = sol.sol(tt)
    rm = np.sqrt((Y[0]-1+mu)**2+Y[1]**2+Y[2]**2)*LU
    re = np.sqrt((Y[0]+mu)**2+Y[1]**2+Y[2]**2)*LU
    # monodromy via finite diff
    Phi = np.zeros((6,6)); h=1e-7
    for k in range(6):
        e=np.zeros(6); e[k]=h
        a=solve_ivp(f,[0,T],s0+e,method='DOP853',rtol=1e-13,atol=1e-14).y[:,-1]
        b=solve_ivp(f,[0,T],s0-e,method='DOP853',rtol=1e-13,atol=1e-14).y[:,-1]
        Phi[:,k]=(a-b)/(2*h)
    ev = np.linalg.eigvals(Phi); lam = np.max(np.abs(ev))
    ef = T*TU/86400/np.log(lam) if lam>1+1e-9 else np.inf
    print(f"{i} {r.branch} idx{r.idx} T={T*TU/86400:.2f}d C={r.get('jacobi',np.nan):.4f} closure {err:.3f} km | "
          f"perilune alt {rm.min()-1737.4:.1f} km, apolune {rm.max():.0f} km, min Earth dist {re.min():.0f} km, max {re.max():.0f} | "
          f"max|eig| {lam:.4f} efold {ef:.1f} d | z range {Y[2].min()*LU:.0f}..{Y[2].max()*LU:.0f} km, y range {Y[1].min()*LU:.0f}..{Y[1].max()*LU:.0f}")
    print('   scores:', d.loc[i, ['E2','E3','M','L','cad','wait','efold_d']].round(1).to_dict() if i in d.index else 'not scored')
