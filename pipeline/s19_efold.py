"""Monodromy-based e-fold time for every scored orbit (replaces catalog stability index, which is wrong for planar families)."""
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.integrate import solve_ivp
import cr3bp as c
D = pd.read_parquet('catalog.parquet'); mu = c.MU
def f(t,s):
    x,y,z,vx,vy,vz=s; r1=np.sqrt((x+mu)**2+y*y+z*z); r2=np.sqrt((x-1+mu)**2+y*y+z*z)
    return [vx,vy,vz,2*vy+x-(1-mu)*(x+mu)/r1**3-mu*(x-1+mu)/r2**3,-2*vx+y-(1-mu)*y/r1**3-mu*y/r2**3,-(1-mu)*z/r1**3-mu*z/r2**3]
def var(t, Y):
    s = Y[:6]; P = Y[6:].reshape(6,6); x,y,z = s[:3]
    r1=np.sqrt((x+mu)**2+y*y+z*z); r2=np.sqrt((x-1+mu)**2+y*y+z*z)
    p1=np.array([x+mu,y,z]); p2=np.array([x-1+mu,y,z])
    U = np.diag([1.,1.,0.]) - (1-mu)*(np.eye(3)/r1**3 - 3*np.outer(p1,p1)/r1**5) - mu*(np.eye(3)/r2**3 - 3*np.outer(p2,p2)/r2**5)
    A = np.zeros((6,6)); A[:3,3:] = np.eye(3); A[3:,:3] = U; A[3,4] = 2; A[4,3] = -2
    return np.concatenate([f(t,s), (A@P).ravel()])
def one(i):
    r = D.loc[i]; Y0 = np.concatenate([[r.x,r.y,r.z,r.vx,r.vy,r.vz], np.eye(6).ravel()])
    sol = solve_ivp(var, [0, r.period], Y0, method='DOP853', rtol=1e-11, atol=1e-12)
    lam = np.abs(np.linalg.eigvals(sol.y[6:,-1].reshape(6,6))).max()
    return i, lam, (r.period_d/np.log(lam) if lam > 1.001 else np.inf)
if __name__ == '__main__':
    d = pd.read_parquet('final_scores.parquet'); ids = list(d.index)
    with Pool(2) as p: out = p.map(one, ids, chunksize=4)
    E = pd.DataFrame(out, columns=['id','lam_max','efold_mono']).set_index('id')
    E.to_parquet('efold_mono.parquet')
    j = d[['branch','efold_d']].join(E); j['ratio'] = j.efold_mono/j.efold_d
    g = j[np.isfinite(j.efold_d)&np.isfinite(j.efold_mono)].groupby('branch').ratio.agg(['count','median','min','max'])
    print(g.round(2).to_string())
