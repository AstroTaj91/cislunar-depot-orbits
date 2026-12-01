import pandas as pd, numpy as np, cr3bp as c
D=pd.read_parquet('catalog.parquet'); SYN=29.530589/27.321661
def pick(br,col,val):
    h=D[D.branch==br]; return (h[col]-val).abs().idxmin()
BASE={'NRHO 9:2 (L2 S)':pick('halo_L2_S','period',2*np.pi*SYN*2/9),
      'DRO 70,000 km':pick('dro','min_rM',70000/c.LU),
      'L2 halo (14.3 d)':pick('halo_L2_S','period_d',14.3),
      'L1 halo (12 d)':pick('halo_L1_S','period_d',12.0)}
