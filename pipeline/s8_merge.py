"""Per depot phase, keep the cheaper of the two-burn and three-burn tanker legs."""
import numpy as np, glob
B = np.load('legs_finalP.npz'); ids = [int(x) for x in B['ids']]; E = B['E'].copy(); M = B['M']
src = np.zeros(E.shape[:2], int); nfb = 0
for fn in ('fb_main.npz', 'fb_all.npz'):
    try: Z = np.load(fn)
    except FileNotFoundError: continue
    n = int(Z['done']); F = Z['F'][:n]
    for a, i in enumerate(Z['ids'][:n]):
        b = ids.index(int(i)); nfb += 1
        for p in range(F.shape[1]):
            f = F[a, p]
            if np.isfinite(f[0]) and f[0] < E[b, p, 0]:
                row = np.full(13, np.nan); row[0] = f[0]; row[1] = f[1]; row[2] = f[3]; row[3] = f[4] + f[5]; row[4] = 0.0; row[12] = f[12]
                E[b, p] = row; src[b, p] = 1
np.savez('legs_fbP.npz', ids=np.array(ids), E=E, M=M, done=len(ids), src=src)
print('orbits with three-burn solved:', nfb, '| phases where three-burn wins:', int(src.sum()))
