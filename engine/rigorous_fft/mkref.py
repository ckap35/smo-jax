import sys, numpy as np, time
from cmp_fmmax import *
P,M=float(sys.argv[1]),int(sys.argv[2]); nx=4*M+1
mask = ~pattern(P, nx, [(0.3*P,0.7*P,0.25*P,0.65*P)])
t=time.time()
r=run(P,M,nx,mask,cache=f'cache/c{int(P)}_{M}.pkl',q=4,n_mid=1,tol=1e-2)
print('done', time.time()-t, r['t_fmmax'], r['t_fmmax_abs'], flush=True)
