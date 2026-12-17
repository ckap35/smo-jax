import sys, numpy as np, time, torch
from cmp_fmmax import *
P,M=float(sys.argv[1]),int(sys.argv[2]); nx=4*M+1
q=int(sys.argv[3]); thr=None if sys.argv[4]=='all' else float(sys.argv[4]); prec=None if sys.argv[4]=='none' else 'block'
if sys.argv[4]=='none': thr=None
cache=f'cache/c{int(P)}_{M}.pkl'
import os
mask = ~pattern(P, nx, [(0.3*P,0.7*P,0.25*P,0.65*P)])
r=run(P,M,nx,mask,cache=cache if os.path.exists(cache) else None, fmmax_ref=os.path.exists(cache), q=q,n_mid=2,wmin_frac=0.02,tol=1e-11, restart=150, maxit=300, prec=prec, kz_thr=thr)
h=np.array(r['hist']); f=lambda t: int(np.argmax(h<t)) if (h<t).any() else -1
print(sys.argv[1:], r['its'], f"its to 1e-4/1e-6/1e-8: {f(1e-4)} {f(1e-6)} {f(1e-8)} err_all {r.get('err_all',0):.2e} prop {r.get('err_prop',0):.2e} t {r['t_solve']:.1f}s prec {r.get('t_prec',0):.1f}s n_prec {r.get('n_prec',0)} memprec {r.get('mem_prec',0)/1e6:.0f}MB", flush=True)
