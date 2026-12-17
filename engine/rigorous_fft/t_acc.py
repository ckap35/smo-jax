import sys, numpy as np, time, torch, os, json
from cmp_fmmax import *
P,M=200.,15; nx=4*M+1
mask = ~pattern(P, nx, [(0.3*P,0.7*P,0.25*P,0.65*P)])
out=[]
for q,nm,wf,dt,thr,tol in [(8,2,0.02,torch.complex128,1.0,1e-10),(6,2,0.02,torch.complex128,1.0,1e-8),(8,2,0.02,torch.complex64,1.0,1e-5),(6,1,0.03,torch.complex64,1.0,1e-4)]:
    t=time.time()
    r=run(P,M,nx,mask,cache='cache/c200_15.pkl',q=q,n_mid=nm,wmin_frac=wf,tol=tol,restart=100,maxit=200,prec='block',kz_thr=thr,dtype=dt)
    d=dict(q=q,panels=r['S'].P,dtype=str(dt),thr=thr,tol=tol,its=r['its'],err_all=float(r['err_all']),err_prop=float(r['err_prop']),t_solve=r['t_solve'],t_prec=r['t_prec'],n_prec=r['n_prec'])
    print(d, flush=True); out.append(d)
json.dump(out,open('res_acc200.json','w'),indent=1)
