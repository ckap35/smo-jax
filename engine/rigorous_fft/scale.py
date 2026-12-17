"""runtime / memory / iterations vs mask area, and warm start after an edge move"""
import sys, json, time, math, resource, numpy as np, torch
from setup_euv import *
from rms import SolverE, gmres, build_block_precond, panels_graded
from ml import reflection
from layout import rect_coefs, random_layout

P = float(sys.argv[1]); pix = float(sys.argv[2]); prec_kind = sys.argv[3]   # 'c64' or 'c128'
moves = [float(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else [1.0, 4.0]
thr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
dt = torch.complex64 if prec_kind == 'c64' else torch.complex128
tol = 1e-4 if dt == torch.complex64 else 1e-8
M = int(round(P / pix)); L = 4 * M + 1
k0 = 2 * math.pi / lam
m = np.arange(-M, M + 1); I, J = np.meshgrid(m, m, indexing='ij'); idx = np.stack([I.ravel(), J.ravel()], 1)
Kx = torch.tensor(math.sin(theta) + idx[:, 0] * lam / P); Ky = torch.tensor(idx[:, 1] * lam / P)
D = t_abs * k0
R = reflection(Kx, Ky, [(e, t * k0) for e, t in ml_layers()], n_sub ** 2)
rects = random_layout(P)
out = dict(P_nm=P, pix_nm=pix, M=M, N=len(idx), dtype=prec_kind, tol=tol, thr=thr, n_rects=len(rects))
t0 = time.time()
S = SolverE(Kx, Ky, idx, L, rect_coefs(P, M, rects, n_abs ** 2), D, R, q=8, breaks=panels_graded(D, 0.02 * D, 2, 3.0), dtype=dt)
out["t_setup"] = time.time() - t0; print("setup", out["t_setup"], flush=True)
t0 = time.time()
sel = S.kz128.abs() < thr
Mi = build_block_precond(S, sel); out['t_prec'] = time.time() - t0; out['n_prec'] = int(sel.sum()); out['mem_prec_MB'] = Mi.mem / 1e6
# two polarisations at the 6 deg chief ray: s (Ey) and p (Ex, Ez from solver)
a_inc = torch.zeros(2, 2, S.N, dtype=dt); i0 = int(np.argmin(np.abs(idx).sum(1)))
a_inc[0, 0, i0] = 1; a_inc[1, 1, i0] = 1
def solve(S, Mi, x0=None):
    b = S.rhs(a_inc); shp = b.shape
    bn = torch.linalg.vector_norm(b.reshape(2, -1), dim=1).real
    Aop = lambda v: S.apply(Mi(v.reshape(shp))).reshape(2, -1)
    t = time.time()
    if x0 is None:
        y, its, h = gmres(Aop, b.reshape(2, -1), tol=tol, restart=40, maxit=300, log=lambda i, r: (i % 10 == 0) and print("  it", i, f"{r:.2e}", round(time.time()-t, 1), flush=True))
        x = Mi(y.reshape(shp))
    else:
        r = b - S.apply(x0)
        y, its, h = gmres(Aop, r.reshape(2, -1), tol=tol, restart=40, maxit=300, bnorm=bn)
        x = x0 + Mi(y.reshape(shp))
    tt = time.time() - t
    return x, its, tt, h
x, its, tt, h = solve(S, Mi)
out.update(its_cold=its, t_solve=tt, t_per_it=tt / max(its, 1), n_unknowns=int(x[0].numel()))
b0 = S.reflected(x, a_inc)
prop = ((Kx ** 2 + Ky ** 2) < 1)
out['n_prop'] = int(prop.sum())
out['maxrss_GB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(json.dumps(out), flush=True)
# warm start: move right edge of the first opening by d nm
warm = []
for dmv in moves:
    r2 = list(rects); x0_, x1_, y0_, y1_ = r2[0]; r2[0] = (x0_, x1_ + dmv, y0_, y1_)
    c2 = rect_coefs(P, M, r2, n_abs ** 2)
    cc = c2.clone(); cc[0, 0] -= 1.0
    S.dEhat = torch.fft.fft2(cc).to(S.dev, S.dt)     # same solver, new mask (precond reused)
    xc, itc, tc, _ = solve(S, Mi)
    xw, itw, tw, _ = solve(S, Mi, x0=x)
    b1 = S.reflected(xc, a_inc); b1w = S.reflected(xw, a_inc)
    dR = (b1 - b0)[..., prop].abs().max().item()
    diffcw = (b1 - b1w)[..., prop].abs().max().item()
    w = dict(move_nm=dmv, its_cold=itc, its_warm=itw, t_cold=tc, t_warm=tw, max_change_prop_orders=dR, cold_vs_warm=diffcw)
    print(json.dumps(w), flush=True); warm.append(w)
    S.dEhat = torch.fft.fft2((lambda c: (c.__setitem__((0, 0), c[0, 0] - 1.0), c)[1])(rect_coefs(P, M, rects, n_abs ** 2))).to(S.dev, S.dt)
out['warm'] = warm
json.dump(out, open(f'res_scale_{int(P)}_{pix}_{prec_kind}.json', 'w'), indent=1)
