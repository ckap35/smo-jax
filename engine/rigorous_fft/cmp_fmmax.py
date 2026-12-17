import sys, time, numpy as np, torch, math
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from fmmax import basis, fmm, scattering, fields
import fft_helpers
from setup_euv import *
from rms import build_block_precond, Solver, SolverE, pack, unpack, gmres, panels_graded
from ml import reflection

def run(P, M, nx, mask, cache=None, form='E', q=8, wmin_frac=0.02, n_mid=2, growth=3.0, tol=1e-12, dtype=torch.complex128, fmmax_ref=True, restart=80, maxit=400, prec=None, kz_thr=None):
    k0 = 2*math.pi/lam
    lv = basis.LatticeVectors(u=basis.X*P, v=basis.Y*P)
    exp = basis.generate_expansion(lv, approximate_num_terms=(2*M+1)**2, truncation=basis.Truncation.PARALLELOGRAMIC)
    idx = np.asarray(exp.basis_coefficients); N = len(idx)
    Mx = np.abs(idx).max()
    kin = jnp.asarray([k0*math.sin(theta), 0.0])
    tw = np.asarray(basis.transverse_wavevectors(kin, lv, exp)) / k0
    Kx = torch.tensor(tw[:, 0]); Ky = torch.tensor(tw[:, 1])
    eps = np.where(mask, n_abs**2, 1.0+0j)
    # Laurent coefficients exactly as FMMAX (centered pixel coords)
    L = 4*Mx + 1
    xf = np.asarray(fft_helpers.fft2c(eps)) / eps.size
    d = np.arange(-2*Mx, 2*Mx+1)
    def wrap(v, n): return np.where(v >= 0, np.minimum(v, n-1), n+v)
    cgrid = np.zeros((L, L), complex)
    DX, DY = np.meshgrid(d, d, indexing='ij')
    cgrid[DX % L, DY % L] = xf[wrap(DX, nx), wrap(DY, nx)]
    D = t_abs*k0
    R = reflection(Kx, Ky, [(e, t*k0) for e, t in ml_layers()], n_sub**2)
    br = panels_graded(D, wmin_frac*D, n_mid, growth)
    t0 = time.time()
    S = (SolverE if form=='E' else Solver)(Kx, Ky, idx, L, torch.tensor(cgrid), D, R, q=q, breaks=br, dtype=dtype)
    tsetup = time.time()-t0
    # incident: two polarisations from FMMAX ambient basis -> E_t at harmonic 0
    res = {}
    import os, pickle
    if fmmax_ref and cache and os.path.exists(cache):
        Einc, Eref, res['t_fmmax'], res['t_fmmax_abs'] = pickle.load(open(cache,'rb'))
    elif fmmax_ref:
        t0 = time.time()
        amb = fmm.eigensolve_isotropic_media(wavelength=jnp.asarray(lam), in_plane_wavevector=kin, primitive_lattice_vectors=lv,
              permittivity=jnp.ones((1,1),complex), expansion=exp, formulation=fmm.Formulation.FFT)
        absl = fmm.eigensolve_isotropic_media(wavelength=jnp.asarray(lam), in_plane_wavevector=kin, primitive_lattice_vectors=lv,
              permittivity=jnp.asarray(eps), expansion=exp, formulation=fmm.Formulation.FFT)
        jax.block_until_ready(absl.eigenvectors); res['t_fmmax_abs'] = time.time()-t0
        from fmmax._scattering import append_layer
        def es(e):
            return fmm.eigensolve_isotropic_media(wavelength=jnp.asarray(lam), in_plane_wavevector=kin, primitive_lattice_vectors=lv,
                  permittivity=jnp.full((1,1), e), expansion=exp, formulation=fmm.Formulation.FFT)
        sm = scattering.stack_s_matrix([amb, absl], [jnp.asarray(0.0), jnp.asarray(t_abs)])
        for e, t in ml_layers():
            sm = append_layer(sm, es(e), jnp.asarray(t))
        sm = append_layer(sm, es(n_sub**2), jnp.asarray(0.0))
        a0 = np.zeros((2*N, 2), complex); a0[0, 0] = 1; a0[N, 1] = 1
        a0 = jnp.asarray(a0)
        (ex, ey, _), _ = fields.fields_from_wave_amplitudes(a0, jnp.zeros_like(a0), amb)
        b0 = sm.s21 @ a0
        (rx, ry, _), _ = fields.fields_from_wave_amplitudes(jnp.zeros_like(a0), b0, amb)
        rx = np.asarray(rx); ry = np.asarray(ry); ex = np.asarray(ex); ey = np.asarray(ey)
        jax.block_until_ready(b0)
        res['t_fmmax'] = time.time()-t0
        Einc = np.stack([ex[0], ey[0]], 0)   # [2(comp), 2(pol)]
        Eref = np.stack([rx, ry], 1)         # [N,2(comp),2(pol)]
        if cache: pickle.dump((Einc, Eref, res['t_fmmax'], res['t_fmmax_abs']), open(cache,'wb'))
    else:
        Einc = np.array([[0, 1], [1, 0]], complex)
    a_inc = torch.zeros(2, 2, N, dtype=dtype)
    a_inc[:, :, 0] = torch.tensor(Einc.T)
    t0 = time.time()
    rhs = S.rhs(a_inc)
    if form == 'E':
        shp = rhs.shape
        Mi = lambda v: v
        if prec == 'block':
            t1 = time.time()
            sel = torch.ones(N, dtype=torch.bool) if kz_thr is None else (S.kz128.abs() < kz_thr)
            Mi = build_block_precond(S, sel)
            res['t_prec'] = time.time() - t1; res['n_prec'] = int(sel.sum()); res['mem_prec'] = Mi.mem
        Aop = lambda v: S.apply(Mi(v.reshape(shp))).reshape(shp[0], -1)
        y, its, hist = gmres(Aop, rhs.reshape(shp[0], -1), tol=tol, restart=restart, maxit=maxit)
        x = Mi(y.reshape(shp))
        b0m = S.reflected(x, a_inc)
    else:
        like = rhs
        Aop = lambda v: pack(S.apply(unpack(v, like)))
        x, its, hist = gmres(Aop, pack(rhs), tol=tol, restart=restart, maxit=maxit)
        x = unpack(x, like)
        b0m = S.reflected(x, a_inc)    # [2pol,2comp,N]
    res['t_solve'] = time.time()-t0; res['t_setup'] = tsetup; res['its'] = its; res['N'] = N
    mine = b0m.permute(2, 1, 0).cpu().numpy()   # [N,comp,pol]
    res['mine'] = mine; res['hist'] = hist; res['S'] = S; res['x'] = x; res['a_inc']=a_inc
    prop = (Kx**2 + Ky**2 < 1).numpy()
    res['prop'] = prop
    if fmmax_ref:
        res['ref'] = Eref
        nrm = np.abs(Einc).max()
        res['err_all'] = np.abs(mine - Eref).max()/nrm
        res['err_prop'] = np.abs(mine[prop] - Eref[prop]).max()/nrm
        res['R0'] = np.abs(Eref[0]).max()
    return res

if __name__ == '__main__':
    P, M = float(sys.argv[1]), int(sys.argv[2])
    nx = 4*M+1 if len(sys.argv) < 4 else int(sys.argv[3])
    kind = sys.argv[4] if len(sys.argv) > 4 else 'contact'
    if kind == 'flat':
        mask = np.zeros((nx, nx), bool)
    elif kind == 'full':
        mask = np.ones((nx, nx), bool)
    else:
        mask = ~pattern(P, nx, [(0.3*P, 0.7*P, 0.25*P, 0.65*P)])     # absorber with a hole
    r = run(P, M, nx, mask)
    print(f"N={r['N']} its={r['its']} setup={r['t_setup']:.2f}s solve={r['t_solve']:.2f}s fmmax={r['t_fmmax']:.2f}s  err_all={r['err_all']:.2e} err_prop={r['err_prop']:.2e}  |r0|={r['R0']:.4f}")
