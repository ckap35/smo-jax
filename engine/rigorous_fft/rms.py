"""Matrix-free Fourier-modal Lippmann-Schwinger solver for a thick patterned layer
(EUV absorber) over a uniform multilayer.  PyTorch, runs on CPU or GPU unchanged.

Unknowns: transverse fields f=(Ex,Ey,Hx,Hy) and aux u = [[eps]]^-1 (Kx Hy - Ky Hx)
on z-panels x Gauss-Legendre nodes, for every Fourier harmonic.  Lengths scaled by k0.
Operator = vacuum layered propagator (exact exponential product integration in z,
multilayer via its per-harmonic 2x2 reflection matrix) applied to Delta M f, where
Delta M uses only FFT convolutions with Delta eps.  Same Fourier factorisation as
FMMAX Formulation.FFT (Laurent eps transverse, inverse-of-Laurent for Ez).
"""
import math, numpy as np, torch

def gl(q):
    x, w = np.polynomial.legendre.leggauss(q)
    return (x + 1) / 2, w / 2

def lagrange_eval(nodes, x):
    # L[k, j] = l_j(x_k)
    q = len(nodes); L = np.ones((len(x), q))
    for j in range(q):
        for m in range(q):
            if m != j:
                L[:, j] *= (x - nodes[m]) / (nodes[j] - nodes[m])
    return L

def panel_weights(kz, h, q, thr=30.0):
    """kz: complex [N] (Im>=0), h: panel width (scaled).  Returns
    G [N,q,q]: int_0^{x_i} e^{i kz (x_i-t)} l_j(t) dt,  F [N,q]: same with x_i=h."""
    tau, _ = gl(q)
    targets = np.concatenate([tau, [1.0]])           # q nodes + panel end
    vg, wg = gl(64)
    kz_np = kz.cpu().numpy().astype(np.complex128)
    N = kz_np.size
    out = np.zeros((N, q + 1, q), np.complex128)
    for i, ti in enumerate(targets):
        T = ti * h
        gam = 1j * kz_np * T                          # [N]
        # p_j(v) = l_j(T(1-v)/h) = l_j(ti(1-v))
        Pv = lagrange_eval(tau, ti * (1 - vg))        # [64, q]
        small = np.abs(gam) <= thr
        if small.any():
            e = np.exp(np.outer(gam[small], vg)) * wg  # [Ns,64]
            out[small, i, :] = T * (e @ Pv)
        big = ~small
        if big.any():
            # monomial coefficients of p_j(v) on [0,1]
            vc = gl(q)[0]
            V = np.vander(vc, q, increasing=True)
            C = np.linalg.solve(V, lagrange_eval(tau, ti * (1 - vc)))   # [q(m), q(j)]
            g = gam[big]; eg = np.exp(g)
            nu = np.zeros((g.size, q), np.complex128)
            nu[:, 0] = (eg - 1) / g
            for m in range(1, q):
                nu[:, m] = (eg - m * nu[:, m - 1]) / g
            out[big, i, :] = T * (nu @ C)
    return torch.from_numpy(out[:, :q, :]), torch.from_numpy(out[:, q, :])

def panels_graded(D, w_min, n_mid=2, growth=3.0):
    """symmetric breakpoints on [0,D]: panels grow geometrically (w_min, w_min*growth, ...)
    from each face until they reach the middle, middle split into n_mid equal panels"""
    left = [0.0]; w = w_min
    while left[-1] + w < 0.5 * D / (1 + 0.5) :
        left.append(left[-1] + w); w *= growth
    Dg = left[-1]
    mid = list(np.linspace(Dg, D - Dg, n_mid + 1)[1:-1])
    right = [D - x for x in left[::-1]]
    return np.array(left + mid + right)

class Solver:
    def __init__(self, Kx, Ky, idx, L, eps_coef, D, R_ml, q=8, breaks=None,
                 dtype=torch.complex128, device='cpu'):
        """Kx,Ky [N] scaled transverse wavevectors; idx [N,2] integer harmonic indices;
        L conv grid size; eps_coef [L,L] Fourier coefs of eps laid out wrapped (c[d mod L]);
        D thickness scaled; R_ml [N,2,2] reflection of multilayer at z=D (vacuum basis)."""
        self.dev, self.dt = device, dtype
        rdt = torch.float64 if dtype == torch.complex128 else torch.float32
        self.N = N = Kx.numel()
        self.Kx = Kx.to(device, dtype); self.Ky = Ky.to(device, dtype)
        kz = torch.sqrt((1 - Kx**2 - Ky**2).to(torch.complex128))
        kz = torch.where(kz.imag < 0, -kz, kz)
        self.kz128 = kz
        self.kz = kz.to(device, dtype)
        self.ix = torch.as_tensor(idx[:, 0] % L, device=device)
        self.iy = torch.as_tensor(idx[:, 1] % L, device=device)
        self.L = L
        c = eps_coef.clone().to(torch.complex128); c[0, 0] -= 1.0
        self.dEhat = torch.fft.fft2(c).to(device, dtype)       # Delta eps transfer function
        self.D = D; self.q = q
        self.breaks = np.asarray(breaks if breaks is not None else panels_graded(D, 0.05*D))
        tau, _ = gl(q)
        self.P = len(self.breaks) - 1
        G, F, zn = [], [], []
        for p in range(self.P):
            h = self.breaks[p + 1] - self.breaks[p]
            g, f = panel_weights(kz, h, q)
            G.append(g); F.append(f)
            zn.append(self.breaks[p] + h * tau)
        self.G = torch.stack(G).to(device, dtype)        # [P,N,q,q]
        self.F = torch.stack(F).to(device, dtype)        # [P,N,q]
        self.zn = np.stack(zn)                           # [P,q]
        h = torch.as_tensor(np.diff(self.breaks))
        self.Ep = torch.exp(1j * kz[None, :] * h[:, None]).to(device, dtype)        # [P,N]
        xl = torch.as_tensor(self.zn - self.breaks[:-1, None])                      # local pos [P,q]
        self.ex_dn = torch.exp(1j * kz[None, None, :] * xl[:, :, None]).to(device, dtype)   # e^{ikz x_i}
        self.ex_up = torch.exp(1j * kz[None, None, :] * (h[:, None, None] - xl[:, :, None])).to(device, dtype)
        self.R = R_ml.to(device, dtype)
        Kx_, Ky_ = self.Kx, self.Ky
        one = torch.ones_like(Kx_)
        self.Q0 = torch.stack([torch.stack([-Kx_ * Ky_, Kx_**2 - one], -1),
                               torch.stack([one - Ky_**2, Kx_ * Ky_], -1)], -2)   # [N,2,2]
        self.eDn = torch.exp(1j * kz * D).to(device, dtype)

    # ---- helpers
    def conv(self, v):          # v [...,N] -> Delta eps * v (Laurent, exact truncated Toeplitz)
        sh = v.shape[:-1]
        V = torch.zeros(sh + (self.L, self.L), dtype=self.dt, device=self.dev)
        V[..., self.ix, self.iy] = v
        out = torch.fft.ifft2(torch.fft.fft2(V) * self.dEhat)
        return out[..., self.ix, self.iy]

    def mat2(self, M, v):       # M [N,2,2], v [...,2,N]
        return torch.einsum('nij,...jn->...in', M, v)

    def W(self, a, b):          # a,b [...,2,N] -> f [...,4,N]
        E = a + b
        H = self.mat2(self.Q0, a - b) / self.kz
        return torch.cat([E, H], -2)

    def Winv(self, f):
        E, H = f[..., :2, :], f[..., 2:, :]
        t = self.mat2(self.Q0, H) / self.kz
        return (E - t) / 2, (E + t) / 2

    def propagate(self, sa, sb, a_inc=None):
        """sa,sb [B,P,q,2,N] sources (already W^-1 i dM f).  a_inc [B,2,N] or None.
        returns f [B,P,q,4,N], b0 [B,2,N]"""
        B = sa.shape[0]
        A = torch.zeros(B, 2, self.N, dtype=self.dt, device=self.dev)
        a_nodes = []
        for p in range(self.P):
            an = self.ex_dn[p][None, :, None, :] * A[:, None] + torch.einsum('nij,bjcn->bicn', self.G[p], sa[:, p])
            a_nodes.append(an)
            A = self.Ep[p] * A + torch.einsum('nj,bjcn->bcn', self.F[p], sa[:, p])
        aD = A
        a = torch.stack(a_nodes, 1)
        if a_inc is not None:
            zt = torch.as_tensor(self.zn, device=self.dev)
            ph = torch.exp(1j * self.kz128.to(self.dev)[None, None, :] * zt[:, :, None]).to(self.dt)
            a = a + ph[None, :, :, None, :] * a_inc[:, None, None]
            aD = aD + self.eDn * a_inc
        Bv = self.mat2(self.R, aD)
        b_nodes = [None] * self.P
        if not hasattr(self, 'Gu'):
            self.Gu = self.G.flip(2, 3).contiguous(); self.Fu = self.F.flip(2).contiguous()
        for p in reversed(range(self.P)):
            Gu = self.Gu[p]; Fu = self.Fu[p]
            sbp = sb[:, p]
            b_nodes[p] = self.ex_up[p][None, :, None, :] * Bv[:, None] - torch.einsum('nij,bjcn->bicn', Gu, sbp)
            Bv = self.Ep[p] * Bv - torch.einsum('nj,bjcn->bcn', Fu, sbp)
        b = torch.stack(b_nodes, 1)
        return self.W(a, b), Bv

    def dM(self, f, w):
        """w = u - g = ([[eps]]^-1 - I) g, g = Kx Hy - Ky Hx.  Its equation: w + dE(w + g) = 0"""
        Ex, Ey, Hx, Hy = f[..., 0, :], f[..., 1, :], f[..., 2, :], f[..., 3, :]
        g = self.Kx * Hy - self.Ky * Hx
        cv = self.conv(torch.stack([Ex, Ey, w + g], -2))
        dEx, dEy, dwg = cv[..., 0, :], cv[..., 1, :], cv[..., 2, :]
        dM = torch.stack([-self.Kx * w, -self.Ky * w, -dEy, dEx], -2)
        return dM, w + dwg

    def apply(self, x):
        """x = (f [B,P,q,4,N], u [B,P,q,N]) -> A x"""
        f, u = x
        dMf, ures = self.dM(f, u)
        sa, sb = self.Winv(1j * dMf)
        Tf, _ = self.propagate(sa, sb)
        return (f - Tf, ures)

    def rhs(self, a_inc):
        B = a_inc.shape[0]
        z = torch.zeros(B, self.P, self.q, 2, self.N, dtype=self.dt, device=self.dev)
        f0, _ = self.propagate(z, z, a_inc)
        return (f0, torch.zeros(B, self.P, self.q, self.N, dtype=self.dt, device=self.dev))

    def reflected(self, x, a_inc):
        f, u = x
        dMf, _ = self.dM(f, u)
        sa, sb = self.Winv(1j * dMf)
        _, b0 = self.propagate(sa, sb, a_inc)
        return b0

# ---------- flat-vector helpers and GMRES (batched over RHS) ----------
def pack(x):
    f, u = x
    B = f.shape[0]
    return torch.cat([f.reshape(B, -1), u.reshape(B, -1)], 1)

def unpack(v, like):
    f, u = like
    B = v.shape[0]; nf = f[0].numel()
    return (v[:, :nf].reshape(f.shape), v[:, nf:].reshape(u.shape))

def gmres(Aop, b, x0=None, tol=1e-10, restart=60, maxit=500, log=None, bnorm=None):
    """batched (independent per row) restarted GMRES. b [B,n]."""
    B, n = b.shape
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    bn = torch.linalg.vector_norm(b, dim=1).real if bnorm is None else bnorm
    its = 0
    hist = []
    while its < maxit:
        r = b - Aop(x)
        beta = torch.linalg.vector_norm(r, dim=1)
        rel = (beta / bn).max().item(); hist.append(rel)
        if rel < tol:
            break
        m = restart
        V = torch.zeros(B, m + 1, n, dtype=b.dtype, device=b.device)
        H = torch.zeros(B, m + 1, m, dtype=b.dtype, device=b.device)
        V[:, 0] = r / beta[:, None]
        g = torch.zeros(B, m + 1, dtype=b.dtype, device=b.device); g[:, 0] = beta
        k_done = 0
        for k in range(m):
            w = Aop(V[:, k])
            for j in range(k + 1):     # MGS
                hj = (V[:, j].conj() * w).sum(1)
                H[:, j, k] = hj
                w = w - hj[:, None] * V[:, j]
            hn = torch.linalg.vector_norm(w, dim=1)
            H[:, k + 1, k] = hn
            V[:, k + 1] = w / hn[:, None].clamp_min(1e-300)
            its += 1; k_done = k + 1
            # residual estimate via small least squares
            y = torch.linalg.lstsq(H[:, :k + 2, :k + 1], g[:, :k + 2, None]).solution
            res = torch.linalg.vector_norm(g[:, :k + 2, None] - H[:, :k + 2, :k + 1] @ y, dim=(1, 2))
            rel = (res / bn).max().item(); hist.append(rel)
            if log: log(its, rel)
            if rel < tol or its >= maxit:
                break
        x = x + torch.einsum('bk,bkn->bn', y[:, :, 0], V[:, :k_done])
        if rel < tol:
            r = b - Aop(x)
            rel = (torch.linalg.vector_norm(r, dim=1) / bn).max().item()
            hist.append(rel)
            if rel < tol * 10:
                break
    return x, its, hist

class SolverE(Solver):
    """Volume-integral form: unknown E=(Ex,Ey,Ez) at nodes.  J=-i dEps*E (Laurent),
    f' = i M0 f + [Kx Jz, Ky Jz, Jy, -Jx],  Ez = -(Kx Hy - Ky Hx) - i Jz.
    Identical discrete equations to FMMAX Formulation.FFT."""
    def src(self, E3):
        J = -1j * self.conv(E3)
        Jx, Jy, Jz = J[..., 0, :], J[..., 1, :], J[..., 2, :]
        sf = torch.stack([self.Kx * Jz, self.Ky * Jz, Jy, -Jx], -2)
        sa, sb = self.Winv(sf)
        return sa, sb, Jz
    def E3of(self, f, Jz=None):
        g = self.Kx * f[..., 3, :] - self.Ky * f[..., 2, :]
        Ez = -g if Jz is None else -g - 1j * Jz
        return torch.stack([f[..., 0, :], f[..., 1, :], Ez], -2)
    def apply(self, x):
        sa, sb, Jz = self.src(x)
        f, _ = self.propagate(sa, sb)
        return x - self.E3of(f, Jz)
    def rhs(self, a_inc):
        B = a_inc.shape[0]
        z = torch.zeros(B, self.P, self.q, 2, self.N, dtype=self.dt, device=self.dev)
        f0, _ = self.propagate(z, z, a_inc)
        return self.E3of(f0)
    def reflected(self, x, a_inc):
        sa, sb, _ = self.src(x)
        _, b0 = self.propagate(sa, sb, a_inc)
        return b0

def pack1(x): return x.reshape(x.shape[0], -1)

def _diag_apply(S, x, c0):
    """operator with Delta eps replaced by its mean c0 (diagonal in harmonics)"""
    J = -1j * c0 * x
    Jx, Jy, Jz = J[..., 0, :], J[..., 1, :], J[..., 2, :]
    sa, sb = S.Winv(torch.stack([S.Kx * Jz, S.Ky * Jz, Jy, -Jx], -2))
    f, _ = S.propagate(sa, sb)
    return x - S.E3of(f, Jz)

def build_block_precond(S, sel, chunk=8):
    """exact per-harmonic inverse of the mean-permittivity operator for harmonics `sel`
    (bool [N]).  Returns callable acting on x [B,P,q,3,N]."""
    c0 = S.dEhat.mean()             # = c[0,0] (mean of Delta eps)
    nb = S.P * S.q * 3
    idx = torch.nonzero(sel).flatten()
    Ns = idx.numel()
    A = torch.zeros(Ns, nb, nb, dtype=S.dt, device=S.dev)
    for k0 in range(0, nb, chunk):
        k1 = min(nb, k0 + chunk)
        X = torch.zeros(k1 - k0, nb, S.N, dtype=S.dt, device=S.dev)
        X[torch.arange(k1 - k0), torch.arange(k0, k1), :] = 1
        Y = _diag_apply(S, X.reshape(k1 - k0, S.P, S.q, 3, S.N), c0).reshape(k1 - k0, nb, S.N)
        A[:, :, k0:k1] = Y[:, :, idx].permute(2, 1, 0)
    LU, piv = torch.linalg.lu_factor(A)
    del A
    def apply(r):
        B = r.shape[0]
        rr = r.reshape(B, nb, S.N)[:, :, idx].permute(2, 1, 0)      # [Ns, nb, B]
        y = torch.linalg.lu_solve(LU, piv, rr)
        out = r.reshape(B, nb, S.N).clone()
        out[:, :, idx] = y.permute(2, 1, 0)
        return out.reshape(r.shape)
    apply.mem = LU.numel() * LU.element_size()
    return apply
