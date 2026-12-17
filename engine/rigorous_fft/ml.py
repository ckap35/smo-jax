import torch, numpy as np
def Qmat(Kx, Ky, eps):
    one = torch.ones_like(Kx)
    return torch.stack([torch.stack([-Kx*Ky, Kx**2 - eps*one], -1),
                        torch.stack([eps*one - Ky**2, Kx*Ky], -1)], -2)
def kzof(Kx, Ky, eps):
    kz = torch.sqrt(eps - Kx**2 - Ky**2 + 0j)
    return torch.where(kz.imag < 0, -kz, kz)
def Wmat(Kx, Ky, eps):
    Q = Qmat(Kx, Ky, eps); kz = kzof(Kx, Ky, eps)[:, None, None]
    I = torch.eye(2, dtype=Q.dtype).expand_as(Q)
    return torch.cat([torch.cat([I, I], -1), torch.cat([Q/kz, -Q/kz], -1)], -2)
def reflection(Kx, Ky, layers, eps_sub):
    """layers: list of (eps, thickness_scaled) top->bottom, below a vacuum gap.
    Returns R [N,2,2] at top (vacuum basis) mapping down E_t amplitude -> up E_t amplitude."""
    Kx = Kx.to(torch.complex128); Ky = Ky.to(torch.complex128)
    N = Kx.numel()
    R = torch.zeros(N, 2, 2, dtype=torch.complex128)
    Wb = Wmat(Kx, Ky, eps_sub)
    I = torch.eye(2, dtype=torch.complex128).expand(N, 2, 2)
    for eps, t in list(reversed(layers)) + [(1.0, 0.0)]:
        Wl = Wmat(Kx, Ky, eps)
        Mb = Wb @ torch.cat([I, R], -2)                  # [N,4,2]
        A = torch.cat([Wl[:, :, 2:], -Mb], -1)           # [N,4,4]
        X = torch.linalg.solve(A, -Wl[:, :, :2])         # [N,4,2]
        R = X[:, :2]
        ph = torch.exp(1j * kzof(Kx, Ky, eps) * t)[:, None, None]
        R = ph * R * ph
        Wb = Wl
    return R
