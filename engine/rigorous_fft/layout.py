import numpy as np, torch, math
def rect_coefs(P, M, rects, eps_abs, L=None):
    """exact Fourier coefficients of eps = eps_abs everywhere except vacuum openings (rects,
    nm, non-overlapping), laid out wrapped on an L x L grid for d in [-2M,2M]."""
    L = L or 4 * M + 1
    d = np.arange(-2 * M, 2 * M + 1)
    G = 2 * np.pi * d / P
    c = np.zeros((len(d), len(d)), complex)
    for x0, x1, y0, y1 in rects:
        fx = (x1 - x0) / P * np.sinc(G * (x1 - x0) / (2 * np.pi)) * np.exp(-1j * G * (x0 + x1) / 2)
        fy = (y1 - y0) / P * np.sinc(G * (y1 - y0) / (2 * np.pi)) * np.exp(-1j * G * (y0 + y1) / 2)
        c += np.outer(fx, fy)
    c *= (1 - eps_abs)
    c[2 * M, 2 * M] += eps_abs
    out = np.zeros((L, L), complex)
    DX, DY = np.meshgrid(d, d, indexing='ij')
    out[DX % L, DY % L] = c
    return torch.tensor(out)

def random_layout(P, seed=0, cell=200.0):
    """contacts and slots (mask nm) on a jittered 200 nm grid -> list of rects"""
    rng = np.random.default_rng(seed)
    n = int(round(P / cell)); rects = []
    for i in range(n):
        for j in range(n):
            x0, y0 = i * cell, j * cell
            kind = rng.integers(3)
            if kind == 0:     # contact
                w = rng.uniform(60, 100); cx, cy = x0 + rng.uniform(60, 140), y0 + rng.uniform(60, 140)
                rects.append((cx - w/2, cx + w/2, cy - w/2, cy + w/2))
            elif kind == 1:   # horizontal slot
                w = rng.uniform(56, 80); ln = rng.uniform(120, 170); cx, cy = x0 + 100, y0 + rng.uniform(50, 150)
                rects.append((cx - ln/2, cx + ln/2, cy - w/2, cy + w/2))
            else:             # vertical slot
                w = rng.uniform(56, 80); ln = rng.uniform(120, 170); cx, cy = x0 + rng.uniform(50, 150), y0 + 100
                rects.append((cx - w/2, cx + w/2, cy - ln/2, cy + ln/2))
    return rects
