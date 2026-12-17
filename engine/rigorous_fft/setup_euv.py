import numpy as np, torch, math
lam = 13.5
n_abs = 0.9466 + 0.0405j     # Ta-based absorber (representative)
n_Ru, n_Mo, n_Si = 0.8864 + 0.0171j, 0.9238 + 0.00644j, 0.9990 + 0.00183j
n_sub = 0.9784 + 0.0106j
t_abs, t_Ru, t_Si, t_Mo, npair = 60.0, 2.5, 4.17, 2.78, 40
theta = math.radians(6.0)
def ml_layers():
    L = [(n_Ru**2, t_Ru)]
    for _ in range(npair):
        L += [(n_Si**2, t_Si), (n_Mo**2, t_Mo)]
    return L
def pattern(P, nx, rects):
    """eps grid on [0,P)^2, pixel centres; rects list of (x0,x1,y0,y1) absorber-FREE openings? -> absorber rects"""
    x = (np.arange(nx) + 0.5) * P / nx
    X, Y = np.meshgrid(x, x, indexing='ij')
    m = np.zeros((nx, nx), bool)
    for x0, x1, y0, y1 in rects:
        m |= (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
    return m
