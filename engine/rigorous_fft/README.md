# Matrix-free FFT rigorous mask solver (prototype)

Fourier-modal volume-integral solver for a thick patterned EUV absorber on a Mo/Si
multilayer, in PyTorch (CPU now, GPU by changing `device`). Same discrete equations as
FMMAX `Formulation.FFT`, solved iteratively without forming any matrix.

- `rms.py` - solver (`SolverE`: unknown E at z-panel Gauss nodes; exact exponential
  product integration in z; FFT convolution with the permittivity contrast), batched GMRES,
  per-order mean-permittivity block preconditioner.
- `ml.py` - exact 2x2 multilayer reflection per order (transfer-matrix recursion).
- `setup_euv.py`, `layout.py` - representative EUV stack and random contact/slot clips.
- `cmp_fmmax.py`, `mkref.py`, `t_prec.py`, `t_acc.py` - comparison with FMMAX.
- `scale.py P_nm pixel_nm c128|c64 moves thr` - runtime/memory/iterations and warm start.

Measured (4-core CPU, 2026-12-17): 1.9e-10 vs FMMAX at 961 orders (q=12); 36/38/40
iterations for 200/400/800 nm clips; warm start after a 1 nm edge move 17 -> 7 iterations
at 1e-4. Full write-up: OPC foundations guide, FFT rigorous solver Part.
Needs: torch, numpy; fmmax + jax only for the comparison scripts.
