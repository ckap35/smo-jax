# SMO-JAX

A JAX prototype for simultaneous source-mask optimization (SMO). The default
uses scalar thin-mask imaging; an optional high-NA vector model is available
for comparison. The project includes synthetic targets, printed-pattern
evaluation, and plots.

The model is intended for experiments. It is not a calibrated lithography
simulator.

The longer-term direction for M3D vector imaging is in
[ROADMAP.md](ROADMAP.md).

## Installation

```bash
cd ~/projects/smo-jax
.venv/bin/python -m pip install -r requirements.txt
```

The verified local environment is Python 3.14.4 and JAX 0.12.1. On an NVIDIA
Linux machine, install the CUDA 12 JAX extra to use the GPU:

```bash
.venv/bin/python -m pip install -r requirements-gpu.txt
```

This project configuration was verified on an RTX 5070 Laptop GPU with
driver 572.90 using JAX's pip-provided CUDA 12 libraries. No separately
installed CUDA toolkit is required for this wheel-based option. The CPU
requirements remain available for other platforms.

## Tests

```bash
.venv/bin/python -m pytest -q
```

## CPU and GPU benchmark

Run the same fixed-step joint-SMO workload on CPU and GPU in separate
processes:

```bash
.venv/bin/python benchmark.py --sizes 32 64 128 --steps 50 --repeats 3
```

The script writes timings and device details to `benchmark-results.json`.
Compilation and first-run warm-up are reported separately from the median
steady-state time. Timed runs wait for JAX results before stopping the clock.
Each grid uses the same line-space pattern, optics, and bin-aligned unit-disk
source support; larger grids therefore have more source samples.

The benchmark uses a compiled `lax.scan` kernel with the same imaging model,
printed-pattern objective, and simultaneous Adam updates as the optimizer.
It measures the optimization kernel, not CLI startup, plotting, or file I/O.
Small grids may run faster on CPU because of GPU launch overhead.
Normal CLI runs also record the selected JAX backend and device in
`metrics.json`.

One run on an Intel Core Ultra 9 285H and an RTX 5070 Laptop GPU, using
Python 3.14.4 and JAX 0.12.1, gave these medians:

| Grid | Source points | CPU compile (s) | GPU compile (s) | CPU run (s) | GPU run (s) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| 32x32 | 21 | 0.212 | 0.512 | 0.0118 | 0.00637 | 1.85x |
| 64x64 | 69 | 0.250 | 0.396 | 0.118 | 0.0114 | 10.40x |
| 128x128 | 249 | 0.240 | 0.375 | 2.027 | 0.164 | 12.35x |

These are warmed-up kernel times for 50 updates, with three timed repetitions.
The GPU took longer to compile at 32x32, so its steady-state advantage does
not mean every one-off run will be faster. Full timings, warm-up times, and
device details are in [`benchmark-results.json`](benchmark-results.json).

## Run built-in patterns

```bash
.venv/bin/python cli.py --pattern line-space --mode all --output-dir outputs
.venv/bin/python cli.py --pattern isolated-line --mode joint --objective printed-pattern --config example_config.json --output-dir outputs
.venv/bin/python cli.py --pattern contacts --mode all --output-dir outputs
.venv/bin/python cli.py --pattern corner --mode all --output-dir outputs
```

Add `--imaging-model vector` to use the vector thin-mask model. For example,
these commands run the same line-space joint optimization through each
imaging model:

```bash
.venv/bin/python cli.py --pattern line-space --mode joint --imaging-model scalar --output-dir outputs/scalar
.venv/bin/python cli.py --pattern line-space --mode joint --imaging-model vector --output-dir outputs/vector
```

The vector model uses an aplanatic high-NA pupil, an image-space refractive
index of 1.44, and an equal incoherent mixture of x and y polarization. The
index is configurable; the polarization mixture is fixed for this comparison.

The default objective is the printed-pattern surrogate. Use
`--objective aerial` for direct aerial-image regression/debugging; that mode
does not optimize the hard printed threshold result.

Built-in names are `line-space`, `isolated-line`, `contacts`, and `corner`.
The pattern may be oriented with `"orientation": "x"` or `"orientation": "y"`
in JSON. `feature`, `period`, and `grid` control feature dimensions.

## Run a user target

Supported targets are binary or numeric 2D `.npy` files and grayscale PNG,
BMP, TIFF, or TIF files.

```bash
.venv/bin/python cli.py --target-file my-pattern.npy --config example_config.json --mode joint --output-dir outputs
```

For `.npy`, one value represents background and one represents a desired
feature; values are thresholded at 0.5 after normalized loading. For
grayscale images, 1/L/I/F channel content is used and RGB/alpha images are
rejected as ambiguous. Dimensions are preserved. Targets are not resized or
polarity-flipped automatically. The target must match the configured grid.

## Configuration

See [`example_config.json`](example_config.json). Configuration controls grid
size, physical pixel pitch, wavelength, NA, sigma-space source support and
weights, pattern geometry, objective parameters, optimizer settings, dtype,
seed, imaging model, refractive index, and binarization threshold.
The initial mask is the target pattern.

Supported modes are `baseline`, `mask-only`, `source-only`, `joint`, and
`all`. Supported objectives are `aerial` and `printed-pattern`.

## Fourier-optics conventions

For each array shape `(Ny, Nx)` and pixel pitches `(dy, dx)` in nm, the 2D
model uses:

```text
sigma = f_source * wavelength / NA
E_sigma(y,x) = IFFT2{P(f) FFT2{m(y,x) exp(+i 2 pi (NA/lambda) *
                  (sigma_y * y * dy + sigma_x * x * dx))}}
I(r) = sum_s w_s |E_s(r)|^2
sum(w) = 1
0 <= w_s
```

The pupil is one for radial spatial frequency `sqrt(fy^2 + fx^2) <= NA/lambda`
and zero outside. The 1D compatibility API still takes source positions in
FFT bins; the 2D API and CLI use dimensionless sigma coordinates. Physical
distances and wavelength use nm, and frequencies use cycles/nm.

For vector thin-mask imaging, the scalar transmission `m` multiplies both
transverse polarization components. Each source produces a three-component
image field:

```text
H_sigma = IFFT2{P_vector(f) FFT2{m I2 exp(i 2 pi f_source . r)}}
I = sum_s w_s trace(H_sigma C_s H_sigma^H)
```

`P_vector` maps two mask-plane field components to three image-plane
components. The current CLI uses `C_s = I/2` (equal, incoherent x/y
polarization). Its aplanatic pupil uses `sin(theta) = wavelength * |f| / n`
and the `sqrt(cos(theta))` apodization. This is vector imaging with a thin
mask; it does not model mask topography.

Arrays use `(Ny, Nx)` ordering and native FFT ordering. `circular_pupil_from_na`
constructs the pupil from physical frequencies. JAX FFT normalization is
forward-unscaled and inverse-scaled by the array size.

The default example uses 193 nm wavelength, NA 1.35, and 10 nm pixel
sampling. The built-in 8-pixel line-space period therefore represents an
80 nm wafer-equivalent pitch; projection magnification is not modeled.
Sigma source points are placed on a discrete grid whose
steps correspond exactly to integer FFT bins:
`delta_sigma_y = lambda/(Ny*dy*NA)` and
`delta_sigma_x = lambda/(Nx*dx*NA)`. This avoids nonperiodic phase-ramp
spectral leakage. The CLI checks pupil and shifted-source support against
Nyquist limits to avoid frequency wraparound.

The model is periodic over the full supercell. Periodic boundaries, rather
than absorptive boundaries, apply. All comparisons use the full configured
array as the evaluation region. Padding is not silently inferred. Isolated
patterns should therefore be centered in a sufficiently padded supercell.

The source coordinates are normalized to the pupil cutoff (`sigma`); source
support defaults to a discretized unit disk, the conventional illumination
support. Since only bin-aligned sigma coordinates are accepted by the CLI,
source offsets are quantized at the grid's corresponding sigma step. The
default 64x64 grid gives 69 source samples in the unit disk; a 32x32 grid
gives 21. The plot shows the actual source weights without interpolating
additional source points.

## Objectives and constraints

The aerial objective is mean squared image error:

```text
mean((I - target_intensity)^2)
```

The printed-pattern surrogate is:

```text
R = sigmoid(beta * (dose * I - threshold))
loss = mean((R - target_pattern)^2)
```

The defaults are `dose=1`, `threshold=0.2`, and `beta=12`. The sigmoid is
an uncalibrated threshold surrogate, not physical resist chemistry.

Final printing is evaluated by `dose * I >= threshold`. The reported metrics
are pixel mismatch fraction and intersection-over-union. For empty target
and empty predicted sets, IoU is defined as 1.0; otherwise it is
intersection divided by union.

Mask amplitudes are real values and are projected onto `[0, 1]` after each
Adam update. The initial mask is the target pattern itself (target features
are amplitude 1, background is amplitude 0); this avoids the sigmoid
saturation that would occur when mapping an exact binary mask into logits.
Source weights use softmax logits over fixed support, enforcing nonnegative
unit-sum weights. By default, the source support is a discrete circular disk
in sigma space with uniform weights, a conventional illumination
initialization. All comparison modes start from the same target mask and
source distribution.

## Optimization and binarization

The implementation uses JAX autodiff and full-batch Adam updates with
independent mask and source learning rates.
Baseline is no update. Mask-only and source-only hold the other side fixed.
Joint optimization applies simultaneous mask and source updates. Equal
starting values are used for every mode.

Each result retains the last iterate and the best valid finite iterate.
Nonfinite losses or gradients stop the run; the best valid iterate remains
available for output and metrics.

The saved continuous mask is an amplitude relaxation. The binarized mask
uses `mask >= 0.5` by default. The binarized and continuous masks are
reimaged using the same pupil, source weights, dose, and threshold.
Binarization is not evidence of a manufacturable binary mask.

## Outputs

Runs create a timestamped directory below `--output-dir`, for example:

```text
demo-results/run-20261206-171835-line-space/
  summary.png
  arrays.npz
  metrics.json
  config.resolved.json
```

`arrays.npz` includes the target, initial and best masks/images, source
weights and coordinates, binarized mask, and best and last-iterate arrays.
`metrics.json` includes software versions, seed, resolved configuration,
histories, and continuous/binarized metrics. `summary.png` includes target,
mask, aerial and printed patterns, source distribution, loss histories, and
mode comparisons. Vector runs also save the vector pupil and source
coherency matrices and identify the imaging model in `metrics.json`.

Demonstrations should be considered independent per-pattern runs. Each
pattern owns its optimized mask and source; the project does not claim a
shared illumination solution across patterns.

## Reference and scope

Xu Ma and Gonzalo R. Arce, “Pixel-based simultaneous source and mask
optimization for resolution enhancement in optical lithography,”
*Optics Express* 17(7), 5783-5793 (2009), DOI
<https://doi.org/10.1364/OE.17.005783>.

The paper provides context for the partially coherent imaging and joint
mask/source optimization used here. This code does not reproduce its SOCS
formulation, cost sensitivities, resist model, or search algorithms. It uses
JAX autodiff, projected mask amplitudes, softmax source weights, and Adam.
Source locations are fixed to FFT-aligned sigma samples.

## Demonstrated results

These earlier GPU runs used a 32x32 grid, 193 nm wavelength, NA 1.35, 10 nm
sampling (80 nm pattern pitch for the line-space target), target-mask
initialization, conventional discrete circular source, printed-pattern
objective, and 200 Adam iterations per optimization mode. The current default
grid is 64x64.

| Pattern | Baseline hard mismatch | Joint hard mismatch | Binarized joint mismatch | Joint surrogate loss |
|---|---:|---:|---:|---:|
| line-space | 0.2500 | 0.0000 | 0.2500 | 0.04555 |
| isolated line | 0.0000 | 0.0000 | 0.0000 | 0.03174 |
| contacts | 0.2656 | 0.1250 | 0.2500 | 0.09879 |
| corner | 0.0371 | 0.0225 | 0.0205 | 0.03681 |

For dense line-space, the learned source map forms two dominant lobes near
`(sigma_y, sigma_x) = (0, +/-0.894)`, with some spread over neighboring
allowed points. Since the starting mask is already the target, baseline hard
printing is good for some patterns. The line-space binary-mask mismatch
increases after thresholding the optimized continuous mask; this illustrates
the cost of binarization. These small synthetic results are not evidence of
generalization or calibrated physical performance.

## Scalar and vector comparison

These reruns used 64x64 grids and 69 source samples, with the same target,
source support, initial mask, 200 joint Adam updates, dose, and threshold for
each scalar/vector pair. The vector runs used the aplanatic pupil with
`n=1.44` and equal x/y polarization. The entries are hard printed mismatches;
the binarized columns reimage the thresholded optimized masks.

| Pattern | Scalar joint | Vector joint | Scalar binarized | Vector binarized |
|---|---:|---:|---:|---:|
| line-space | 0.0000 | 0.0000 | 0.2500 | 0.0000 |
| isolated line | 0.0000 | 0.0000 | 0.0000 | 0.0313 |
| contacts | 0.1250 | 0.2656 | 0.2500 | 0.2656 |
| corner | 0.0127 | 0.0137 | 0.0190 | 0.0134 |

This is a comparison between two uncalibrated models, not a measure of which
one better predicts a real scanner. Their surrogate losses are not directly
comparable because the vector pupil changes field propagation and intensity.
The [64x64 side-by-side plot](results/scalar-vector-64x64.png) shows target,
aerial image, and printed result for each pattern; row labels give the
binarized hard mismatch as scalar then vector. Full run arrays and individual
plots are written under `demo-results/`, which is ignored by Git. Earlier
32x32 runs remain in the local `demo-results/smo-scalar-vector/` directory.

## Limitations

- No three-dimensional mask topography or FDTD response.
- The vector option uses an ideal aplanatic pupil and fixed unpolarized
  x/y illumination; it is not a calibrated projection model.
- No process-window, focus/exposure, calibration, OPC, or resist chemistry.
- Source locations are fixed, FFT-aligned sigma samples.
- Independent optimization per pattern.
- No manufacturability or minimum-feature rules.
- CPU/GPU timings and floating-point results vary by hardware and software
  version.

## Mask 3D

The vector option models polarization in the projection optics, not mask
topography. `vector_abbe_intensity_2d` can also image precomputed,
angle-dependent Jones matrices with shape `(nsources, ny, nx, 2, 2)`, but
the CLI and optimizer do not use FDTD data or a geometry-response table.
Those are needed before joint vector/M3D optimization makes sense.

The vector Abbe formulation follows the mask and projector separation
described by Guo et al.; their Hopkins/TCC acceleration is not used here:
“Mask3D-compatible full-vectorial Hopkins imaging for lithographic modeling,”
*Optica* 12, 924-934 (2025),
<https://doi.org/10.1364/OPTICA.565511>.

## Documents

- [OPC engine foundations guide](docs/OPC-engine-foundations-guide.pdf)
  (PDF, 219 pages): design notes for an OPC engine built on this work,
  covering the layout database and quadkey spatial index (with the first
  GDS viewer, v0.1), context hashing
  for pattern reuse, parallel solving, mask discretization on meshes,
  model apply from the thin mask to a rigorous thick-mask (BEM) solver
  with a dipole accelerator, measured per-bin runtime, 2D rigorous aerial
  images with the mask cross-section, a 3D solve of the extruded line
  mask, a timed 3D fast multipole BEM test (speed, parallel scaling,
  accuracy against dense BEM), which runs used iterative or direct
  solves, a note that no OPC loop has been run yet, rigorous aerial
  images of all 10 ICCAD 2013 clips with the Abbe source model and Koehler
  illumination, and fast multipole
  BEM for 3D
  electromagnetics, and a first measured physics-aware learned model
  apply (PyTorch unrolled solver on the BEM), also run on the FMM
  operator, and a matrix-free FFT rigorous EUV mask solver checked
  against FMMAX, and a measured test of truncating the BEM matrix.

## OPC engine (work in progress)

`engine/` holds the BBO OPC engine, starting with the quadkey-indexed layout database and its GDS viewer dashboard. See [engine/README.md](engine/README.md); it can run in [GitHub Codespaces](https://github.com/codespaces/new?hide_repo_select=true&ref=ehsan_branch&repo=1486497905&devcontainer_path=.devcontainer%2Fbbo-dashboard%2Fdevcontainer.json).

## License

MIT. See [LICENSE](LICENSE).
