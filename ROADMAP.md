# Imaging roadmap

## Direction

The long-term goal is vector imaging with mask 3D (M3D) effects, with two
separate imaging paths:

- **SMO with Abbe imaging:** propagate each source point directly and optimize
  source weights and mask.
- **Mask optimization with Hopkins imaging:** use a vector TCC formulation
  and its decomposition to accelerate mask optimization for a specified
  illumination.

These are different forward models, not two names for the same calculation.
They should share the physical mask-response data and optics definitions,
while keeping separate Abbe and Hopkins implementations. The Hopkins path
is an option for mask optimization; it does not replace the direct Abbe path
for SMO.

## Current state

The project has scalar thin-mask imaging and a vector thin-mask option. The
vector thin-mask path treats mask transmission as `m I_2`. The Abbe forward
function can also accept precomputed angle-dependent Jones arrays, but the
project does not generate M3D responses from a mask geometry or an
electromagnetic solver. It also has no vector Hopkins/TCC implementation.

The current Jones-array interface is a starting point, not a settled M3D data
format. A physically useful response may need to preserve coupling between
mask geometry, illumination angle, outgoing diffraction orders, and
polarization; a local per-pixel Jones matrix may not capture that behavior.

## Shared foundation

Both imaging paths need a common source of complex, polarization-resolved
mask responses, including phase. The response data will depend on the mask
stack and geometry, wavelength, and incident angle. It should retain enough
information for direct Abbe propagation and for constructing the
angle-dependent vector TCC used by Hopkins.

The mask-response data will need to come from a rigorous electromagnetic
solver or a validated model built from one. RCWA is a likely starting point
for periodic line-space masks; more general two-dimensional structures may
require FDTD or another suitable solver. The data must cover the geometries
and source angles used by optimization.

The aerial image remains the interface to the existing objectives. The
functions in `objectives.py` should not need to know whether that image came
from Abbe or Hopkins.

## Work sequence

1. **Set the physical scope.** Choose a first mask stack and geometry family,
   including materials, thickness, sidewall assumptions, wavelength, and
   allowed source angles.
2. **Define and generate response data.** Start with a small periodic
   line-space set. Store complex responses for both input polarization basis
   states and the relevant outgoing diffraction orders.
3. **Use the data in vector Abbe imaging.** Keep source points mutually
   incoherent, propagate each source through the vector pupil, and compare
   results against the solver and the thin-mask limit.
4. **Make SMO gradients meaningful.** A fixed lookup table can support
   imaging or source-only optimization. Joint mask/source optimization needs
   a differentiable response model, such as a validated interpolant or
   surrogate, or a parameterized geometry optimizer with response
   derivatives.
5. **Add vector Hopkins for mask optimization.** Construct the vector TCC
   from the same mask-response data and implement the paper's decomposition
   separately from Abbe. Compare Hopkins aerial images and gradients with
   direct Abbe on matching cases.
6. **Expand the mask set.** Add more geometries and two-dimensional cases
   only after the response representation and interpolation have been
   checked on held-out solver results.

## Checks before relying on results

- The M3D model approaches the current thin-mask result when topographic
  effects are removed.
- Abbe output agrees with the rigorous solver for the cases used to build
  the response data.
- Hopkins output agrees with direct Abbe within a measured tolerance on the
  same geometry, optics, source, and polarization settings.
- Interpolation remains accurate between sampled geometries and angles.
- Optimization gradients are checked against finite differences or solver
  references where practical.

## Reference

Shaopeng Guo et al., “Mask3D-compatible full-vectorial Hopkins imaging for
lithographic modeling,” *Optica* 12, 924-934 (2025),
<https://doi.org/10.1364/OPTICA.565511>.

The paper presents a vector Hopkins/TCC method with Lanczos decomposition.
The planned Abbe SMO path is a separate direct-imaging implementation that
uses compatible M3D response data; it is not a reproduction of the paper's
Hopkins method.
