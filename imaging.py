import jax
import jax.numpy as jnp


def _validate_1d(mask, pupil):
    mask = jnp.asarray(mask)
    pupil = jnp.asarray(pupil)
    if mask.ndim != 1:
        raise ValueError("mask must be a 1D array")
    if pupil.shape != mask.shape:
        raise ValueError("pupil and mask must have the same 1D shape")
    if mask.shape[0] == 0:
        raise ValueError("mask must contain at least one sample")
    return mask, pupil


def coherent_intensity(mask, pupil, source_bin=0):
    """Return 1D image intensity for a source tilt measured in native FFT bins.

    The positive source tilt convention is ``exp(+i 2 pi source_bin n/N)``.
    All FFTs use NumPy/JAX normalization: forward transforms scale by 1 and
    inverse transforms scale by 1/N.
    """
    mask, pupil = _validate_1d(mask, pupil)
    n_samples = mask.shape[0]
    n = jnp.arange(n_samples)
    incident_field = jnp.exp(2j * jnp.pi * jnp.asarray(source_bin) * n / n_samples)
    mask_spectrum = jnp.fft.fft(mask * incident_field)
    image_field = jnp.fft.ifft(pupil * mask_spectrum)
    return jnp.abs(image_field) ** 2


def partially_coherent_intensity(mask, pupil, source_bins, source_weights):
    """Sum incoherent 1D source intensities with normalized weights.

    Public weights are normalized by a positive sum.  JAX/NumPy array weights
    and Python lists are accepted.  Normalization keeps total illumination at
    one even if the caller supplies unnormalized weights.
    """
    mask, pupil = _validate_1d(mask, pupil)
    source_bins = jnp.asarray(source_bins)
    weights = jnp.asarray(source_weights)
    weights = weights.astype(jnp.result_type(weights.dtype, jnp.float32))
    if source_bins.ndim == 0:
        source_bins = source_bins[None]
    if source_bins.ndim != 1:
        raise ValueError("source_bins must be a 1D sequence")
    if weights.ndim != 1 or weights.shape[0] != source_bins.shape[0]:
        raise ValueError("source_weights must match source_bins")
    if source_bins.shape[0] == 0:
        raise ValueError("at least one source bin is required")
    weights = jax.lax.cond(
        jnp.sum(weights) <= 0,
        lambda x: jnp.full_like(x, jnp.nan, dtype=jnp.result_type(x, jnp.float32)),
        lambda x: x / jnp.sum(x),
        weights,
    )
    intensities = jnp.stack([coherent_intensity(mask, pupil, b) for b in source_bins])
    return jnp.sum(intensities * weights[:, None], axis=0)


def _pixel_pitch_pair(pixel_pitch_nm):
    pitch = jnp.asarray(pixel_pitch_nm)
    if pitch.ndim == 0:
        return pitch, pitch
    if pitch.shape != (2,):
        raise ValueError("pixel_pitch_nm must be a scalar or (dy, dx)")
    return pitch[0], pitch[1]


def coherent_intensity_2d(
    mask,
    pupil,
    source_sigma=(0, 0),
    pixel_pitch_nm=10.0,
    wavelength_nm=193.0,
    numerical_aperture=1.35,
):
    """Return a 2D image for source coordinates ``(sigma_y, sigma_x)``.

    Sigma is spatial frequency normalized to the pupil cutoff:
    ``sigma = f_source * wavelength / NA``. Physical distances are in nm.
    """
    mask = jnp.asarray(mask)
    pupil = jnp.asarray(pupil)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if pupil.shape != mask.shape:
        raise ValueError("pupil and mask must have the same 2D shape")
    if mask.shape[0] == 0 or mask.shape[1] == 0:
        raise ValueError("mask dimensions must be nonempty")
    source_sigma = jnp.asarray(source_sigma)
    if source_sigma.shape != (2,):
        raise ValueError("source_sigma must be a (sigma_y, sigma_x) pair")
    sigma_y, sigma_x = source_sigma
    dy, dx = _pixel_pitch_pair(pixel_pitch_nm)
    ny, nx = mask.shape
    y = jnp.arange(ny)[:, None]
    x = jnp.arange(nx)[None, :]
    incident = jnp.exp(2j * jnp.pi * numerical_aperture / wavelength_nm * (
        sigma_y * dy * y + sigma_x * dx * x
    ))
    spectrum = jnp.fft.fft2(mask * incident)
    image_field = jnp.fft.ifft2(pupil * spectrum)
    return jnp.abs(image_field) ** 2


def partially_coherent_intensity_2d(
    mask,
    pupil,
    source_sigmas,
    source_weights,
    pixel_pitch_nm=10.0,
    wavelength_nm=193.0,
    numerical_aperture=1.35,
):
    """Sum incoherent 2D source intensities for normalized sigma coordinates."""
    mask = jnp.asarray(mask)
    pupil = jnp.asarray(pupil)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if pupil.shape != mask.shape:
        raise ValueError("pupil and mask must have the same 2D shape")
    if mask.shape[0] == 0 or mask.shape[1] == 0:
        raise ValueError("mask dimensions must be nonempty")
    source_sigmas = jnp.asarray(source_sigmas)
    weights = jnp.asarray(source_weights)
    weights = weights.astype(jnp.result_type(weights.dtype, jnp.float32))
    if source_sigmas.ndim != 2 or source_sigmas.shape[1] != 2:
        raise ValueError("source_sigmas must have shape (nsources, 2)")
    if weights.ndim != 1 or weights.shape[0] != source_sigmas.shape[0]:
        raise ValueError("source_weights must match source_sigmas")
    if source_sigmas.shape[0] == 0:
        raise ValueError("at least one source coordinate is required")
    total = jnp.sum(weights)
    weights = jnp.where(total > 0, weights / jnp.maximum(total, jnp.finfo(weights.dtype).eps),
                       jnp.full_like(weights, jnp.nan))
    ny, nx = mask.shape
    dy, dx = _pixel_pitch_pair(pixel_pitch_nm)
    y = jnp.arange(ny)[:, None]
    x = jnp.arange(nx)[None, :]
    def coherent_for_sigma(source_sigma):
        incident = jnp.exp(2j * jnp.pi * (
            numerical_aperture / wavelength_nm * (
                source_sigma[0] * dy * y + source_sigma[1] * dx * x
            )
        ))
        field = jnp.fft.ifft2(pupil * jnp.fft.fft2(mask * incident))
        return jnp.abs(field) ** 2

    intensities = jax.vmap(coherent_for_sigma)(source_sigmas)
    return jnp.sum(intensities * weights[:, None, None], axis=0)


def vector_abbe_intensity_2d(
    mask_jones,
    vector_pupil,
    source_sigmas,
    source_coherency,
    source_weights,
    pixel_pitch_nm=10.0,
    wavelength_nm=193.0,
    numerical_aperture=1.35,
):
    """Image precomputed, angle-dependent Jones mask responses by Abbe summation.

    ``mask_jones`` has shape ``(nsources, ny, nx, 2, 2)`` and contains the
    response for the selected mask geometry at each source angle.
    ``vector_pupil`` has shape ``(ny, nx, 3, 2)`` in native FFT order.
    ``source_coherency`` has shape ``(nsources, 2, 2)``. Its trace should be
    one; ``eye(2) / 2`` represents unpolarized illumination.
    """
    mask_jones = jnp.asarray(mask_jones)
    vector_pupil = jnp.asarray(vector_pupil)
    source_sigmas = jnp.asarray(source_sigmas)
    source_coherency = jnp.asarray(source_coherency)
    weights = jnp.asarray(source_weights)
    if mask_jones.ndim != 5 or mask_jones.shape[-2:] != (2, 2):
        raise ValueError("mask_jones must have shape (nsources, ny, nx, 2, 2)")
    nsources, ny, nx = mask_jones.shape[:3]
    if nsources == 0 or ny == 0 or nx == 0:
        raise ValueError("mask_jones dimensions must be nonempty")
    if vector_pupil.shape != (ny, nx, 3, 2):
        raise ValueError("vector_pupil must have shape (ny, nx, 3, 2)")
    if source_sigmas.shape != (nsources, 2):
        raise ValueError("source_sigmas must have shape (nsources, 2)")
    if source_coherency.shape != (nsources, 2, 2):
        raise ValueError("source_coherency must have shape (nsources, 2, 2)")
    if weights.shape != (nsources,):
        raise ValueError("source_weights must have shape (nsources,)")

    weights = weights.astype(jnp.result_type(weights.dtype, jnp.float32))
    total_weight = jnp.sum(weights)
    weights = jnp.where(
        total_weight > 0,
        weights / jnp.maximum(total_weight, jnp.finfo(weights.dtype).eps),
        jnp.full_like(weights, jnp.nan),
    )
    dy, dx = _pixel_pitch_pair(pixel_pitch_nm)
    y = jnp.arange(ny)[:, None]
    x = jnp.arange(nx)[None, :]

    def image_for_source(mask_response, source_sigma, coherency):
        incident_phase = jnp.exp(2j * jnp.pi * (
            numerical_aperture / wavelength_nm * (
                source_sigma[0] * dy * y + source_sigma[1] * dx * x
            )
        ))
        mask_field = mask_response * incident_phase[..., None, None]
        spectrum = jnp.fft.fft2(mask_field, axes=(0, 1))
        image_spectrum = jnp.einsum(
            "yxoi,yxij->yxoj", vector_pupil, spectrum
        )
        image_field = jnp.fft.ifft2(image_spectrum, axes=(0, 1))
        return jnp.real(jnp.einsum(
            "yxoi,ij,yxoj->yx", image_field, coherency,
            jnp.conj(image_field),
        ))

    intensities = jax.vmap(image_for_source)(
        mask_jones, source_sigmas, source_coherency
    )
    return jnp.sum(intensities * weights[:, None, None], axis=0)


def thin_mask_vector_intensity_2d(
    mask,
    vector_pupil,
    source_sigmas,
    source_coherency,
    source_weights,
    pixel_pitch_nm=10.0,
    wavelength_nm=193.0,
    numerical_aperture=1.35,
):
    """Image a scalar thin mask with a vector pupil and Abbe source sum."""
    mask = jnp.asarray(mask)
    if mask.ndim != 2 or mask.shape[0] == 0 or mask.shape[1] == 0:
        raise ValueError("mask must be a nonempty 2D array")
    source_sigmas = jnp.asarray(source_sigmas)
    identity = jnp.eye(2, dtype=jnp.complex64)
    response = mask[None, :, :, None, None] * identity
    response = jnp.broadcast_to(
        response, (source_sigmas.shape[0], *mask.shape, 2, 2)
    )
    return vector_abbe_intensity_2d(
        response, vector_pupil, source_sigmas, source_coherency,
        source_weights, pixel_pitch_nm, wavelength_nm, numerical_aperture,
    )


def circular_pupil_from_na(
    shape,
    pixel_pitch_nm=10.0,
    wavelength_nm=193.0,
    numerical_aperture=1.35,
):
    """Build a native-order binary pupil using physical frequency units.

    The passband is ``sqrt(fy**2 + fx**2) <= NA / wavelength``. Distances
    and wavelength use nm; frequencies are cycles/nm.
    """
    ny, nx = shape
    if ny <= 0 or nx <= 0:
        raise ValueError("pupil dimensions must be positive")
    dy, dx = _pixel_pitch_pair(pixel_pitch_nm)
    fy = jnp.fft.fftfreq(ny, d=dy)
    fx = jnp.fft.fftfreq(nx, d=dx)
    cutoff = numerical_aperture / wavelength_nm
    radius_squared = fy[:, None] ** 2 + fx[None, :] ** 2
    return (radius_squared <= cutoff ** 2).astype(jnp.float32)


def vector_pupil_from_na(
    shape,
    pixel_pitch_nm=10.0,
    wavelength_nm=193.0,
    numerical_aperture=1.35,
    refractive_index=1.44,
):
    """Build an aplanatic high-NA pupil mapping two inputs to three fields."""
    ny, nx = shape
    if ny <= 0 or nx <= 0:
        raise ValueError("pupil dimensions must be positive")
    if wavelength_nm <= 0 or numerical_aperture <= 0:
        raise ValueError("wavelength_nm and numerical_aperture must be positive")
    if refractive_index <= 0 or numerical_aperture > refractive_index:
        raise ValueError("refractive_index must be at least numerical_aperture")
    dy, dx = _pixel_pitch_pair(pixel_pitch_nm)
    fy = jnp.fft.fftfreq(ny, d=dy)
    fx = jnp.fft.fftfreq(nx, d=dx)
    sin_y = wavelength_nm * fy / refractive_index
    sin_x = wavelength_nm * fx / refractive_index
    sin_squared = sin_y[:, None] ** 2 + sin_x[None, :] ** 2
    sin_theta = jnp.sqrt(sin_squared)
    cos_theta = jnp.sqrt(jnp.maximum(1.0 - sin_squared, 0.0))
    in_pupil = sin_squared <= (numerical_aperture / refractive_index) ** 2
    cos_phi = jnp.where(sin_theta > 0, sin_x[None, :] / sin_theta, 1.0)
    sin_phi = jnp.where(sin_theta > 0, sin_y[:, None] / sin_theta, 0.0)
    apodization = jnp.sqrt(cos_theta) * in_pupil

    p00 = apodization * (
        cos_theta * cos_phi ** 2 + sin_phi ** 2
    )
    p01 = apodization * (cos_theta - 1.0) * sin_phi * cos_phi
    p10 = p01
    p11 = apodization * (
        cos_theta * sin_phi ** 2 + cos_phi ** 2
    )
    p20 = -apodization * sin_theta * cos_phi
    p21 = -apodization * sin_theta * sin_phi
    row_x = jnp.stack((p00, p01), axis=-1)
    row_y = jnp.stack((p10, p11), axis=-1)
    row_z = jnp.stack((p20, p21), axis=-1)
    return jnp.stack((row_x, row_y, row_z), axis=-2)


def circular_pupil(shape, cutoff_bins):
    """Create a circular native-FFT pupil from cutoff radius in FFT bins.

    ``cutoff_bins`` may be a scalar radius or ``(radius_y, radius_x)``.
    The returned pupil has real amplitude one inside the disk and zero outside.
    """
    ny, nx = shape
    y = jnp.fft.fftshift(jnp.fft.fftfreq(ny) * ny)
    x = jnp.fft.fftshift(jnp.fft.fftfreq(nx) * nx)
    cutoff = jnp.asarray(cutoff_bins)
    if cutoff.ndim == 0:
        ry = rx = cutoff
    elif cutoff.shape == (2,):
        ry, rx = cutoff
    else:
        raise ValueError("cutoff_bins must be a scalar or (radius_y, radius_x)")
    radius = jnp.sqrt((y[:, None] / ry) ** 2 +
                      (x[None, :] / rx) ** 2)
    return jnp.fft.ifftshift((radius <= 1).astype(jnp.float32))