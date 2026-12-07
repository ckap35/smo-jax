import jax.numpy as jnp
from numpy.testing import assert_allclose
import jax

from imaging import (
    coherent_intensity,
    partially_coherent_intensity,
    coherent_intensity_2d,
    partially_coherent_intensity_2d,
    vector_abbe_intensity_2d,
    thin_mask_vector_intensity_2d,
    circular_pupil_from_na,
    vector_pupil_from_na,
)


def test_dc_only_pupil_passes_mean_mask_amplitude():
    mask = jnp.array([0., 1., 0., 0., 0., 0., 0., 0.])
    pupil = jnp.array([1., 0., 0., 0., 0., 0., 0., 0.])

    intensity = coherent_intensity(mask, pupil)

    expected = jnp.full(8, (1 / 8) ** 2)
    assert_allclose(intensity, expected, rtol=1e-6, atol=0)


def test_open_pupil_recovers_mask_intensity():
    mask = jnp.array([0.0, 0.5, 1.0, 0.0])
    pupil = jnp.ones(4)

    intensity = coherent_intensity(mask, pupil)

    expected = jnp.array([0.0, 0.25, 1.0, 0.0])
    assert_allclose(intensity, expected, rtol=1e-6, atol=1e-7)

def test_positive_source_tilt_shifts_dc_to_positive_fft_bin():
    mask = jnp.ones(4)
    pupil = jnp.array([0.0, 1.0, 0.0, 0.0])

    on_axis = coherent_intensity(mask, pupil, source_bin=0)
    tilted = coherent_intensity(mask, pupil, source_bin=1)

    assert_allclose(on_axis, jnp.zeros(4), atol=1e-7)
    assert_allclose(tilted, jnp.ones(4), rtol=1e-6, atol=1e-7)


def test_partial_coherent_single_source_matches_coherent():
    mask = jnp.array([0.0, 0.5, 1.0, 0.0])
    pupil = jnp.ones(4)
    assert_allclose(
        partially_coherent_intensity(mask, pupil, [1], [1]),
        coherent_intensity(mask, pupil, 1),
    )


def test_partial_coherent_explicit_sum_and_list_weights():
    mask = jnp.array([0.0, 0.5, 1.0, 0.0])
    pupil = jnp.ones(4)
    result = partially_coherent_intensity(mask, pupil, [0, 1], [1.0, 3.0])
    explicit = 0.25 * coherent_intensity(mask, pupil, 0) + 0.75 * coherent_intensity(mask, pupil, 1)
    assert_allclose(result, explicit)


def test_partial_coherent_permutation_preserves_result():
    mask = jnp.ones(4)
    pupil = jnp.array([1.0, 0.0, 0.0, 0.0])
    result = partially_coherent_intensity(mask, pupil, [0, 1], [0.3, 0.7])
    permuted = partially_coherent_intensity(mask, pupil, [1, 0], [0.7, 0.3])
    assert_allclose(result, permuted)


def test_2d_open_pupil_recovers_mask_intensity():
    mask = jnp.array([[0.0, 0.5], [1.0, 0.25]])
    pupil = jnp.ones((2, 2))
    assert_allclose(coherent_intensity_2d(mask, pupil), mask ** 2)


def test_2d_reduces_to_1d_open_pupil():
    mask_1d = jnp.array([0.0, 0.5, 1.0, 0.0])
    mask_2d = mask_1d[None, :]
    pupil_1d = jnp.ones(4)
    pupil_2d = jnp.ones((1, 4))
    assert_allclose(coherent_intensity_2d(mask_2d, pupil_2d)[0],
                    coherent_intensity(mask_1d, pupil_1d))


def test_2d_frequency_selective_tilt_sign():
    mask = jnp.ones((4, 4))
    pupil = jnp.zeros((4, 4)).at[0, 1].set(1.0)
    optical_units = {
        "pixel_pitch_nm": 1.0,
        "wavelength_nm": 1.0,
        "numerical_aperture": 1.0,
    }
    on_axis = coherent_intensity_2d(mask, pupil, (0, 0), **optical_units)
    positive = coherent_intensity_2d(mask, pupil, (0, 0.25), **optical_units)
    assert_allclose(on_axis, jnp.zeros((4, 4)), atol=1e-7)
    assert_allclose(positive, jnp.ones((4, 4)), rtol=1e-6, atol=1e-7)


def test_partially_coherent_2d_jit_agrees_with_eager():
    mask = jnp.array([[0.2, 0.8], [1.0, 0.4]])
    pupil = jnp.ones((2, 2))
    sigmas = jnp.array([[0, 0], [0, 0.5]])
    weights = jnp.array([0.25, 0.75])
    eager = partially_coherent_intensity_2d(mask, pupil, sigmas, weights)
    jitted = jax.jit(partially_coherent_intensity_2d)(mask, pupil, sigmas, weights)
    assert_allclose(eager, jitted)


def test_partially_coherent_2d_accepts_integer_list_weights():
    mask = jnp.array([[0.0, 0.5], [1.0, 0.25]])
    pupil = jnp.ones((2, 2))
    result = partially_coherent_intensity_2d(
        mask, pupil, [[0, 0]], [1]
    )
    assert_allclose(result, mask ** 2)


def test_physical_pupil_and_sigma_grid_use_nm_and_normalized_frequency():
    shape = (32, 32)
    pupil = circular_pupil_from_na(
        shape, pixel_pitch_nm=10.0, wavelength_nm=193.0,
        numerical_aperture=1.35,
    ).at[0, 0].set(0)
    sigma_step = 193.0 / (32 * 10.0 * 1.35)
    mask = jnp.ones(shape)
    on_axis = coherent_intensity_2d(
        mask, pupil, (0, 0), 10.0, 193.0, 1.35
    )
    one_bin_tilt = coherent_intensity_2d(
        mask, pupil, (0, sigma_step), 10.0, 193.0, 1.35
    )
    assert_allclose(on_axis, jnp.zeros(shape), atol=1e-7)
    assert_allclose(one_bin_tilt, jnp.ones(shape), rtol=1e-6, atol=1e-6)


def test_source_sigma_directional_derivative():
    mask = jnp.arange(64, dtype=jnp.float32).reshape(8, 8) / 63
    pupil = jnp.zeros((8, 8)).at[0, 0].set(1).at[0, 1].set(1)
    target = jnp.zeros((8, 8))
    source_sigma = jnp.array([0.0, 0.125])

    def loss(sigma):
        image = coherent_intensity_2d(
            mask, pupil, sigma,
            pixel_pitch_nm=1.0, wavelength_nm=1.0, numerical_aperture=1.0,
        )
        return jnp.mean((image - target) ** 2)

    direction = jnp.array([0.0, 1.0])
    gradient = jax.grad(loss)(source_sigma)
    eps = 1e-3
    finite_difference = (
        loss(source_sigma + eps * direction) -
        loss(source_sigma - eps * direction)
    ) / (2 * eps)
    assert_allclose(finite_difference, jnp.dot(gradient, direction),
                    rtol=0.03, atol=1e-5)


def test_vector_abbe_scalar_limit_matches_scalar_model():
    shape = (8, 8)
    mask = jnp.arange(64, dtype=jnp.float32).reshape(shape) / 63
    pupil = jnp.ones(shape).at[3:6, 3:6].set(0)
    sigmas = jnp.array([[0.0, 0.0], [0.0, 0.125]])
    weights = jnp.array([0.3, 0.7])
    coherency = jnp.broadcast_to(
        jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.complex64),
        (2, 2, 2),
    )
    identity = jnp.eye(2, dtype=jnp.complex64)
    mask_jones = mask[None, :, :, None, None] * identity
    mask_jones = jnp.broadcast_to(mask_jones, (2, *shape, 2, 2))
    vector_pupil = jnp.zeros((*shape, 3, 2), dtype=jnp.complex64)
    vector_pupil = vector_pupil.at[:, :, 0, 0].set(pupil)

    expected = sum(
        weight * coherent_intensity_2d(mask, pupil, sigma)
        for sigma, weight in zip(sigmas, weights)
    )
    actual = jax.jit(vector_abbe_intensity_2d)(
        mask_jones, vector_pupil, sigmas, coherency, weights
    )

    assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)


def test_vector_abbe_jones_conversion_and_incoherent_source_sum():
    shape = (4, 4)
    vector_pupil = jnp.zeros((*shape, 3, 2), dtype=jnp.complex64)
    vector_pupil = vector_pupil.at[:, :, 0, 0].set(1)
    vector_pupil = vector_pupil.at[:, :, 1, 1].set(1)
    source_sigmas = jnp.zeros((2, 2))
    coherency = jnp.broadcast_to(
        jnp.diag(jnp.array([1.0, 0.0], dtype=jnp.complex64)),
        (2, 2, 2),
    )
    mask_jones = jnp.broadcast_to(
        jnp.eye(2, dtype=jnp.complex64), (2, *shape, 2, 2)
    ).at[1].multiply(2.0)
    weights = jnp.array([0.25, 0.75])

    intensity = vector_abbe_intensity_2d(
        mask_jones, vector_pupil, source_sigmas, coherency, weights,
        pixel_pitch_nm=1.0, wavelength_nm=1.0, numerical_aperture=1.0,
    )

    assert_allclose(intensity, jnp.full(shape, 3.25), rtol=1e-6, atol=1e-6)


def test_vector_abbe_gradient_flows_through_jones_matrices():
    shape = (4, 4)
    vector_pupil = jnp.zeros((*shape, 3, 2), dtype=jnp.complex64)
    vector_pupil = vector_pupil.at[:, :, 0, 0].set(1)
    mask_jones = jnp.broadcast_to(
        jnp.eye(2, dtype=jnp.complex64), (1, *shape, 2, 2)
    )
    sigmas = jnp.zeros((1, 2))
    coherency = jnp.array([[[1.0, 0.0], [0.0, 0.0]]])
    weights = jnp.ones((1,))

    def total_intensity(scale):
        response = mask_jones.at[0, :, :, 0, 0].set(scale)
        return jnp.sum(vector_abbe_intensity_2d(
            response, vector_pupil, sigmas, coherency, weights,
            pixel_pitch_nm=1.0, wavelength_nm=1.0,
            numerical_aperture=1.0,
        ))

    assert_allclose(jax.grad(total_intensity)(0.5), 16.0, rtol=1e-6)


def test_unpolarized_thin_mask_matches_scalar_pupil_limit():
    shape = (8, 8)
    mask = jnp.arange(64, dtype=jnp.float32).reshape(shape) / 63
    pupil = jnp.ones(shape).at[3:6, 3:6].set(0)
    sigmas = jnp.array([[0.0, 0.0], [0.0, 0.125]])
    weights = jnp.array([0.3, 0.7])
    coherency = jnp.broadcast_to(
        jnp.eye(2, dtype=jnp.complex64) / 2, (2, 2, 2)
    )
    vector_pupil = jnp.zeros((*shape, 3, 2), dtype=jnp.complex64)
    vector_pupil = vector_pupil.at[:, :, 0, 0].set(pupil)
    vector_pupil = vector_pupil.at[:, :, 1, 1].set(pupil)

    expected = partially_coherent_intensity_2d(
        mask, pupil, sigmas, weights
    )
    actual = thin_mask_vector_intensity_2d(
        mask, vector_pupil, sigmas, coherency, weights
    )

    assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)


def test_aplanatic_vector_pupil_has_axial_field_and_cutoff():
    pupil = vector_pupil_from_na(
        (8, 8), pixel_pitch_nm=1.0, wavelength_nm=1.0,
        numerical_aperture=0.3, refractive_index=1.5,
    )

    assert pupil.shape == (8, 8, 3, 2)
    assert_allclose(pupil[0, 0, :2, :], jnp.eye(2), atol=1e-7)
    assert_allclose(pupil[0, 0, 2, :], jnp.zeros(2), atol=1e-7)
    assert jnp.any(jnp.abs(pupil[0, 1, 2, :]) > 0)
    assert_allclose(pupil[0, 4], jnp.zeros((3, 2)), atol=1e-7)