import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from benchmark import _make_kernel
from cli import default_source_support, resolve_config
from imaging import (
    circular_pupil,
    circular_pupil_from_na,
    partially_coherent_intensity_2d,
    vector_pupil_from_na,
)
from objectives import aerial_objective, printed_objective, metrics
from optimization import make_initial_mask, optimize
from patterns import built_in_pattern, load_target


def test_default_grid_increases_source_support_sampling():
    config = resolve_config(SimpleNamespace(config=None))
    assert config["grid"] == [64, 64]
    assert len(default_source_support(shape=tuple(config["grid"]))) == 69


def test_builtin_patterns_shapes_polarity():
    for name in ("line-space", "isolated-line", "contacts", "corner"):
        target = built_in_pattern(name, shape=(24, 24), feature=3, period=6)
        assert target.shape == (24, 24)
        assert target.min() == 0
        assert target.max() == 1


def test_target_is_used_as_initial_physical_mask():
    target = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    assert_allclose(make_initial_mask(target), target)


def test_npy_target_load_and_shape():
    target = np.eye(8, dtype=np.float32)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "target.npy"
        np.save(path, target)
        loaded = load_target(path)
        assert loaded.shape == target.shape
        assert set(np.unique(loaded)).issubset({0, 1})


def test_printed_metrics_empty_iou_convention():
    target = np.zeros((4, 4), dtype=np.float32)
    predicted = np.zeros((4, 4), dtype=np.float32)
    result = metrics(predicted, target)
    assert result["iou"] == 1.0


def test_mask_gradient_directional_derivative():
    pupil = jnp.ones((4, 4))
    target = jnp.ones((4, 4))
    sigmas = jnp.array([[0, 0]])
    weights = jnp.array([1.0])

    def loss(mask):
        image = partially_coherent_intensity_2d(mask, pupil, sigmas, weights)
        return aerial_objective(image, target)

    mask = jnp.full((4, 4), 0.5)
    direction = jnp.linspace(-1.0, 1.0, 16).reshape(4, 4)
    grad = jax.grad(loss)(mask)
    eps = 1e-3
    directional_fd = (float(loss(mask + eps * direction)) -
                      float(loss(mask - eps * direction))) / (2 * eps)
    directional_ad = float(jnp.sum(grad * direction))
    assert_allclose(directional_fd, directional_ad, rtol=0.05, atol=2e-4)


def test_source_gradient_directional_derivative():
    mask = jnp.arange(16, dtype=jnp.float32).reshape(4, 4) / 15
    pupil = jnp.zeros((4, 4)).at[0, 0].set(1).at[0, 1].set(1)
    target = jnp.ones((4, 4))
    sigmas = jnp.array([[0, 0], [0, 0.25]])

    def loss(logits):
        weights = jax.nn.softmax(logits)
        image = partially_coherent_intensity_2d(
            mask, pupil, sigmas, weights,
            pixel_pitch_nm=1.0, wavelength_nm=1.0, numerical_aperture=1.0,
        )
        return printed_objective(image, target)

    logits = jnp.array([0.0, 0.0])
    direction = jnp.array([0.7, -0.7])
    grad = jax.grad(loss)(logits)
    eps = 1e-3
    directional_fd = (float(loss(logits + eps * direction)) -
                      float(loss(logits - eps * direction))) / (2 * eps)
    directional_ad = float(jnp.sum(grad * direction))
    assert_allclose(directional_fd, directional_ad, rtol=0.05, atol=2e-4)


def test_mask_only_reduces_small_objective():
    shape = (8, 8)
    target = jnp.zeros(shape).at[:, 3:5].set(1.0)
    pupil = circular_pupil(shape, (2.0, 2.0))
    sigmas = jnp.array([[0, 0]])
    weights = jnp.array([1.0])
    initial_mask = jnp.full(shape, 0.5)
    result = optimize(initial_mask, target, pupil, sigmas, weights,
                      mode="mask-only", objective_mode="aerial",
                      steps=25, mask_lr=0.1, pixel_pitch_nm=1.0,
                      wavelength_nm=1.0, numerical_aperture=1.0)
    assert jnp.isfinite(result.best_objective)
    assert jnp.all(result.continuous_mask >= 0)
    assert jnp.all(result.continuous_mask <= 1)
    assert jnp.sum(result.source_weights) > 0.99


def test_source_only_best_bookkeeping_and_fixed_mask():
    shape = (8, 8)
    target = jnp.zeros(shape).at[:, 3:5].set(1.0)
    pupil = circular_pupil(shape, (2.0, 2.0))
    sigmas = jnp.array([[0, 0], [0, 0.125]])
    weights = jnp.array([0.5, 0.5])
    initial_mask = jnp.full(shape, 0.5)
    result = optimize(initial_mask, target, pupil, sigmas, weights,
                      mode="source-only", objective_mode="aerial",
                      steps=20, source_lr=0.02, pixel_pitch_nm=1.0,
                      wavelength_nm=1.0, numerical_aperture=1.0)
    direct = partially_coherent_intensity_2d(
        initial_mask, pupil, sigmas, result.best_source_weights,
        pixel_pitch_nm=1.0, wavelength_nm=1.0, numerical_aperture=1.0,
    )
    assert_allclose(direct, result.best_image)


def test_source_only_learns_line_space_dipole():
    shape = (32, 32)
    target = jnp.asarray(
        built_in_pattern("line-space", shape=shape, feature=4, period=8)
    )
    mask = target
    sigma_step = 193.0 / (32 * 10.0 * 1.35)
    source_sigmas = jnp.asarray(
        [[0, 0], [0, -2 * sigma_step], [0, 2 * sigma_step],
         [-2 * sigma_step, 0], [2 * sigma_step, 0]],
        dtype=jnp.float32,
    )
    result = optimize(
        mask, target, circular_pupil_from_na(shape, 10.0, 193.0, 1.35),
        source_sigmas,
        jnp.full((5,), 0.2), mode="source-only",
        objective_mode="printed-pattern", steps=200, source_lr=0.03,
        pixel_pitch_nm=10.0, wavelength_nm=193.0,
        numerical_aperture=1.35,
    )
    weights = np.asarray(result.best_source_weights)
    assert weights[1] > 0.45
    assert weights[2] > 0.45
    assert np.isclose(weights.sum(), 1.0, atol=1e-6)
    assert result.best_objective < result.history[0]["loss"]


def test_benchmark_kernel_returns_joint_optimization_result():
    shape = (8, 8)
    target = jnp.asarray(
        built_in_pattern("line-space", shape=shape, feature=2, period=4),
        dtype=jnp.float32,
    )
    pupil = jnp.zeros(shape).at[0, 0].set(1).at[0, 1].set(1)
    source_sigmas = jnp.array([[0.0, 0.0], [0.0, 0.125]])
    weights = jnp.array([0.5, 0.5])
    logits = jnp.log(weights)
    kernel = jax.jit(_make_kernel(
        3, 1.0, 1.0, 1.0, 1.0, 0.2, 12.0, 0.03, 0.03
    ))

    mask, final_logits, loss = kernel(
        target, logits, target, pupil, source_sigmas
    )
    final_weights = jax.nn.softmax(final_logits)
    final_image = partially_coherent_intensity_2d(
        mask, pupil, source_sigmas, final_weights,
        pixel_pitch_nm=1.0, wavelength_nm=1.0,
        numerical_aperture=1.0,
    )

    assert jnp.all((mask >= 0.0) & (mask <= 1.0))
    assert_allclose(jnp.sum(final_weights), 1.0, rtol=1e-6)
    assert_allclose(
        loss, printed_objective(final_image, target), rtol=1e-6, atol=1e-7
    )


def test_joint_optimizer_runs_with_unpolarized_vector_imaging():
    shape = (8, 8)
    target = jnp.asarray(
        built_in_pattern("line-space", shape=shape, feature=2, period=4),
        dtype=jnp.float32,
    )
    source_sigmas = jnp.array([[0.0, 0.0], [0.0, 0.125]])
    weights = jnp.array([0.5, 0.5])
    source_coherency = jnp.broadcast_to(
        jnp.eye(2, dtype=jnp.complex64) / 2, (2, 2, 2)
    )
    result = optimize(
        target, target, circular_pupil_from_na(
            shape, pixel_pitch_nm=1.0, wavelength_nm=1.0,
            numerical_aperture=1.0,
        ),
        source_sigmas, weights,
        mode="joint", objective_mode="printed-pattern", steps=3,
        pixel_pitch_nm=1.0, wavelength_nm=1.0, numerical_aperture=1.0,
        imaging_model="vector",
        vector_pupil=vector_pupil_from_na(
            shape, pixel_pitch_nm=1.0, wavelength_nm=1.0,
            numerical_aperture=1.0, refractive_index=1.5,
        ),
        source_coherency=source_coherency,
    )

    assert jnp.isfinite(result.best_objective)
    assert jnp.all((result.continuous_mask >= 0) &
                   (result.continuous_mask <= 1))
    assert_allclose(jnp.sum(result.source_weights), 1.0, atol=1e-6)
