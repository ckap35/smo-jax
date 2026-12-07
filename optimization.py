from dataclasses import dataclass

import jax
import jax.numpy as jnp

from imaging import (
    partially_coherent_intensity_2d,
    thin_mask_vector_intensity_2d,
)
from objectives import aerial_objective, printed_objective


def _adam_update(parameters, gradient, first_moment, second_moment,
                 iteration, learning_rate):
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8
    first_moment = beta1 * first_moment + (1 - beta1) * gradient
    second_moment = beta2 * second_moment + (1 - beta2) * gradient ** 2
    corrected_first = first_moment / (1 - beta1 ** iteration)
    corrected_second = second_moment / (1 - beta2 ** iteration)
    parameters = parameters - learning_rate * corrected_first / (
        jnp.sqrt(corrected_second) + epsilon
    )
    return parameters, first_moment, second_moment


@dataclass
class OptimizationResult:
    mode: str
    mask_params: object
    source_params: object
    continuous_mask: object
    source_weights: object
    initial_image: object
    final_image: object
    history: list
    best_objective: float
    best_mask: object
    best_source_weights: object
    best_image: object
    iterations: int
    stopping_reason: str


def weights_from_logits(logits):
    return jax.nn.softmax(logits)


def make_initial_mask(target):
    """Use the binary desired pattern as the initial real mask amplitude."""
    mask = jnp.asarray(target, dtype=jnp.float32)
    if mask.ndim != 2 or mask.shape[0] == 0 or mask.shape[1] == 0:
        raise ValueError("initial target mask must be a nonempty 2D array")
    if not bool(jnp.all(jnp.isfinite(mask))):
        raise ValueError("initial target mask must contain only finite values")
    if bool(jnp.any((mask < 0) | (mask > 1))):
        raise ValueError("initial target mask values must lie in [0, 1]")
    return mask


def make_initial_source_weights(n_sources, seed=0):
    del seed
    return jnp.full((n_sources,), 1 / n_sources, dtype=jnp.float32)


def optimize(mask_initial, target, pupil, source_sigmas,
             weights_initial, mode="joint", objective_mode="aerial",
             dose=1.0, threshold=0.2, beta=12.0,
             steps=200, mask_lr=0.03, source_lr=0.03,
             seed=0, print_every=0, pixel_pitch_nm=10.0,
             wavelength_nm=193.0, numerical_aperture=1.35,
             imaging_model="scalar", vector_pupil=None,
             source_coherency=None):
    """Optimize the mask and source weights together or in a selected mode."""
    del seed, print_every
    mask_initial = jnp.asarray(mask_initial)
    target = jnp.asarray(target)
    pupil = jnp.asarray(pupil)
    source_sigmas = jnp.asarray(source_sigmas)
    weights_initial = jnp.asarray(weights_initial)
    if imaging_model not in ("scalar", "vector"):
        raise ValueError("imaging_model must be 'scalar' or 'vector'")
    if mask_initial.ndim != 2 or mask_initial.shape != target.shape:
        raise ValueError("mask_initial and target must have the same 2D shape")
    if not bool(jnp.all(jnp.isfinite(mask_initial))):
        raise ValueError("mask_initial must contain only finite values")
    if bool(jnp.any((mask_initial < 0) | (mask_initial > 1))):
        raise ValueError("mask_initial values must lie in [0, 1]")
    if imaging_model == "vector":
        if vector_pupil is None or source_coherency is None:
            raise ValueError(
                "vector imaging requires vector_pupil and source_coherency"
            )
        vector_pupil = jnp.asarray(vector_pupil)
        source_coherency = jnp.asarray(source_coherency)
        if vector_pupil.shape != (*mask_initial.shape, 3, 2):
            raise ValueError("vector_pupil must have shape (ny, nx, 3, 2)")
        if source_coherency.shape != (source_sigmas.shape[0], 2, 2):
            raise ValueError(
                "source_coherency must have shape (nsources, 2, 2)"
            )
    source_logits = jnp.log(jnp.clip(weights_initial, 1e-7, None))

    def image_for_mask(mask, weights):
        if imaging_model == "scalar":
            return partially_coherent_intensity_2d(
                mask, pupil, source_sigmas, weights,
                pixel_pitch_nm, wavelength_nm, numerical_aperture,
            )
        return thin_mask_vector_intensity_2d(
            mask, vector_pupil, source_sigmas, source_coherency, weights,
            pixel_pitch_nm, wavelength_nm, numerical_aperture,
        )

    def image_and_loss(mask_params, source_params):
        mask = (jnp.clip(mask_params, 0.0, 1.0)
                if mode in ("mask-only", "joint") else fixed_mask)
        if mode == "mask-only":
            weights = weights_initial
        else:
            weights = weights_from_logits(source_params)
        image = image_for_mask(mask, weights)
        if objective_mode == "aerial":
            loss = aerial_objective(image, target)
        elif objective_mode == "printed-pattern":
            loss = printed_objective(image, target, dose, threshold, beta)
        else:
            raise ValueError("objective_mode must be 'aerial' or 'printed-pattern'")
        return loss, image

    def scalar_loss(mask_params, source_params):
        return image_and_loss(mask_params, source_params)[0]

    value_and_grad = jax.jit(jax.value_and_grad(scalar_loss, argnums=(0, 1)))

    current_mask = mask_initial
    current_source = source_logits
    fixed_mask = mask_initial
    history = []
    best = None

    initial_image = image_for_mask(fixed_mask, weights_initial)

    if mode == "baseline":
        initial_loss = (aerial_objective(initial_image, target) if objective_mode == "aerial"
                        else printed_objective(initial_image, target, dose, threshold, beta))
        return OptimizationResult(
            mode, fixed_mask, weights_initial, fixed_mask, weights_initial,
            initial_image, initial_image, [{"iteration": 0, "loss": float(initial_loss)}],
            float(initial_loss), fixed_mask, weights_initial, initial_image,
            0, "baseline",
        )

    stop_reason = "completed"
    mask_m = jnp.zeros_like(current_mask)
    mask_v = jnp.zeros_like(current_mask)
    source_m = jnp.zeros_like(current_source)
    source_v = jnp.zeros_like(current_source)
    for iteration in range(1, steps + 1):
        loss, grads = value_and_grad(
            fixed_mask if mode == "source-only" else current_mask,
            current_source,
        )
        if not bool(jnp.isfinite(loss)):
            stop_reason = "nonfinite loss"
            break
        mask_grad, source_grad = grads
        if not bool(jnp.all(jnp.isfinite(mask_grad))) or not bool(jnp.all(jnp.isfinite(source_grad))):
            stop_reason = "nonfinite gradient"
            break
        if mode in ("mask-only", "joint"):
            current_mask, mask_m, mask_v = _adam_update(
                current_mask, mask_grad, mask_m, mask_v,
                iteration, mask_lr,
            )
            current_mask = jnp.clip(current_mask, 0.0, 1.0)
        if mode in ("source-only", "joint"):
            current_source, source_m, source_v = _adam_update(
                current_source, source_grad, source_m, source_v,
                iteration, source_lr,
            )

        continuous_mask = fixed_mask if mode == "source-only" else current_mask
        source_weights = (weights_initial if mode == "mask-only"
                          else weights_from_logits(current_source))
        final_image = image_for_mask(continuous_mask, source_weights)
        final_loss = (aerial_objective(final_image, target) if objective_mode == "aerial"
                      else printed_objective(final_image, target, dose, threshold, beta))
        if not bool(jnp.isfinite(final_loss)):
            stop_reason = "nonfinite loss after update"
            break
        record = {"iteration": iteration, "loss": float(final_loss)}
        history.append(record)
        if best is None or float(final_loss) < best[0]:
            best = (float(final_loss), continuous_mask, source_weights, final_image)

    if best is None:
        raise RuntimeError("optimization produced no valid iterate")
    best_loss, best_mask, best_weights, best_image = best
    final_mask = fixed_mask if mode == "source-only" else current_mask
    final_weights = (weights_initial if mode == "mask-only"
                     else weights_from_logits(current_source))
    final_image = image_for_mask(final_mask, final_weights)
    return OptimizationResult(
        mode, current_mask, current_source,
        final_mask, final_weights, initial_image, final_image,
        history, best_loss, best_mask, best_weights, best_image,
        len(history), stop_reason,
    )
