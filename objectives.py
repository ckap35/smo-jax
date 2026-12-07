import jax.numpy as jnp


def aerial_objective(predicted, target):
    return jnp.mean((predicted - target) ** 2)


def printed_objective(predicted, target, dose=1.0, threshold=0.2, beta=12.0):
    resist = jax_sigmoid(beta * (dose * predicted - threshold))
    return jnp.mean((resist - target) ** 2)


def jax_sigmoid(x):
    return 1 / (1 + jnp.exp(-jnp.clip(x, -80, 80)))


def printed_prediction(predicted, dose=1.0, threshold=0.2):
    return dose * predicted >= threshold


def metrics(predicted, target, dose=1.0, threshold=0.2):
    target = jnp.asarray(target)
    predicted = jnp.asarray(predicted)
    hard = printed_prediction(predicted, dose, threshold)
    mismatch = jnp.mean(hard.astype(jnp.float32) != target)
    intersection = jnp.sum(hard & (target >= 0.5))
    union = jnp.sum(hard | (target >= 0.5))
    iou = jnp.where(union > 0, intersection / union,
                    jnp.where(jnp.sum(target >= 0.5) == 0, 1.0, 0.0))
    return {
        "aerial_mse": float(jnp.mean((predicted - target) ** 2)),
        "pixel_mismatch_fraction": float(mismatch),
        "iou": float(iou),
    }
