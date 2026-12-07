import argparse
from importlib.metadata import version
import json
import platform
import sys
import time
from copy import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from imaging import (
    circular_pupil_from_na,
    partially_coherent_intensity_2d,
    thin_mask_vector_intensity_2d,
    vector_pupil_from_na,
)
from objectives import jax_sigmoid, printed_prediction, metrics
from optimization import optimize
from patterns import built_in_pattern, load_target


def default_source_support(
    shape=(64, 64),
    pixel_pitch_nm=10.0,
    wavelength_nm=193.0,
    numerical_aperture=1.35,
    support_sigma=1.0,
):
    pitch = np.asarray(pixel_pitch_nm, dtype=float)
    if pitch.ndim == 0:
        pitch_y, pitch_x = float(pitch), float(pitch)
    elif pitch.shape == (2,):
        pitch_y, pitch_x = pitch
    else:
        raise ValueError("pixel_pitch_nm must be a scalar or (dy, dx)")
    sigma_step_y = wavelength_nm / (shape[0] * pitch_y * numerical_aperture)
    sigma_step_x = wavelength_nm / (shape[1] * pitch_x * numerical_aperture)
    max_bin_y = int(np.floor(support_sigma / sigma_step_y))
    max_bin_x = int(np.floor(support_sigma / sigma_step_x))
    candidates = []
    for iy in range(-max_bin_y, max_bin_y + 1):
        for ix in range(-max_bin_x, max_bin_x + 1):
            sigma_y, sigma_x = iy * sigma_step_y, ix * sigma_step_x
            if sigma_y * sigma_y + sigma_x * sigma_x <= support_sigma ** 2 + 1e-12:
                candidates.append((sigma_y, sigma_x))
    return candidates


def resolve_config(args):
    defaults = {
        "grid": [64, 64],
        "pixel_pitch_nm": 10.0,
        "wavelength_nm": 193.0,
        "numerical_aperture": 1.35,
        "image_space_refractive_index": 1.44,
        "imaging_model": "scalar",
        "source_support_sigma": 1.0,
        "source_support": None,
        "source_weights": None,
        "padding": [0, 0],
        "pattern": {
            "feature": 4,
            "period": 8,
            "orientation": "x",
        },
        "objective": {
            "mode": "printed-pattern",
            "dose": 1.0,
            "threshold": 0.2,
            "beta": 12.0,
        },
        "optimization": {
            "steps": 200,
            "mask_lr": 0.03,
            "source_lr": 0.03,
        },
        "seed": 0,
        "dtype": "float32",
        "binarization_threshold": 0.5,
    }
    if args.config:
        with open(args.config, "r", encoding="utf-8") as handle:
            supplied = json.load(handle)
        for key, value in supplied.items():
            if isinstance(value, dict) and isinstance(defaults.get(key), dict):
                defaults[key].update(value)
            else:
                defaults[key] = value
    return defaults


def save_figure(path, target, initial_mask, initial_image, result,
                binary_mask, final_source, source_sigmas, result_comparison,
                history_all, config):
    fig, axes = plt.subplots(3, 4, figsize=(13, 9), constrained_layout=True)
    vmax = max(1e-6, float(np.max(initial_image)), float(np.max(result.final_image)))
    panels = [
        (axes[0, 0], target, "Target", "gray", None),
        (axes[0, 1], initial_mask, "Initial mask", "gray", None),
        (axes[0, 2], initial_image, "Initial aerial image", "inferno", vmax),
        (axes[0, 3], result.continuous_mask, "Optimized continuous mask", "gray", None),
    ]
    for ax, data, title, cmap, hi in panels:
        ax.imshow(np.asarray(data), cmap=cmap, vmin=0,
                  vmax=(hi if hi is not None else None),
                  interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    axes[1, 0].imshow(np.asarray(result.final_image), cmap="inferno",
                      vmin=0, vmax=vmax, interpolation="nearest")
    axes[1, 0].set_title("Final aerial image")
    axes[1, 0].axis("off")
    soft = jax_sigmoid(config["objective"]["dose"] * result.final_image -
                       config["objective"]["threshold"])
    hard = printed_prediction(result.final_image,
                              config["objective"]["dose"],
                              config["objective"]["threshold"])
    axes[1, 1].imshow(np.asarray(soft), cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
    axes[1, 1].set_title("Soft printed prediction")
    axes[1, 1].axis("off")
    axes[1, 2].imshow(np.asarray(hard), cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
    axes[1, 2].set_title("Hard printed prediction")
    axes[1, 2].axis("off")
    axes[1, 3].imshow(np.asarray(binary_mask), cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
    axes[1, 3].set_title("Binarized mask")
    axes[1, 3].axis("off")
    sigmas = np.asarray(source_sigmas)
    weights = np.asarray(final_source)
    ny, nx = np.asarray(target).shape
    pitch = np.asarray(config["pixel_pitch_nm"], dtype=float)
    if pitch.ndim == 0:
        pitch_y, pitch_x = float(pitch), float(pitch)
    else:
        pitch_y, pitch_x = pitch
    sigma_step_y = config["wavelength_nm"] / (
        ny * pitch_y * config["numerical_aperture"]
    )
    sigma_step_x = config["wavelength_nm"] / (
        nx * pitch_x * config["numerical_aperture"]
    )
    grid_indices = np.rint(
        sigmas / np.array([sigma_step_y, sigma_step_x])
    ).astype(int)
    min_y, min_x = grid_indices.min(axis=0)
    max_y, max_x = grid_indices.max(axis=0)
    source_map = np.full(
        (max_y - min_y + 1, max_x - min_x + 1), np.nan, dtype=float
    )
    for (iy, ix), weight in zip(grid_indices, weights):
        source_map[iy - min_y, ix - min_x] = weight
    source_cmap = plt.get_cmap("jet").copy()
    source_cmap.set_bad("white")
    source_image = axes[2, 0].imshow(
        source_map,
        origin="lower",
        interpolation="nearest",
        cmap=source_cmap,
        vmin=0,
        vmax=max(float(weights.max()), 1e-6),
        extent=(
            (min_x - 0.5) * sigma_step_x,
            (max_x + 0.5) * sigma_step_x,
            (min_y - 0.5) * sigma_step_y,
            (max_y + 0.5) * sigma_step_y,
        ),
    )
    fig.colorbar(source_image, ax=axes[2, 0], label="Source intensity (weight)")
    axes[2, 0].set_aspect("equal")
    x_grid = (np.arange(min_x, max_x) + 0.5) * sigma_step_x
    y_grid = (np.arange(min_y, max_y) + 0.5) * sigma_step_y
    axes[2, 0].set_xticks(x_grid, minor=True)
    axes[2, 0].set_yticks(y_grid, minor=True)
    axes[2, 0].grid(
        which="minor", color="black", linewidth=0.6, alpha=0.55
    )
    axes[2, 0].tick_params(which="minor", bottom=False, left=False)
    axes[2, 0].set_axisbelow(False)
    axes[2, 0].set_xlabel("sigma_x")
    axes[2, 0].set_ylabel("sigma_y")
    axes[2, 0].set_title("Source intensity map")
    for name, result_obj in history_all.items():
        history = result_obj.history
        if history:
            axes[2, 1].plot([h["iteration"] for h in history],
                            [h["loss"] for h in history], label=name)
    axes[2, 1].set_xlabel("Iteration")
    axes[2, 1].set_ylabel("Loss")
    axes[2, 1].set_title("Loss histories")
    axes[2, 1].legend(fontsize=7)
    names = list(result_comparison)
    values = [result_comparison[n]["aerial_mse"] for n in names]
    axes[2, 2].bar(names, values)
    axes[2, 2].set_title("Aerial MSE")
    axes[2, 2].tick_params(axis="x", rotation=25)
    mismatch = [result_comparison[n]["pixel_mismatch_fraction"] for n in names]
    axes[2, 3].bar(names, mismatch)
    axes[2, 3].set_title("Printed mismatch")
    axes[2, 3].tick_params(axis="x", rotation=25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Run source-mask optimization for a 2D target"
    )
    parser.add_argument("--pattern", help="Built-in pattern name")
    parser.add_argument("--target-file", help="2D .npy or grayscale .png target")
    parser.add_argument("--config", help="JSON configuration file")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--mode", choices=["baseline", "mask-only", "source-only", "joint", "all"],
                        default="all")
    parser.add_argument("--objective", choices=["aerial", "printed-pattern"], default=None)
    parser.add_argument("--imaging-model", choices=["scalar", "vector"], default=None)
    args = parser.parse_args()
    if not args.pattern and not args.target_file:
        parser.error("one of --pattern or --target-file is required")
    if args.pattern and args.target_file:
        parser.error("use either --pattern or --target-file, not both")

    config = resolve_config(args)
    if args.objective:
        config["objective"]["mode"] = args.objective
    if args.imaging_model:
        config["imaging_model"] = args.imaging_model
    shape = tuple(config["grid"])
    if len(shape) != 2 or any(n <= 0 for n in shape):
        raise ValueError("grid must contain two positive dimensions")
    if config["dtype"] == "float32":
        jax.config.update("jax_enable_x64", False)
    elif config["dtype"] == "float64":
        jax.config.update("jax_enable_x64", True)
    else:
        raise ValueError("dtype must be 'float32' or 'float64'")

    if args.target_file:
        target = load_target(args.target_file)
        if target.shape != shape:
            raise ValueError("target shape %s does not match grid %s" % (target.shape, shape))
    else:
        pattern_config = config["pattern"]
        target = built_in_pattern(
            args.pattern, shape=shape,
            feature=pattern_config["feature"],
            period=pattern_config["period"],
            orientation=pattern_config["orientation"],
        )

    pixel_pitch_nm = config["pixel_pitch_nm"]
    wavelength_nm = float(config["wavelength_nm"])
    numerical_aperture = float(config["numerical_aperture"])
    support_sigma = float(config["source_support_sigma"])
    if wavelength_nm <= 0 or numerical_aperture <= 0:
        raise ValueError("wavelength_nm and numerical_aperture must be positive")
    if not 0 < support_sigma <= 1:
        raise ValueError("source_support_sigma must be in (0, 1]")
    pitch = np.asarray(pixel_pitch_nm, dtype=float)
    if pitch.ndim == 0:
        pitch_y, pitch_x = float(pitch), float(pitch)
    elif pitch.shape == (2,):
        pitch_y, pitch_x = pitch
    else:
        raise ValueError("pixel_pitch_nm must be a scalar or (dy, dx)")
    if pitch_y <= 0 or pitch_x <= 0:
        raise ValueError("pixel pitches must be positive")
    pupil_cutoff = numerical_aperture / wavelength_nm
    nyquist_y = 1 / (2 * pitch_y)
    nyquist_x = 1 / (2 * pitch_x)
    if pupil_cutoff > min(nyquist_y, nyquist_x):
        raise ValueError(
            "grid sampling is too coarse for the NA/wavelength pupil; "
            "reduce pixel_pitch_nm or use a lower NA"
        )
    pupil = circular_pupil_from_na(
        shape, pixel_pitch_nm, wavelength_nm, numerical_aperture
    )
    imaging_model = config["imaging_model"]
    if imaging_model not in ("scalar", "vector"):
        raise ValueError("imaging_model must be 'scalar' or 'vector'")
    vector_pupil = None
    if imaging_model == "vector":
        vector_pupil = vector_pupil_from_na(
            shape, pixel_pitch_nm, wavelength_nm, numerical_aperture,
            float(config["image_space_refractive_index"]),
        )
    if config["source_support"] is None:
        source_support = default_source_support(
            shape, pixel_pitch_nm, wavelength_nm, numerical_aperture,
            support_sigma,
        )
    else:
        source_support = [tuple(p) for p in config["source_support"]]
    source_sigmas = np.asarray(source_support, dtype=np.float32)
    if source_sigmas.shape != (len(source_support), 2) or len(source_support) == 0:
        raise ValueError("source_support must be a nonempty list of (sigma_y, sigma_x)")
    if len(np.unique(source_sigmas, axis=0)) != len(source_sigmas):
        raise ValueError("source_support must not contain duplicate coordinates")
    if np.any(np.linalg.norm(source_sigmas, axis=1) > support_sigma + 1e-6):
        raise ValueError("source coordinates must lie within source_support_sigma")
    sigma_step = np.array([
        wavelength_nm / (shape[0] * pitch_y * numerical_aperture),
        wavelength_nm / (shape[1] * pitch_x * numerical_aperture),
    ])
    bin_coordinates = source_sigmas / sigma_step
    if not np.allclose(bin_coordinates, np.rint(bin_coordinates), atol=1e-5):
        raise ValueError(
            "source sigma coordinates must align with the configured FFT-bin "
            "sampling grid"
        )
    source_extent_y = (
        np.max(np.abs(source_sigmas[:, 0])) + 1.0
    ) * pupil_cutoff
    source_extent_x = (
        np.max(np.abs(source_sigmas[:, 1])) + 1.0
    ) * pupil_cutoff
    if source_extent_y > nyquist_y or source_extent_x > nyquist_x:
        raise ValueError(
            "source support plus pupil cutoff exceeds Nyquist; increase grid "
            "sampling or reduce source_support_sigma/NA"
        )
    source_sigmas = jnp.asarray(source_sigmas)
    if config["source_weights"] is None:
        source_weights = jnp.full((len(source_support),), 1 / len(source_support),
                                  dtype=jnp.float32)
    else:
        source_weights = jnp.asarray(config["source_weights"], dtype=jnp.float32)
        if source_weights.shape != (len(source_support),):
            raise ValueError("source_weights must match source_support")
        total = float(jnp.sum(source_weights))
        if total <= 0:
            raise ValueError("source_weights must have a positive sum")
        source_weights = source_weights / total
    source_coherency = None
    if imaging_model == "vector":
        unpolarized = jnp.eye(2, dtype=jnp.complex64) / 2
        source_coherency = jnp.broadcast_to(
            unpolarized, (len(source_support), 2, 2)
        )

    target_jax = jnp.asarray(target)
    mask_initial = jnp.asarray(target_jax, dtype=jnp.float32)
    objective = config["objective"]
    opt = config["optimization"]
    modes = ["baseline", "mask-only", "source-only", "joint"] if args.mode == "all" else [args.mode]
    results = {}
    for mode in modes:
        results[mode] = optimize(
            mask_initial, target_jax, pupil, source_sigmas, source_weights,
            mode=mode, objective_mode=objective["mode"],
            dose=objective["dose"], threshold=objective["threshold"],
            beta=objective["beta"], steps=opt["steps"],
            mask_lr=opt["mask_lr"], source_lr=opt["source_lr"],
            seed=config["seed"],
            pixel_pitch_nm=pixel_pitch_nm,
            wavelength_nm=wavelength_nm,
            numerical_aperture=numerical_aperture,
            imaging_model=imaging_model,
            vector_pupil=vector_pupil,
            source_coherency=source_coherency,
        )

    reference = results["joint"] if "joint" in results else results[modes[-1]]
    selected = copy(reference)
    selected.continuous_mask = reference.best_mask
    selected.source_weights = reference.best_source_weights
    selected.final_image = reference.best_image
    binary_threshold = float(config["binarization_threshold"])
    binary_mask = selected.continuous_mask >= binary_threshold
    binary_mask_float = binary_mask.astype(jnp.float32)
    if imaging_model == "scalar":
        binary_image = partially_coherent_intensity_2d(
            binary_mask_float, pupil, source_sigmas, selected.source_weights,
            pixel_pitch_nm, wavelength_nm, numerical_aperture,
        )
    else:
        binary_image = thin_mask_vector_intensity_2d(
            binary_mask_float, vector_pupil, source_sigmas, source_coherency,
            selected.source_weights, pixel_pitch_nm, wavelength_nm,
            numerical_aperture,
        )

    root = Path(args.output_dir)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = args.pattern or Path(args.target_file).stem
    model_suffix = "-vector" if imaging_model == "vector" else ""
    run_dir = root / ("run-" + stamp + "-" + label + model_suffix)
    run_dir.mkdir(parents=True, exist_ok=False)

    comparison = {}
    for name, result in results.items():
        comparison[name] = metrics(
            result.best_image, target_jax,
            objective["dose"], objective["threshold"]
        )
        comparison[name]["objective"] = float(
            objectives_for(result.best_image, target_jax, objective)
        )
        comparison[name]["initial_objective"] = float(
            objectives_for(result.initial_image, target_jax, objective)
        )
        comparison[name]["best_valid_objective"] = result.best_objective
        comparison[name]["iterations"] = result.iterations
        comparison[name]["stopping_reason"] = result.stopping_reason
        comparison[name]["source_weight_l1_change"] = float(
            jnp.sum(jnp.abs(result.best_source_weights - source_weights))
        )

    binary_metrics = metrics(binary_image, target_jax,
                             objective["dose"], objective["threshold"])
    binary_metrics["objective"] = float(
        objectives_for(binary_image, target_jax, objective)
    )
    comparison["binarized_" + selected.mode] = binary_metrics

    mode_arrays = {}
    for mode_name, result in results.items():
        mode_arrays["mask_" + mode_name] = np.asarray(result.best_mask)
        mode_arrays["source_weights_" + mode_name] = np.asarray(
            result.best_source_weights
        )
        mode_arrays["aerial_" + mode_name] = np.asarray(result.best_image)
    np.savez_compressed(
        run_dir / "arrays.npz",
        target=np.asarray(target),
        initial_mask=np.asarray(mask_initial),
        initial_image=np.asarray(results[modes[0]].initial_image),
        continuous_mask=np.asarray(selected.continuous_mask),
        binarized_mask=np.asarray(binary_mask_float),
        initial_source_weights=np.asarray(source_weights),
        source_weights=np.asarray(selected.source_weights),
        source_sigmas=np.asarray(source_sigmas),
        source_sigma_bin_step=sigma_step.tolist(),
        **(
            {
                "vector_pupil": np.asarray(vector_pupil),
                "source_coherency": np.asarray(source_coherency),
            }
            if imaging_model == "vector" else {}
        ),
        final_aerial_image=np.asarray(selected.final_image),
        last_continuous_mask=np.asarray(reference.continuous_mask),
        last_source_weights=np.asarray(reference.source_weights),
        last_aerial_image=np.asarray(reference.final_image),
        binarized_aerial_image=np.asarray(binary_image),
        **mode_arrays,
    )

    histories = {name: result.history for name, result in results.items()}
    metadata = {
        "software": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "numpy": version("numpy"),
        },
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "imaging_model": imaging_model,
        "optics": {
            "wavelength_nm": wavelength_nm,
            "numerical_aperture": numerical_aperture,
            "pixel_pitch_nm_yx": [pitch_y, pitch_x],
            "pattern_pitch_nm": (
                config["pattern"]["period"] * pitch_x
                if not args.target_file else None
            ),
            "source_coordinate_system": "sigma = f_source * wavelength / NA",
            "image_space_refractive_index": (
                float(config["image_space_refractive_index"])
                if imaging_model == "vector" else None
            ),
            "vector_pupil_model": (
                "aplanatic_high_na" if imaging_model == "vector" else None
            ),
            "source_polarization": (
                "unpolarized_equal_x_y" if imaging_model == "vector" else None
            ),
        },
        "seed": config["seed"],
        "dtype": config["dtype"],
        "config": config,
        "target_source": args.pattern or str(Path(args.target_file).resolve()),
        "target_shape": list(shape),
        "periodic_supercell": True,
        "evaluation_region": "full 2D supercell",
        "independent_pattern_run": True,
        "histories": histories,
        "continuous_metrics": comparison,
        "binarization_threshold": binary_threshold,
        "binarized_metrics": binary_metrics,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with open(run_dir / "config.resolved.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    save_figure(
        run_dir / "summary.png", target, np.asarray(mask_initial),
        np.asarray(results[modes[0]].initial_image), selected,
        np.asarray(binary_mask_float), np.asarray(selected.source_weights),
        source_sigmas, comparison, results, config,
    )
    print(json.dumps({
        "output_dir": str(run_dir),
        "comparison": comparison,
        "binarization": binary_metrics,
    }, indent=2))
    return 0


def objectives_for(image, target, objective):
    if objective["mode"] == "aerial":
        from objectives import aerial_objective
        return aerial_objective(jnp.asarray(image), jnp.asarray(target))
    from objectives import printed_objective
    return printed_objective(
        jnp.asarray(image), jnp.asarray(target),
        objective["dose"], objective["threshold"], objective["beta"]
    )


if __name__ == "__main__":
    sys.exit(main())
