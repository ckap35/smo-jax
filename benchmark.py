import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path


def _arguments():
    parser = argparse.ArgumentParser(
        description="Compare the fixed-step SMO kernel on CPU and GPU."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--backends", nargs="+", choices=("cpu", "gpu"),
                        default=("cpu", "gpu"))
    parser.add_argument("--output", default="benchmark-results.json")
    parser.add_argument("--_worker-backend", choices=("cpu", "gpu"),
                        help=argparse.SUPPRESS)
    return parser.parse_args()


def _make_kernel(steps, pixel_pitch_nm, wavelength_nm, numerical_aperture,
                 dose, threshold, beta, mask_lr, source_lr):
    import jax
    import jax.numpy as jnp

    from imaging import partially_coherent_intensity_2d
    from objectives import printed_objective
    from optimization import _adam_update

    def loss(mask, source_logits, target, pupil, source_sigmas):
        image = partially_coherent_intensity_2d(
            jnp.clip(mask, 0.0, 1.0), pupil, source_sigmas,
            jax.nn.softmax(source_logits), pixel_pitch_nm,
            wavelength_nm, numerical_aperture,
        )
        return printed_objective(image, target, dose, threshold, beta)

    value_and_grad = jax.value_and_grad(loss, argnums=(0, 1))

    def run(mask, source_logits, target, pupil, source_sigmas):
        zero_mask = jnp.zeros_like(mask)
        zero_source = jnp.zeros_like(source_logits)
        state = (mask, source_logits, zero_mask, zero_mask,
                 zero_source, zero_source)

        def update(state, iteration):
            mask, source_logits, mask_m, mask_v, source_m, source_v = state
            _, (mask_grad, source_grad) = value_and_grad(
                mask, source_logits, target, pupil, source_sigmas
            )
            mask, mask_m, mask_v = _adam_update(
                mask, mask_grad, mask_m, mask_v, iteration, mask_lr
            )
            mask = jnp.clip(mask, 0.0, 1.0)
            source_logits, source_m, source_v = _adam_update(
                source_logits, source_grad, source_m, source_v,
                iteration, source_lr,
            )
            next_state = (
                mask, source_logits, mask_m, mask_v, source_m, source_v
            )
            return next_state, None

        state, _ = jax.lax.scan(
            update, state, jnp.arange(1, steps + 1, dtype=jnp.int32)
        )
        mask, source_logits = state[:2]
        final_loss = loss(mask, source_logits, target, pupil, source_sigmas)
        return mask, source_logits, final_loss

    return run


def _run_backend(backend, sizes, steps, repeats):
    import jax
    import jax.numpy as jnp

    from cli import default_source_support
    from imaging import circular_pupil_from_na
    from patterns import built_in_pattern

    actual_backend = jax.default_backend()
    if actual_backend != backend:
        raise RuntimeError(
            f"requested {backend} but JAX selected {actual_backend}"
        )
    cpu_info = Path("/proc/cpuinfo")
    processor = platform.processor() or platform.machine()
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                processor = line.split(":", 1)[1].strip()
                break

    pixel_pitch_nm = 10.0
    wavelength_nm = 193.0
    numerical_aperture = 1.35
    dose, threshold, beta = 1.0, 0.2, 12.0
    mask_lr, source_lr = 0.03, 0.03
    rows = []

    for size in sizes:
        shape = (size, size)
        target = jnp.asarray(
            built_in_pattern("line-space", shape=shape, feature=4, period=8),
            dtype=jnp.float32,
        )
        mask = target
        pupil = circular_pupil_from_na(
            shape, pixel_pitch_nm, wavelength_nm, numerical_aperture
        )
        source_sigmas = jnp.asarray(
            default_source_support(
                shape, pixel_pitch_nm, wavelength_nm, numerical_aperture
            ),
            dtype=jnp.float32,
        )
        source_logits = jnp.zeros((source_sigmas.shape[0],), dtype=jnp.float32)
        kernel = jax.jit(_make_kernel(
            steps, pixel_pitch_nm, wavelength_nm, numerical_aperture,
            dose, threshold, beta, mask_lr, source_lr,
        ))

        start = time.perf_counter()
        compiled = kernel.lower(
            mask, source_logits, target, pupil, source_sigmas
        ).compile()
        compile_seconds = time.perf_counter() - start

        start = time.perf_counter()
        output = compiled(mask, source_logits, target, pupil, source_sigmas)
        jax.tree_util.tree_map(lambda value: value.block_until_ready(), output)
        warmup_seconds = time.perf_counter() - start

        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            output = compiled(mask, source_logits, target, pupil, source_sigmas)
            jax.tree_util.tree_map(
                lambda value: value.block_until_ready(), output
            )
            timings.append(time.perf_counter() - start)

        rows.append({
            "grid": [size, size],
            "source_count": int(source_sigmas.shape[0]),
            "steps": steps,
            "compile_seconds": compile_seconds,
            "warmup_seconds": warmup_seconds,
            "steady_median_seconds": statistics.median(timings),
            "steady_min_seconds": min(timings),
            "steady_max_seconds": max(timings),
            "final_loss": float(output[2]),
        })

    return {
        "backend": actual_backend,
        "device": [str(device) for device in jax.devices()],
        "python": platform.python_version(),
        "jax": jax.__version__,
        "numpy": version("numpy"),
        "processor": processor,
        "device_kind": [device.device_kind for device in jax.devices()],
        "runs": rows,
    }


def _run_subprocess(backend, sizes, steps, repeats):
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--_worker-backend", backend,
        "--sizes", *(str(size) for size in sizes),
        "--steps", str(steps),
        "--repeats", str(repeats),
    ]
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cuda" if backend == "gpu" else "cpu"
    result = subprocess.run(
        command, check=False, capture_output=True, text=True, env=environment
    )
    if result.stderr:
        sys.stderr.write(result.stderr)
    if result.returncode:
        raise RuntimeError(
            f"{backend} benchmark process failed with exit code "
            f"{result.returncode}:\n{result.stdout}{result.stderr}"
        )
    return json.loads(result.stdout)


def main():
    args = _arguments()
    if not args.sizes or any(size <= 0 for size in args.sizes):
        raise SystemExit("--sizes must contain positive integers")
    if args.steps <= 0 or args.repeats <= 0:
        raise SystemExit("--steps and --repeats must be positive")

    if args._worker_backend:
        print(json.dumps(_run_backend(
            args._worker_backend, args.sizes, args.steps, args.repeats
        )))
        return

    backends = {
        backend: _run_subprocess(backend, args.sizes, args.steps, args.repeats)
        for backend in args.backends
    }
    results = {
        "workload": (
            "JIT-compiled fixed-step joint SMO kernel; line-space target, "
            "printed-pattern objective, simultaneous Adam updates"
        ),
        "settings": {
            "sizes": args.sizes,
            "steps": args.steps,
            "repeats": args.repeats,
            "pixel_pitch_nm": 10.0,
            "wavelength_nm": 193.0,
            "numerical_aperture": 1.35,
        },
        "backends": backends,
    }
    output_path = Path(args.output)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved timings to {output_path}")
    print("grid  sources  CPU median (s)  GPU median (s)  CPU/GPU")
    cpu_runs = {
        tuple(row["grid"]): row
        for row in backends.get("cpu", {}).get("runs", [])
    }
    gpu_runs = {
        tuple(row["grid"]): row
        for row in backends.get("gpu", {}).get("runs", [])
    }
    for size in args.sizes:
        key = (size, size)
        cpu = cpu_runs.get(key)
        gpu = gpu_runs.get(key)
        sources = (cpu or gpu)["source_count"]
        cpu_time = cpu["steady_median_seconds"] if cpu else None
        gpu_time = gpu["steady_median_seconds"] if gpu else None
        speedup = cpu_time / gpu_time if cpu_time is not None and gpu_time else None
        print(
            f"{size:>4}  {sources:>7}  "
            f"{cpu_time if cpu_time is not None else '-':>14}  "
            f"{gpu_time if gpu_time is not None else '-':>14}  "
            f"{speedup if speedup is not None else '-':>7}"
        )


if __name__ == "__main__":
    main()
