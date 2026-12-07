import numpy as np


def line_space(shape=(32, 32), period=8, width=4, orientation="x"):
    ny, nx = shape
    y, x = np.mgrid[:ny, :nx]
    if orientation == "x":
        target = ((x % period) < width).astype(np.float32)
    elif orientation == "y":
        target = ((y % period) < width).astype(np.float32)
    else:
        raise ValueError("orientation must be 'x' or 'y'")
    return target


def isolated_line(shape=(32, 32), line_width=3, orientation="x", position=None):
    target = np.zeros(shape, dtype=np.float32)
    ny, nx = shape
    if position is None:
        position = (ny // 2, nx // 2)
    cy, cx = position
    if orientation == "x":
        target[:, cx - line_width // 2: cx + (line_width + 1) // 2] = 1
    elif orientation == "y":
        target[cy - line_width // 2: cy + (line_width + 1) // 2, :] = 1
    else:
        raise ValueError("orientation must be 'x' or 'y'")
    return target


def contact_array(shape=(32, 32), spacing=8, radius=2):
    ny, nx = shape
    target = np.zeros(shape, dtype=np.float32)
    cy = np.arange(spacing // 2, ny, spacing)
    cx = np.arange(spacing // 2, nx, spacing)
    y, x = np.mgrid[:ny, :nx]
    for yy in cy:
        for xx in cx:
            target = np.where((y - yy) ** 2 + (x - xx) ** 2 <= radius ** 2,
                              1.0, target)
    return target


def corner_pattern(shape=(32, 32), arm_width=5):
    ny, nx = shape
    cy, cx = ny // 2, nx // 2
    target = np.zeros(shape, dtype=np.float32)
    target[cy - arm_width // 2: cy + (arm_width + 1) // 2, cx:] = 1
    target[cy:, cx - arm_width // 2: cx + (arm_width + 1) // 2] = 1
    return target


def built_in_pattern(name, shape=(32, 32), feature=4, period=8, **kwargs):
    if name in ("line-space", "line_space", "lines"):
        return line_space(shape, period=period, width=feature,
                          orientation=kwargs.get("orientation", "x"))
    if name in ("isolated-line", "isolated_line"):
        return isolated_line(shape, line_width=feature,
                             orientation=kwargs.get("orientation", "x"))
    if name in ("contacts", "contact-array", "contact_array"):
        return contact_array(shape, spacing=period, radius=feature)
    if name in ("corner", "line-end", "line_end"):
        return corner_pattern(shape, arm_width=feature)
    raise ValueError("unknown built-in pattern: " + name)


def load_target(path, threshold=0.5):
    import os
    path = os.path.abspath(path)
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".npy":
        target = np.load(path, allow_pickle=False)
    elif suffix in (".png", ".bmp", ".tif", ".tiff"):
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Pillow is required to load image targets") from exc
        image = Image.open(path)
        if image.mode not in ("1", "L", "I", "F"):
            image = image.convert("L")
        target = np.asarray(image, dtype=np.float32)
    else:
        raise ValueError("unsupported target format: " + suffix)
    if target.ndim == 3:
        raise ValueError("RGB/alpha targets are ambiguous; provide a grayscale image")
    if target.size == 0:
        raise ValueError("target array is empty")
    if not np.issubdtype(target.dtype, np.number):
        raise ValueError("target must contain numeric values")
    finite = np.isfinite(target)
    if not finite.all():
        raise ValueError("target contains NaN or infinite values")
    lo, hi = float(target.min()), float(target.max())
    if lo < 0 or hi > 1:
        if hi > lo:
            target = (target - lo) / (hi - lo)
        else:
            raise ValueError("target has no finite value range")
    target = (target >= threshold).astype(np.float32)
    return target
