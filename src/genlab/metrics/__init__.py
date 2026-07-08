from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SUPPORTED_REFERENCE_METRICS = {"psnr", "ssim"}
UNSUPPORTED_METRIC_MESSAGES = {
    "fid": "FID requires an Inception feature backend and is not implemented in this build.",
    "is": "Inception Score requires an Inception classifier backend and is not implemented in this build.",
    "inception": "Inception Score requires an Inception classifier backend and is not implemented in this build.",
    "lpips": "LPIPS requires the optional lpips package and is not implemented in this build.",
}


def list_image_files(directory: Path) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        raise ValueError(f"Image directory does not exist: {directory}")
    if not directory.is_dir():
        raise ValueError(f"Image path is not a directory: {directory}")

    files = [
        path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise ValueError(f"No image files found in: {directory}")
    return files


def load_image_array(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def peak_signal_noise_ratio(sample: Image.Image | np.ndarray, reference: Image.Image | np.ndarray) -> float:
    sample_array = _as_float_array(sample)
    reference_array = _as_float_array(reference)
    _require_same_shape(sample_array, reference_array)
    mse = float(np.mean((sample_array - reference_array) ** 2))
    if mse == 0.0:
        return float("inf")
    return 20.0 * math.log10(1.0 / math.sqrt(mse))


def structural_similarity(sample: Image.Image | np.ndarray, reference: Image.Image | np.ndarray) -> float:
    sample_array = _as_float_array(sample)
    reference_array = _as_float_array(reference)
    _require_same_shape(sample_array, reference_array)

    channels = sample_array.shape[2] if sample_array.ndim == 3 else 1
    scores = []
    for channel in range(channels):
        x = sample_array[..., channel] if sample_array.ndim == 3 else sample_array
        y = reference_array[..., channel] if reference_array.ndim == 3 else reference_array
        scores.append(_ssim_single_channel(x, y))
    return float(np.mean(scores))


def evaluate_image_directories(
    samples_dir: Path,
    reference_dir: Path | None,
    metrics: list[str],
) -> dict[str, float]:
    metric_names = normalize_metric_names(metrics)
    _validate_metrics(metric_names)
    if reference_dir is None:
        raise ValueError("Reference directory is required for metrics: psnr, ssim")

    sample_files = list_image_files(Path(samples_dir))
    reference_files = _match_reference_files(sample_files, Path(reference_dir))
    values: dict[str, list[float]] = {name: [] for name in metric_names}

    for sample_path, reference_path in zip(sample_files, reference_files, strict=True):
        sample = load_image_array(sample_path)
        reference = load_image_array(reference_path)
        if "psnr" in values:
            values["psnr"].append(peak_signal_noise_ratio(sample, reference))
        if "ssim" in values:
            values["ssim"].append(structural_similarity(sample, reference))

    return {name: _mean_metric(metric_values) for name, metric_values in values.items()}


def normalize_metric_names(metrics: list[str] | str) -> list[str]:
    if isinstance(metrics, str):
        raw_names = metrics.split(",")
    else:
        raw_names = metrics
    names = [name.strip().lower() for name in raw_names if name.strip()]
    if not names:
        raise ValueError("At least one metric must be requested.")
    return names


def count_images(directory: Path) -> int:
    return len(list_image_files(Path(directory)))


def _as_float_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
    else:
        array = np.asarray(image, dtype=np.float64)
        if array.size and array.max() > 1.0:
            array = array / 255.0
    if array.ndim == 2:
        array = array[..., None]
    return array


def _require_same_shape(sample: np.ndarray, reference: np.ndarray) -> None:
    if sample.shape != reference.shape:
        raise ValueError(
            f"Image shapes do not match: sample {sample.shape}, reference {reference.shape}"
        )


def _ssim_single_channel(sample: np.ndarray, reference: np.ndarray) -> float:
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = float(np.mean(sample))
    mu_y = float(np.mean(reference))
    sigma_x = float(np.mean((sample - mu_x) ** 2))
    sigma_y = float(np.mean((reference - mu_y) ** 2))
    sigma_xy = float(np.mean((sample - mu_x) * (reference - mu_y)))
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    if denominator == 0.0:
        return 1.0 if np.array_equal(sample, reference) else 0.0
    return max(-1.0, min(1.0, numerator / denominator))


def _validate_metrics(metrics: list[str]) -> None:
    unsupported = [name for name in metrics if name not in SUPPORTED_REFERENCE_METRICS]
    if unsupported:
        details = [
            UNSUPPORTED_METRIC_MESSAGES.get(name, f"Unsupported metric: {name}")
            for name in unsupported
        ]
        raise ValueError("; ".join(details))


def _match_reference_files(sample_files: list[Path], reference_dir: Path) -> list[Path]:
    reference_files = {path.name: path for path in list_image_files(reference_dir)}
    missing = [path.name for path in sample_files if path.name not in reference_files]
    if missing:
        missing_text = ", ".join(missing[:5])
        raise ValueError(f"Reference directory is missing matching files: {missing_text}")
    return [reference_files[path.name] for path in sample_files]


def _mean_metric(values: list[float]) -> float:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return float("inf")
    return float(np.mean(finite_values))


__all__ = [
    "count_images",
    "evaluate_image_directories",
    "list_image_files",
    "normalize_metric_names",
    "peak_signal_noise_ratio",
    "structural_similarity",
]
