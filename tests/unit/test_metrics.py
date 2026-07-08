from pathlib import Path

from PIL import Image

from genlab.metrics import (
    evaluate_image_directories,
    peak_signal_noise_ratio,
    structural_similarity,
)


def _write_gray(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (8, 8), color=value).save(path)


def test_psnr_and_ssim_identical_images_are_perfect():
    image = Image.new("L", (8, 8), color=128)

    assert peak_signal_noise_ratio(image, image) == float("inf")
    assert structural_similarity(image, image) == 1.0


def test_evaluate_image_directories_matches_by_filename(tmp_path: Path):
    samples = tmp_path / "samples"
    reference = tmp_path / "reference"
    _write_gray(samples / "a.png", 120)
    _write_gray(reference / "a.png", 120)
    _write_gray(samples / "b.png", 80)
    _write_gray(reference / "b.png", 88)

    metrics = evaluate_image_directories(samples, reference, ["psnr", "ssim"])

    assert set(metrics) == {"psnr", "ssim"}
    assert metrics["psnr"] > 25
    assert 0.95 < metrics["ssim"] <= 1.0
