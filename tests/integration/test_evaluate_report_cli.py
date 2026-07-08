import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    return env


def _write_gray(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (8, 8), color=value).save(path)


def test_evaluate_and_report_cli_on_tiny_image_dirs(tmp_path: Path):
    samples = tmp_path / "samples"
    reference = tmp_path / "reference"
    _write_gray(samples / "a.png", 128)
    _write_gray(reference / "a.png", 128)
    _write_gray(samples / "b.png", 64)
    _write_gray(reference / "b.png", 72)
    metrics_path = tmp_path / "metrics.json"
    report_path = tmp_path / "report.md"

    evaluate = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--samples",
            str(samples),
            "--metrics",
            "psnr,ssim",
            "--reference",
            str(reference),
            "--output",
            str(metrics_path),
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert evaluate.returncode == 0, evaluate.stderr
    metrics = json.loads(metrics_path.read_text())
    assert set(metrics["metrics"]) == {"psnr", "ssim"}
    assert metrics["num_samples"] == 2

    report = subprocess.run(
        [
            sys.executable,
            "scripts/report.py",
            "--metrics",
            str(metrics_path),
            "--output",
            str(report_path),
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert report.returncode == 0, report.stderr
    report_text = report_path.read_text()
    assert "Experiment Summary" in report_text
    assert "psnr" in report_text
    assert "ssim" in report_text


def test_evaluate_cli_bad_input_fails_without_traceback(tmp_path: Path):
    result = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate.py",
            "--samples",
            str(tmp_path / "does-not-exist"),
            "--metrics",
            "fid",
            "--output",
            str(tmp_path / "bad.json"),
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "does-not-exist" in result.stderr or "fid" in result.stderr.lower()
