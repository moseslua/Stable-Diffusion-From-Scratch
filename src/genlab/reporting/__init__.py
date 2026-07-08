from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def load_metrics(path: Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Metrics file must contain a JSON object: {path}")
    if "metrics" not in data or not isinstance(data["metrics"], dict):
        raise ValueError(f"Metrics file must contain a metrics object: {path}")
    return data


def render_experiment_report(metrics_payload: dict[str, Any]) -> str:
    metrics = metrics_payload["metrics"]
    lines = [
        "# Experiment Summary",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Samples: {metrics_payload.get('samples_dir', 'unknown')}",
        f"- Reference: {metrics_payload.get('reference_dir', 'not provided')}",
        f"- Image count: {metrics_payload.get('num_samples', 'unknown')}",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for name in sorted(metrics):
        lines.append(f"| {name} | {_format_metric(metrics[name])} |")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "PSNR and SSIM compare generated samples to reference images matched by filename.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_report(metrics_path: Path, output_path: Path) -> str:
    report = render_experiment_report(load_metrics(metrics_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report)
    return report


def _format_metric(value: Any) -> str:
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isinf(value):
            return "inf"
        return f"{float(value):.6g}"
    return str(value)


__all__ = ["load_metrics", "render_experiment_report", "write_report"]
