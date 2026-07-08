#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from genlab.metrics import count_images, evaluate_image_directories, normalize_metric_names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate generated image samples")
    parser.add_argument("--samples", required=True, type=Path, help="Directory of generated images")
    parser.add_argument("--metrics", required=True, help="Comma-separated metrics, e.g. psnr,ssim")
    parser.add_argument("--reference", type=Path, default=None, help="Directory of reference images")
    parser.add_argument("--output", required=True, type=Path, help="Path to write metrics JSON")
    return parser


def evaluate(args: argparse.Namespace) -> dict:
    metric_names = normalize_metric_names(args.metrics)
    values = evaluate_image_directories(args.samples, args.reference, metric_names)
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "samples_dir": str(args.samples),
        "reference_dir": str(args.reference) if args.reference is not None else None,
        "num_samples": count_images(args.samples),
        "metrics": values,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = evaluate(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    except Exception as exc:
        print(f"evaluate.py: error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote metrics to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
