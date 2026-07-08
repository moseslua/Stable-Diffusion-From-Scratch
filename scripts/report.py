#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from genlab.reporting import write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a Markdown report from metrics JSON")
    parser.add_argument("--metrics", required=True, type=Path, help="Metrics JSON from evaluate.py")
    parser.add_argument("--output", required=True, type=Path, help="Path to write Markdown report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        write_report(args.metrics, args.output)
    except Exception as exc:
        print(f"report.py: error: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
