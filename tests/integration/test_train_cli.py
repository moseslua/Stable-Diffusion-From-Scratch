import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.integration
def test_train_cli_runs_tiny_toy2d_smoke(tmp_path: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/train.py",
            "model=ae",
            "dataset=toy2d",
            "model.architecture=mlp",
            "trainer=smoke",
            "trainer.max_steps=2",
            "runtime.device=cpu",
            f"hydra.run.dir={tmp_path}",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / "config.yaml").exists()
    assert (tmp_path / "train.log").exists()
    assert (tmp_path / "metrics.jsonl").exists()
    assert (tmp_path / "checkpoints" / "last.pt").exists()
    assert (tmp_path / "checkpoints" / "best.pt").exists()
