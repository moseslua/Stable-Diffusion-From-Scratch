import subprocess
import sys
from pathlib import Path

import torch
import yaml
from omegaconf import OmegaConf

from genlab.trainers import BaseTrainer
from scripts.train import _callback_config


def _resolved_train_cfg(*overrides: str) -> dict:
    result = subprocess.run(
        [sys.executable, "scripts/train.py", "--cfg", "job", "--resolve", *overrides],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load(result.stdout)
    assert isinstance(config, dict)
    return config


def _run_train(output_dir: Path, *overrides: str) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/train.py",
            "dataset=toy2d",
            "trainer=smoke",
            "trainer.max_steps=1",
            "runtime.device=cpu",
            f"hydra.run.dir={output_dir}",
            *overrides,
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result


def _saved_config(output_dir: Path) -> dict:
    with (output_dir / "config.yaml").open() as handle:
        config = yaml.safe_load(handle)
    assert isinstance(config, dict)
    return config


def test_scheduler_group_overrides_ddpm_beta_schedule():
    config = _resolved_train_cfg(
        "model=ddpm",
        "dataset=toy2d",
        "scheduler=cosine",
        "scheduler.num_train_timesteps=8",
    )

    assert config["scheduler"]["name"] == "cosine"
    assert config["model"]["beta_schedule"] == "cosine"
    assert config["model"]["num_train_timesteps"] == 8


def test_runtime_precision_controls_trainer_mixed_precision(tmp_path: Path):
    result = _run_train(tmp_path, "model.architecture=mlp", "runtime.precision=fp32")

    assert result.returncode == 0, result.stderr
    config = _saved_config(tmp_path)
    assert config["runtime"]["precision"] == "fp32"
    assert config["trainer"]["precision"] == "fp32"
    assert config["trainer"]["mixed_precision"] is False


def test_runtime_precision_rejects_unknown_value(tmp_path: Path):
    result = _run_train(tmp_path, "runtime.precision=half-fast")

    assert result.returncode != 0
    assert "runtime.precision" in result.stderr


def test_trainer_normalizes_device_type_for_mixed_precision(tmp_path: Path):
    model = torch.nn.Linear(1, 1)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.randn(1, 1)))
    trainer = BaseTrainer(
        model=model,
        loss_fn=torch.nn.MSELoss(),
        optimizer=torch.optim.Adam(model.parameters()),
        train_dataloader=loader,
        device="cpu",
        mixed_precision=True,
        precision="bf16-mixed",
        output_dir=tmp_path,
        resume="false",
    )

    assert trainer.device_type == "cpu"


def test_checkpoint_interval_maps_to_callback_config():
    config = _resolved_train_cfg("trainer=smoke", "trainer.checkpoint_every_n_steps=7")

    assert _callback_config(OmegaConf.create(config), "checkpoint") == {"save_every_n_steps": 7}
