from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from genlab.trainers import BaseTrainer
from genlab.utils.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_rejects_architecture_mismatch(tmp_path: Path):
    source_model = torch.nn.Linear(4, 3)
    target_model = torch.nn.Linear(4, 2)
    checkpoint_path = tmp_path / "model.pt"

    save_checkpoint(checkpoint_path, source_model)

    with pytest.raises(RuntimeError, match="state dict does not match module architecture"):
        load_checkpoint(checkpoint_path, target_model)


def test_checkpoint_rejects_config_mismatch(tmp_path: Path):
    model = torch.nn.Linear(2, 2)
    checkpoint_path = tmp_path / "model.pt"
    saved_config = {"model": {"name": "ddpm", "beta_schedule": "linear"}}
    live_config = {"model": {"name": "ddpm", "beta_schedule": "cosine"}}

    save_checkpoint(checkpoint_path, model, config=saved_config)

    with pytest.raises(ValueError, match="Checkpoint config does not match live config"):
        load_checkpoint(checkpoint_path, torch.nn.Linear(2, 2), expected_config=live_config)


def test_checkpoint_loads_metadata_with_weights_only(tmp_path: Path):
    model = torch.nn.Linear(2, 2)
    checkpoint_path = tmp_path / "model.pt"

    save_checkpoint(checkpoint_path, model, step=12, epoch=3, config={"model": {"name": "tiny"}})
    metadata = load_checkpoint(checkpoint_path, torch.nn.Linear(2, 2))

    assert metadata["step"] == 12
    assert metadata["epoch"] == 3
    assert metadata["config"] == {"model": {"name": "tiny"}}


def test_trainer_resume_rejects_mismatched_checkpoint_config(tmp_path: Path):
    model = torch.nn.Linear(2, 2)
    checkpoint_path = tmp_path / "model.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        config={"model": {"name": "linear", "latent_dim": 2}},
    )

    loader = DataLoader(TensorDataset(torch.randn(2, 2)), batch_size=1)

    target_model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="Checkpoint config does not match live config"):
        BaseTrainer(
            model=target_model,
            loss_fn=torch.nn.MSELoss(),
            optimizer=torch.optim.Adam(target_model.parameters()),
            train_dataloader=loader,
            device="cpu",
            resume=str(checkpoint_path),
            config={"model": {"name": "linear", "latent_dim": 4}},
        )
