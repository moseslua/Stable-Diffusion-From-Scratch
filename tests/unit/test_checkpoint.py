from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from genlab.callbacks.checkpoint import CheckpointCallback
from genlab.trainers import BaseTrainer
from genlab.utils.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint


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


def test_checkpoint_callback_saves_best_metric(tmp_path: Path):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters())

    class Trainer:
        def __init__(self) -> None:
            self.output_dir = tmp_path
            self.callbacks: list[object] = []
            self.global_step = 4
            self.current_epoch = 0
            self.config = {"model": {"name": "linear"}}
            self.model = model
            self.optimizer = optimizer
            self.latest_metrics = {"train/loss": 0.25}

    trainer = Trainer()

    callback = CheckpointCallback(
        save_every_n_steps=1,
        save_last=False,
        save_best=True,
        mode="min",
    )

    callback.on_batch_end(trainer, batch={}, step=trainer.global_step)

    best_path = tmp_path / "checkpoints" / "best.pt"
    assert best_path.exists()
    assert read_checkpoint(best_path)["best_metric"] == 0.25


def test_trainer_auto_resume_loads_callback_last_checkpoint(tmp_path: Path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    checkpoint_path = tmp_path / "checkpoints" / "last.pt"
    save_checkpoint(checkpoint_path, model, optimizer, step=7, epoch=2)

    loader = DataLoader(TensorDataset(torch.randn(2, 2)), batch_size=1)
    target_model = torch.nn.Linear(2, 2)
    trainer = BaseTrainer(
        model=target_model,
        loss_fn=torch.nn.MSELoss(),
        optimizer=torch.optim.Adam(target_model.parameters()),
        train_dataloader=loader,
        device="cpu",
        resume="auto",
        output_dir=tmp_path,
    )

    assert trainer.global_step == 7
    assert trainer.current_epoch == 2


def test_trainer_auto_resume_restores_checkpoint_callback_best_metric(tmp_path: Path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    checkpoint_dir = tmp_path / "checkpoints"
    save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, step=7, epoch=2, best_metric=0.1)
    save_checkpoint(checkpoint_dir / "last.pt", model, optimizer, step=7, epoch=2, best_metric=0.1)

    loader = DataLoader(TensorDataset(torch.randn(2, 2)), batch_size=1)
    target_model = torch.nn.Linear(2, 2)
    callback = CheckpointCallback(save_every_n_steps=100, save_last=False, save_best=True)
    trainer = BaseTrainer(
        model=target_model,
        loss_fn=torch.nn.MSELoss(),
        optimizer=torch.optim.Adam(target_model.parameters()),
        train_dataloader=loader,
        device="cpu",
        resume="auto",
        output_dir=tmp_path,
        callbacks=[callback],
    )

    assert callback.best_metric == 0.1
    trainer.latest_metrics = {"train/loss": 0.9}
    callback.on_batch_end(trainer, batch={}, step=trainer.global_step)

    assert read_checkpoint(checkpoint_dir / "best.pt")["best_metric"] == 0.1


def test_trainer_auto_resume_allows_partial_callbacks(tmp_path: Path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    save_checkpoint(tmp_path / "checkpoints" / "last.pt", model, optimizer, step=7, epoch=2)

    class PartialCallback:
        def on_train_start(self, trainer) -> None:
            return None

    loader = DataLoader(TensorDataset(torch.randn(2, 2)), batch_size=1)
    target_model = torch.nn.Linear(2, 2)
    trainer = BaseTrainer(
        model=target_model,
        loss_fn=torch.nn.MSELoss(),
        optimizer=torch.optim.Adam(target_model.parameters()),
        train_dataloader=loader,
        device="cpu",
        resume="auto",
        output_dir=tmp_path,
        callbacks=[PartialCallback()],
    )

    assert trainer.global_step == 7
