"""Smoke tests for quick validation."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

from genlab.registries import DATASET_REGISTRY, LOSS_REGISTRY, MODEL_REGISTRY
from genlab.utils import set_seed


@pytest.mark.smoke
def test_config_loading():
    """Test that configs can be loaded."""
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="config",
            overrides=["trainer=smoke", "dataset=toy2d", "model=ae", "model.architecture=mlp"],
        )

    assert cfg.project.seed == 42
    assert cfg.loss.name == "auto"
    assert cfg.dataset.channels == 2


@pytest.mark.smoke
def test_dataset_instantiation():
    """Test that datasets can be instantiated."""
    set_seed(42)

    # Test toy2d
    toy2d_cls = DATASET_REGISTRY.get("toy2d")
    toy2d = toy2d_cls(n_samples=100, batch_size=32)
    toy2d.setup()

    train_loader = toy2d.train_dataloader()
    batch = next(iter(train_loader))

    assert len(batch) > 0


@pytest.mark.smoke
def test_model_forward_pass():
    """Test that models can perform forward pass."""
    set_seed(42)

    # Test autoencoder
    ae_cls = MODEL_REGISTRY.get("ae")
    ae = ae_cls(architecture="mlp", latent_dim=2)

    # Create dummy batch
    batch = {"data": torch.randn(8, 2)}

    output = ae(batch)

    assert "reconstruction" in output
    assert output["reconstruction"].shape == (8, 2)


@pytest.mark.smoke
def test_vae_forward_pass():
    """Test VAE forward pass."""
    set_seed(42)

    vae_cls = MODEL_REGISTRY.get("vae")
    vae = vae_cls(architecture="mlp", latent_dim=2)

    batch = {"data": torch.randn(8, 2)}
    output = vae(batch)

    assert "reconstruction" in output
    assert "mu" in output
    assert "logvar" in output
    assert "z" in output


@pytest.mark.smoke
def test_loss_computation():
    """Test loss functions."""
    set_seed(42)

    # Test reconstruction loss
    recon_loss_cls = LOSS_REGISTRY.get("reconstruction")
    loss_fn = recon_loss_cls()

    model_output = {"reconstruction": torch.randn(8, 2)}
    batch = {"data": torch.randn(8, 2)}

    loss_dict = loss_fn(model_output, batch, step=0)

    assert "loss" in loss_dict
    assert loss_dict["loss"].ndim == 0  # Scalar


@pytest.mark.smoke
def test_checkpoint_save_load():
    """Test checkpoint save and load."""
    from genlab.utils.checkpoint import load_checkpoint, save_checkpoint

    set_seed(42)

    model = torch.nn.Linear(10, 10)
    optimizer = torch.optim.Adam(model.parameters())

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "test.pt"

        # Save
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            step=100,
            epoch=5,
        )

        assert checkpoint_path.exists()

        # Load
        new_model = torch.nn.Linear(10, 10)
        new_optimizer = torch.optim.Adam(new_model.parameters())

        metadata = load_checkpoint(
            checkpoint_path,
            new_model,
            new_optimizer,
        )

        assert metadata["step"] == 100
        assert metadata["epoch"] == 5


@pytest.mark.smoke
def test_one_step_training():
    """Test one step of training."""
    set_seed(42)

    # Create simple model and data
    model = MODEL_REGISTRY.get("ae")(architecture="mlp", latent_dim=2)
    loss_fn = LOSS_REGISTRY.get("reconstruction")()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Create dummy batch
    batch = {"data": torch.randn(8, 2)}

    # Forward
    output = model(batch)
    loss_dict = loss_fn(output, batch, step=0)

    # Backward
    loss_dict["loss"].backward()
    optimizer.step()
    optimizer.zero_grad()

    # Should complete without error
    assert True


@pytest.mark.smoke
def test_conv_models_preserve_image_size():
    ae = MODEL_REGISTRY.get("ae")(
        architecture="conv",
        in_channels=1,
        base_channels=16,
        latent_channels=32,
        num_layers=3,
        image_size=28,
    )
    vae = MODEL_REGISTRY.get("vae")(
        architecture="conv",
        in_channels=1,
        base_channels=16,
        latent_dim=32,
        num_layers=3,
        image_size=28,
    )
    batch = {"image": torch.randn(2, 1, 28, 28)}

    assert ae(batch)["reconstruction"].shape == batch["image"].shape
    assert vae(batch)["reconstruction"].shape == batch["image"].shape


@pytest.mark.smoke
def test_ddpm_forward_preserves_image_size():
    model = MODEL_REGISTRY.get("ddpm")(
        in_channels=1,
        out_channels=1,
        base_channels=32,
        channel_mults=[1, 2],
        num_res_blocks=1,
        attention_resolutions=[],
        image_size=28,
    )
    batch = {"image": torch.randn(2, 1, 28, 28)}

    assert model(batch)["model_output"].shape == batch["image"].shape


@pytest.mark.smoke
def test_sample_script_writes_image_grid():
    from genlab.models import Autoencoder
    from genlab.utils.checkpoint import save_checkpoint

    config = {
        "model": {
            "name": "ae",
            "architecture": "conv",
            "in_channels": 1,
            "base_channels": 16,
            "latent_channels": 32,
            "num_layers": 3,
            "image_size": 28,
        },
        "dataset": {"channels": 1, "image_size": 28},
    }
    model = Autoencoder(
        name="ae",
        architecture="conv",
        in_channels=1,
        base_channels=16,
        latent_channels=32,
        num_layers=3,
        image_size=28,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        checkpoint_path = tmp_path / "model.pt"
        output_path = tmp_path / "samples.png"
        save_checkpoint(checkpoint_path, model, config=config)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
        result = subprocess.run(
            [
                sys.executable,
                "scripts/sample.py",
                "--checkpoint",
                str(checkpoint_path),
                "--num_samples",
                "2",
                "--output",
                str(output_path),
                "--device",
                "cpu",
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

        assert result.returncode == 0, result.stderr
        assert output_path.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "smoke"])
