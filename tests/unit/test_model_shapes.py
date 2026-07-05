import pytest
import torch

from genlab.models import DDPM, ConditionalVAE, UNet
from genlab.models.autoencoder import Autoencoder
from genlab.models.vae import VAE


def test_conditional_vae_conv_forward_and_sample():
    model = ConditionalVAE(
        architecture="conv",
        in_channels=1,
        base_channels=8,
        latent_dim=6,
        num_layers=2,
        image_size=28,
        num_classes=10,
        class_embed_dim=4,
    )
    batch = {"image": torch.randn(2, 1, 28, 28), "label": torch.tensor([1, 2])}

    output = model(batch)
    samples = model.sample(2, labels=torch.tensor([1, 2]))

    assert output["reconstruction"].shape == (2, 1, 28, 28)
    assert samples.shape == (2, 1, 28, 28)


def test_conditional_vae_requires_labels():
    model = ConditionalVAE(architecture="mlp", latent_dim=2, class_embed_dim=4)

    with pytest.raises(ValueError, match="requires a 'label' tensor"):
        model({"data": torch.randn(2, 2)})


def test_conv_samples_use_configured_latent_geometry():
    ae = Autoencoder(
        architecture="conv",
        in_channels=1,
        base_channels=8,
        latent_channels=5,
        num_layers=2,
        image_size=28,
    )
    vae = VAE(
        architecture="conv",
        in_channels=1,
        base_channels=8,
        latent_dim=5,
        num_layers=2,
        image_size=28,
    )

    ae_latent = ae.encode(torch.randn(1, 1, 28, 28))
    vae_mu, _ = vae.encode(torch.randn(1, 1, 28, 28))

    assert ae_latent.shape[-2:] == (7, 7)
    assert vae_mu.shape[-2:] == (7, 7)
    assert ae.sample(2).shape == (2, 1, 28, 28)
    assert vae.sample(2).shape == (2, 1, 28, 28)


def test_ddpm_default_depth_supports_mnist_sized_images():
    model = DDPM(
        in_channels=1,
        out_channels=1,
        base_channels=32,
        channel_mults=[1, 2, 2, 4],
        num_res_blocks=1,
        attention_resolutions=[],
        image_size=28,
    )
    output = model({"image": torch.randn(2, 1, 28, 28)})

    assert output["model_output"].shape == (2, 1, 28, 28)


def test_unet_rejects_channel_mismatch():
    model = UNet(in_channels=1, out_channels=1, base_channels=32, channel_mults=[1, 2])

    with pytest.raises(ValueError, match="Expected 1 input channels"):
        model(torch.randn(2, 3, 28, 28), torch.zeros(2, dtype=torch.long))


def test_unet_rejects_timestep_batch_mismatch():
    model = UNet(in_channels=1, out_channels=1, base_channels=32, channel_mults=[1, 2])

    with pytest.raises(ValueError, match="Timestep batch size"):
        model(torch.randn(2, 1, 28, 28), torch.zeros(1, dtype=torch.long))
