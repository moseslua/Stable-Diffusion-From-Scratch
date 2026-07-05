"""UNet backbone for diffusion models."""

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genlab.registries import MODEL_REGISTRY


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: Tensor) -> Tensor:
        """Generate sinusoidal embeddings.

        Args:
            time: Timesteps [B]

        Returns:
            Embeddings [B, dim]
        """
        device = time.device
        half_dim = self.dim // 2
        embedding_scale = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embedding_scale)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class TimestepEmbedding(nn.Module):
    """Convert timestep to embedding."""

    def __init__(self, time_embed_dim: int, hidden_dim: int):
        super().__init__()
        self.time_embed = SinusoidalPositionEmbeddings(time_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        """Embed timesteps.

        Args:
            t: Timesteps [B]

        Returns:
            Time embeddings [B, hidden_dim]
        """
        t_emb = self.time_embed(t)
        return cast(Tensor, self.mlp(t_emb))


class ResBlock(nn.Module):
    """Residual block with time conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        dropout: float = 0.1,
        num_groups: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        self.time_emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, out_channels),
        )

        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # Residual connection
        if in_channels != out_channels:
            self.residual_conv: nn.Module = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x: Tensor, time_emb: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Input [B, in_channels, H, W]
            time_emb: Time embedding [B, time_embed_dim]

        Returns:
            Output [B, out_channels, H, W]
        """
        residue = x

        # First conv
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Add time embedding
        time_emb = self.time_emb_proj(time_emb)[:, :, None, None]
        h = h + time_emb

        # Second conv
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        # Residual
        return cast(Tensor, h + self.residual_conv(residue))


class AttentionBlock(nn.Module):
    """Self-attention block."""

    def __init__(self, channels: int, num_groups: int = 32):
        super().__init__()
        self.channels = channels

        self.norm = nn.GroupNorm(num_groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Apply self-attention.

        Args:
            x: Input [B, C, H, W]

        Returns:
            Output [B, C, H, W]
        """
        B, C, H, W = x.shape
        residue = x

        x = self.norm(x)
        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # Reshape for attention
        q = q.view(B, C, H * W).transpose(1, 2)  # [B, HW, C]
        k = k.view(B, C, H * W)  # [B, C, HW]
        v = v.view(B, C, H * W).transpose(1, 2)  # [B, HW, C]

        # Attention
        scale = 1.0 / math.sqrt(C)
        attn = torch.bmm(q, k) * scale  # [B, HW, HW]
        attn = F.softmax(attn, dim=-1)

        # Apply attention to values
        h = torch.bmm(attn, v)  # [B, HW, C]
        h = h.transpose(1, 2).view(B, C, H, W)

        # Project and residual
        h = self.proj(h)
        return cast(Tensor, h + residue)


class DownBlock(nn.Module):
    """Downsampling block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        num_res_blocks: int = 2,
        dropout: float = 0.1,
        use_attention: bool = False,
        num_groups: int = 32,
    ):
        super().__init__()
        self.res_blocks = nn.ModuleList(
            [
                ResBlock(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    time_embed_dim,
                    dropout,
                    num_groups,
                )
                for i in range(num_res_blocks)
            ]
        )

        if use_attention:
            self.attn_blocks: nn.ModuleList | None = nn.ModuleList(
                [AttentionBlock(out_channels, num_groups) for _ in range(num_res_blocks)]
            )
        else:
            self.attn_blocks = None

        self.downsample = nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x: Tensor, time_emb: Tensor) -> tuple[Tensor, list[Tensor]]:
        """Forward pass with skip connections.

        Args:
            x: Input [B, in_channels, H, W]
            time_emb: Time embedding [B, time_embed_dim]

        Returns:
            Downsampled output [B, out_channels, H/2, W/2]
            Skip connections list
        """
        skips = []

        for i, res_block in enumerate(self.res_blocks):
            x = res_block(x, time_emb)
            if self.attn_blocks is not None:
                x = self.attn_blocks[i](x)
            skips.append(x)

        x = self.downsample(x)
        return x, skips


class UpBlock(nn.Module):
    """Upsampling block."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        time_embed_dim: int,
        num_res_blocks: int = 2,
        dropout: float = 0.1,
        use_attention: bool = False,
        num_groups: int = 32,
    ):
        super().__init__()
        self.res_blocks = nn.ModuleList(
            [
                ResBlock(
                    out_channels + skip_channels,
                    out_channels,
                    time_embed_dim,
                    dropout,
                    num_groups,
                )
                for i in range(num_res_blocks)
            ]
        )

        if use_attention:
            self.attn_blocks: nn.ModuleList | None = nn.ModuleList(
                [AttentionBlock(out_channels, num_groups) for _ in range(num_res_blocks)]
            )
        else:
            self.attn_blocks = None

        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1)

    def forward(self, x: Tensor, skips: list[Tensor], time_emb: Tensor) -> Tensor:
        """Forward pass with skip connections.

        Args:
            x: Input [B, in_channels, H, W]
            skips: Skip connections from encoder
            time_emb: Time embedding [B, time_embed_dim]

        Returns:
            Upsampled output [B, out_channels, H*2, W*2]
        """
        x = self.upsample(x)

        for i, res_block in enumerate(self.res_blocks):
            if i < len(skips):
                skip = skips[-(i + 1)]
                if x.shape[-2:] != skip.shape[-2:]:
                    x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
                x = torch.cat([x, skip], dim=1)

            x = res_block(x, time_emb)
            if self.attn_blocks is not None:
                x = self.attn_blocks[i](x)

        return x


@MODEL_REGISTRY.register("unet")
class UNet(nn.Module):
    """UNet backbone for diffusion models."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_mults: list[int] | None = None,
        num_res_blocks: int = 2,
        attention_resolutions: list[int] | None = None,
        image_size: int = 32,
        dropout: float = 0.1,
        time_embed_dim: int = 512,
        num_groups: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.image_size = image_size
        channel_mults = channel_mults or [1, 2, 2, 4]
        attention_resolutions = attention_resolutions or [16]

        # Time embedding
        self.time_embed = TimestepEmbedding(base_channels, time_embed_dim)

        # Input conv
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Calculate channels for each resolution
        channels = [base_channels * mult for mult in channel_mults]

        # Down path
        self.down_blocks = nn.ModuleList()
        in_ch = base_channels
        for i, out_ch in enumerate(channels):
            resolution = image_size // (2**i)
            use_attn = resolution in attention_resolutions

            self.down_blocks.append(
                DownBlock(
                    in_ch,
                    out_ch,
                    time_embed_dim,
                    num_res_blocks,
                    dropout,
                    use_attn,
                    num_groups,
                )
            )
            in_ch = out_ch

        # Middle
        self.mid_block1 = ResBlock(in_ch, in_ch, time_embed_dim, dropout, num_groups)
        self.mid_attn = AttentionBlock(in_ch, num_groups)
        self.mid_block2 = ResBlock(in_ch, in_ch, time_embed_dim, dropout, num_groups)

        # Up path
        self.up_blocks = nn.ModuleList()
        up_in_ch = in_ch
        for i, skip_ch in enumerate(reversed(channels)):
            resolution = image_size // (2 ** (len(channels) - i - 1))
            use_attn = resolution in attention_resolutions

            self.up_blocks.append(
                UpBlock(
                    up_in_ch,
                    skip_ch,
                    skip_ch,
                    time_embed_dim,
                    num_res_blocks,
                    dropout,
                    use_attn,
                    num_groups,
                )
            )
            up_in_ch = skip_ch

        # Output
        self.output_norm = nn.GroupNorm(num_groups, base_channels)
        self.output_conv = nn.Conv2d(base_channels, out_channels, 3, padding=1)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        """Forward pass.

        Args:
            x: Noisy images [B, in_channels, H, W]
            t: Timesteps [B]

        Returns:
            Predicted noise/x0/v [B, out_channels, H, W]

        Raises:
            ValueError: If input dimensions are incompatible
        """
        B, C, H, W = x.shape

        # Validate input channels
        if C != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {C}. "
                f"Check your model config: in_channels={self.in_channels}"
            )

        # Validate spatial dimensions
        if H != W:
            raise ValueError(
                f"Image must be square, got {H}x{W}. UNet requires square input images."
            )

        min_size = 2 ** max(len(self.down_blocks) - 1, 0)
        if H < min_size:
            raise ValueError(
                f"Image size {H}x{H} is too small for {len(self.down_blocks)} "
                f"downsampling blocks. Minimum supported size is {min_size}."
            )

        # Validate timestep batch size
        if t.shape[0] != B:
            raise ValueError(f"Timestep batch size {t.shape[0]} doesn't match image batch size {B}")

        # Time embedding
        time_emb = self.time_embed(t)

        # Input
        h = self.input_conv(x)

        # Down path
        all_skips = []
        for down_block in self.down_blocks:
            h, skips = down_block(h, time_emb)
            all_skips.extend(skips)

        # Middle
        h = self.mid_block1(h, time_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, time_emb)

        # Up path
        for up_block in self.up_blocks:
            typed_up_block = cast(UpBlock, up_block)
            block_skips = all_skips[-len(typed_up_block.res_blocks) :]
            all_skips = all_skips[: -len(typed_up_block.res_blocks)]
            h = typed_up_block(h, block_skips, time_emb)

        # Output
        h = self.output_norm(h)
        h = F.silu(h)
        h = self.output_conv(h)

        return cast(Tensor, h)
