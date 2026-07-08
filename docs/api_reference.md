# API Reference

## Core Registries

### `genlab.registries`

Central registry system for dynamic component instantiation.

```python
from genlab.registries import MODEL_REGISTRY, DATASET_REGISTRY, LOSS_REGISTRY

# Register a component
@MODEL_REGISTRY.register("my_model")
class MyModel(nn.Module):
    ...

# Instantiate from registry
model = MODEL_REGISTRY.build("my_model", param1=value1)

# List available components
available = MODEL_REGISTRY.available()
```

**Available Registries:**
- `DATASET_REGISTRY` - Dataset modules
- `MODEL_REGISTRY` - Model architectures
- `LOSS_REGISTRY` - Loss functions
- `OPTIMIZER_REGISTRY` - Optimizers
- `SCHEDULER_REGISTRY` - Learning rate schedulers
- `SAMPLER_REGISTRY` - Generative samplers
- `TRAINER_REGISTRY` - Training loops
- `METRIC_REGISTRY` - Evaluation metrics
- `CALLBACK_REGISTRY` - Training callbacks
- `GENERATIVE_SCHEDULER_REGISTRY` - Noise schedules

---

## Data Module API

### `BaseDatasetModule`

Base class for all dataset modules.

```python
class BaseDatasetModule(ABC):
    def __init__(
        self,
        root: str = "data",
        batch_size: int = 128,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = True,
    ):
        ...
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Dataset name."""
        ...
    
    @property
    @abstractmethod
    def image_shape(self) -> Tuple[int, int, int]:
        """Image shape (C, H, W)."""
        ...
    
    @abstractmethod
    def setup(self, stage: Optional[str] = None) -> None:
        """Setup dataset."""
        ...
    
    def train_dataloader(self) -> DataLoader:
        """Return training dataloader."""
        ...
    
    def val_dataloader(self) -> DataLoader:
        """Return validation dataloader."""
        ...
    
    @abstractmethod
    def denormalize(self, x: Tensor) -> Tensor:
        """Denormalize for visualization."""
        ...
```

### MNIST Dataset

```python
from genlab.data import MNISTDataset

dataset = MNISTDataset(
    root="data/mnist",
    image_size=28,
    batch_size=128,
    num_workers=4,
    normalize_mean=(0.5,),
    normalize_std=(0.5,),
)
dataset.setup()
train_loader = dataset.train_dataloader()
```

**Parameters:**
- `root` (str): Data directory
- `image_size` (int): Image size (default: 28)
- `batch_size` (int): Batch size (default: 128)
- `num_workers` (int): DataLoader workers (default: 4)
- `normalize_mean` (Tuple[float]): Normalization mean
- `normalize_std` (Tuple[float]): Normalization std

**Properties:**
- `name`: "mnist"
- `image_shape`: (1, 28, 28)
- `num_classes`: 10

---

## Model API

### Autoencoder

```python
from genlab.models import Autoencoder

model = Autoencoder(
    architecture="conv",  # "mlp" or "conv"
    in_channels=1,
    base_channels=64,
    latent_channels=128,
    num_layers=3,
)

# Forward pass
output = model(batch)  # Returns dict with 'reconstruction', 'latent'

# Sample (not well-defined for vanilla AE)
samples = model.sample(num_samples=64, device="cuda")
```

**Parameters:**
- `architecture` (str): "mlp" for toy data, "conv" for images
- `in_channels` (int): Input channels
- `base_channels` (int): Base channel count
- `latent_channels` (int): Latent space channels
- `num_layers` (int): Number of layers

**Methods:**
- `encode(x)` → latent representation
- `decode(z)` → reconstruction
- `forward(batch)` → dict with 'reconstruction', 'latent'
- `sample(num_samples, device)` → generated samples

### VAE

```python
from genlab.models import VAE

model = VAE(
    architecture="conv",
    in_channels=1,
    latent_dim=128,
    base_channels=64,
    num_layers=3,
    beta=1.0,  # KL weight
)

# Forward pass
output = model(batch)
# Returns: {'reconstruction', 'mu', 'logvar', 'z'}

# Sample from prior p(z) = N(0, I)
samples = model.sample(num_samples=64, device="cuda")
```

**Parameters:**
- `architecture` (str): "mlp" or "conv"
- `in_channels` (int): Input channels
- `latent_dim` (int): Latent dimension
- `base_channels` (int): Base channels
- `num_layers` (int): Network depth
- `beta` (float): KL weight (1.0 = vanilla VAE, >1 = β-VAE)

**Methods:**
- `encode(x)` → (mu, logvar)
- `decode(z)` → reconstruction
- `forward(batch)` → dict with 'reconstruction', 'mu', 'logvar', 'z'
- `sample(num_samples, device)` → samples from prior

### DDPM

```python
from genlab.models import DDPM

model = DDPM(
    in_channels=3,
    out_channels=3,
    base_channels=128,
    channel_mults=[1, 2, 2, 4],
    num_res_blocks=2,
    attention_resolutions=[16],
    dropout=0.1,
    num_train_timesteps=1000,
    prediction_type="epsilon",  # "epsilon", "x0", or "v"
)

# Training forward pass
output = model(batch)
# Returns: {'model_output', 'target', 'pred_noise', 'pred_x0', 'x_t', 't', 'noise', 'x_0'}

# Sampling
samples = model.sample(
    num_samples=64,
    device="cuda",
    sampler_type="ddim",  # "ddpm" or "ddim"
    num_steps=50,
)
```

**Parameters:**
- `in_channels` (int): Input channels
- `out_channels` (int): Output channels
- `base_channels` (int): Base UNet channels
- `channel_mults` (List[int]): Channel multipliers per resolution
- `num_res_blocks` (int): ResBlocks per resolution
- `attention_resolutions` (List[int]): Resolutions with attention
- `dropout` (float): Dropout rate
- `num_train_timesteps` (int): Training timesteps
- `prediction_type` (str): "epsilon", "x0", or "v"

**Prediction Types:**
- `epsilon`: Predict noise (standard DDPM)
- `x0`: Predict clean image directly
- `v`: Predict velocity (interpolation)

---

## Metrics and Reporting API

### Image Directory Metrics

```python
from pathlib import Path

from genlab.metrics import evaluate_image_directories

metrics = evaluate_image_directories(
    Path("outputs/run/samples"),
    Path("data/reference_subset"),
    ["psnr", "ssim"],
)
```

Supported metrics in this version:
- `psnr`: Peak signal-to-noise ratio
- `ssim`: Structural similarity

FID, Inception Score, LPIPS, and precision/recall are roadmap metrics until their feature backends are implemented.

### Markdown Reports

```python
from pathlib import Path

from genlab.reporting import write_report

write_report(Path("outputs/run/metrics.json"), Path("outputs/run/report.md"))
```

The CLI equivalents are:

```bash
python scripts/evaluate.py \
    --samples outputs/run/samples \
    --reference data/reference_subset \
    --metrics psnr,ssim \
    --output outputs/run/metrics.json

python scripts/report.py \
    --metrics outputs/run/metrics.json \
    --output outputs/run/report.md
```

---

## Loss API

### Reconstruction Loss

```python
from genlab.losses import ReconstructionLoss

loss_fn = ReconstructionLoss(
    loss_type="mse",  # "mse", "bce", or "l1"
    reduction="mean",
)

loss_dict = loss_fn(model_output, batch, step=0)
# Returns: {'loss', 'reconstruction_loss', ...}
```

### ELBO Loss (VAE)

```python
from genlab.losses import ELBOLoss

loss_fn = ELBOLoss(
    beta=1.0,
    reconstruction_type="mse",
    kl_annealing=False,
    kl_anneal_steps=10000,
    free_bits=0.0,
)

loss_dict = loss_fn(model_output, batch, step=0)
# Returns: {'loss', 'reconstruction_loss', 'kl_loss', 'beta', 'elbo'}
```

**Parameters:**
- `beta` (float): KL weight
- `reconstruction_type` (str): "mse" or "bce"
- `kl_annealing` (bool): Linear KL annealing
- `kl_anneal_steps` (int): Annealing duration
- `free_bits` (float): Free bits threshold

### Diffusion Loss

```python
from genlab.losses import DiffusionLoss

loss_fn = DiffusionLoss(
    loss_type="mse",  # "mse", "l1", or "huber"
    reduction="mean",
)

loss_dict = loss_fn(model_output, batch, step=0)
# Returns: {'loss', 'diffusion_loss'}
```

---

## Scheduler API

### Noise Schedulers

```python
from genlab.schedulers import LinearSchedule, CosineSchedule

# Linear schedule
scheduler = LinearSchedule(
    num_train_timesteps=1000,
    beta_start=0.0001,
    beta_end=0.02,
)

# Cosine schedule (better SNR)
scheduler = CosineSchedule(
    num_train_timesteps=1000,
    s=0.008,
)

# Forward diffusion: q(x_t | x_0)
x_t = scheduler.q_sample(x_0, t, noise)

# Posterior: q(x_{t-1} | x_t, x_0)
mean, var, log_var = scheduler.q_posterior_mean_variance(x_0, x_t, t)
```

**Available Schedules:**
- `LinearSchedule`: Linear β growth
- `CosineSchedule`: Cosine α̅ decay (Nichol & Dhariwal 2021)
- `QuadraticSchedule`: Quadratic β growth
- `SigmoidSchedule`: Sigmoid β growth

---

## Sampler API

### DDPM Sampler

```python
from genlab.samplers import DDPMSampler

sampler = DDPMSampler(
    noise_scheduler=scheduler,
    num_steps=1000,
    eta=1.0,  # 1.0 = full stochastic, 0.0 = deterministic
    clip_sample=True,
)

samples = sampler.sample(
    model=model,
    x_T=torch.randn(64, 3, 32, 32),
    conditioning=None,
    show_progress=True,
)
```

### DDIM Sampler

```python
from genlab.samplers import DDIMSampler

sampler = DDIMSampler(
    noise_scheduler=scheduler,
    num_steps=50,  # Much fewer steps than DDPM
    eta=0.0,  # 0.0 = fully deterministic
    clip_sample=True,
)

samples = sampler.sample(
    model=model,
    x_T=torch.randn(64, 3, 32, 32),
    show_progress=True,
)
```

---

## Trainer API

### BaseTrainer

```python
from genlab.trainers import BaseTrainer
from genlab.callbacks import CheckpointCallback

checkpoint_cb = CheckpointCallback(save_every_n_steps=10000)

trainer = BaseTrainer(
    model=model,
    loss_fn=loss_fn,
    optimizer=optimizer,
    train_dataloader=train_loader,
    val_dataloader=val_loader,
    device="cuda",
    max_steps=100000,
    max_epochs=None,
    gradient_accumulation_steps=1,
    gradient_clip_norm=1.0,
    mixed_precision=True,
    log_every_n_steps=100,
    validate_every_n_steps=5000,
    output_dir=Path("outputs"),
    callbacks=[checkpoint_cb, ema_cb],
)

trainer.train()
```

**Parameters:**
- `model` (nn.Module): Model to train
- `loss_fn`: Loss function
- `optimizer`: Optimizer
- `train_dataloader`: Training data
- `val_dataloader`: Validation data (optional)
- `device` (str): Device ("cuda", "mps", "cpu")
- `max_steps` (int): Max training steps
- `max_epochs` (int): Max epochs (alternative to steps)
- `gradient_accumulation_steps` (int): Gradient accumulation
- `gradient_clip_norm` (float): Gradient clipping
- `mixed_precision` (bool): Use AMP
- `callbacks` (List): Training callbacks

---

## Callback API

### CheckpointCallback

```python
from genlab.callbacks import CheckpointCallback

callback = CheckpointCallback(
    save_every_n_steps=10000,
    save_last=True,
    save_best=True,
    monitor="train/loss",
    mode="min",
)
```

### EMACallback

```python
from genlab.callbacks import EMACallback

callback = EMACallback(
    decay=0.9999,
    update_every=1,
    enabled=True,
)
```

### SampleCallback

```python
from genlab.callbacks import SampleCallback

callback = SampleCallback(
    sample_every_n_steps=5000,
    num_samples=64,
    nrow=8,
)
```

---

## Utilities

### Seed Setting

```python
from genlab.utils import set_seed

set_seed(42, deterministic=False)
```

### Device Management

```python
from genlab.utils import get_device

device = get_device("auto")  # Auto-detect best device
```

### Checkpointing

```python
from genlab.utils import save_checkpoint, load_checkpoint

# Save
save_checkpoint(
    path=Path("checkpoint.pt"),
    model=model,
    optimizer=optimizer,
    step=10000,
    epoch=5,
    ema_model=ema_model,
)

# Load
metadata = load_checkpoint(
    path=Path("checkpoint.pt"),
    model=model,
    optimizer=optimizer,
    device="cuda",
)
```

---

## Configuration

See `docs/configuration.md` for Hydra configuration details.

## Examples

See `QUICKSTART.md` for usage examples.
