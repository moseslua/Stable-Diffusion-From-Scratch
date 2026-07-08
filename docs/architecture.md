# Framework Architecture

## Overview

The generative models framework is built around a modular, registry-based architecture that allows for easy composition and experimentation.

## Core Components

### 1. Registries

All major components are registered in global registries for dynamic instantiation:

- `DATASET_REGISTRY`: Dataset modules (MNIST, CIFAR-10, Toy2D)
- `MODEL_REGISTRY`: Model architectures (AE, DAE, Sparse AE, VAE, BetaVAE, ConditionalVAE, UNet, DDPM)
- `LOSS_REGISTRY`: Loss functions (Reconstruction, ELBO, Diffusion, etc.)
- `OPTIMIZER_REGISTRY`: Optimizers (Adam, AdamW, etc.)
- `SCHEDULER_REGISTRY`: Learning rate schedulers
- `SAMPLER_REGISTRY`: Generative samplers (DDPM, DDIM, etc.)
- `TRAINER_REGISTRY`: Training loops
- `METRIC_REGISTRY`: Evaluation metrics
- `CALLBACK_REGISTRY`: Training callbacks

**Usage:**
```python
from genlab.registries import MODEL_REGISTRY

# Register a new model
@MODEL_REGISTRY.register("my_model")
class MyModel(nn.Module):
    ...

# Instantiate from registry
model = MODEL_REGISTRY.build("my_model", **kwargs)
```

### 2. Dataset Modules

Base class: `BaseDatasetModule`

All datasets inherit from this base and implement:
- `setup()`: Download and prepare data
- `train_dataloader()`: Return training dataloader
- `val_dataloader()`: Return validation dataloader
- `denormalize()`: Convert normalized tensors back to [0, 1]

**Example:**
```python
from genlab.data import MNISTDataset

dataset = MNISTDataset(batch_size=128, image_size=28)
dataset.setup()
train_loader = dataset.train_dataloader()
```

### 3. Models

All models implement a common interface:
- `forward(batch)`: Returns dictionary with model outputs
- `sample(num_samples)`: Generate samples (for generative models)

**Model Families:**

#### Autoencoders
- `Autoencoder`: Vanilla reconstruction
- `DenoisingAutoencoder`: Adds noise corruption
- `SparseAutoencoder`: L1 or KL sparsity

#### VAEs
- `VAE`: Standard VAE with ELBO
- `BetaVAE`: Weighted KL term
- `ConditionalVAE`: Class-conditioned

#### Diffusion
- `DDPM`: Full diffusion model with UNet
- Supports epsilon, x0, and v prediction types
- Multiple noise schedules: linear, cosine, quadratic, sigmoid

#### Roadmap Families
- GAN, score-matching, SDE, and flow-matching model families are not implemented in this version.

### 4. Training Loop

Base class: `BaseTrainer`

Features:
- Mixed precision training (AMP)
- Gradient accumulation
- Gradient clipping
- Checkpointing with resume
- Callback system
- Validation
- Progress bars
- Metrics logging

**Example:**
```python
from genlab.trainers import BaseTrainer

trainer = BaseTrainer(
    model=model,
    loss_fn=loss_fn,
    optimizer=optimizer,
    train_dataloader=train_loader,
    device="cuda",
    max_steps=100000,
    callbacks=[checkpoint_callback, ema_callback],
)

trainer.train()
```

### 5. Callbacks

Callbacks hook into the training lifecycle:
- `on_train_start()`, `on_train_end()`
- `on_epoch_start()`, `on_epoch_end()`
- `on_batch_start()`, `on_batch_end()`

**Built-in Callbacks:**
- `CheckpointCallback`: Save checkpoints periodically
- `EMACallback`: Exponential moving average of weights
- `SampleCallback`: Generate samples during training

### 6. Loss Functions

All losses implement:
```python
def forward(model_output, batch, step) -> Dict[str, Tensor]:
    return {'loss': loss, ...}
```

This allows:
- Access to current training step (for annealing)
- Return multiple loss components
- Flexible loss computation

### 7. Samplers

Samplers generate from trained models:
- `DDPMSampler`: Ancestral sampling (stochastic)
- `DDIMSampler`: Deterministic with fewer steps

**Example:**
```python
from genlab.samplers import DDIMSampler

sampler = DDIMSampler(noise_scheduler, num_steps=50)
samples = sampler.sample(model, x_T)
```

### 8. Evaluation and Reporting

The implemented evaluation surface compares generated image directories against reference image directories matched by filename.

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

FID, Inception Score, LPIPS, and precision/recall are roadmap metrics until their feature backends are implemented.

## Configuration System

Uses Hydra for hierarchical configuration:

```
configs/
├── config.yaml          # Main config with defaults
├── dataset/
│   ├── mnist.yaml
│   ├── cifar10.yaml
│   └── toy2d.yaml
├── model/
│   ├── ae.yaml
│   ├── vae.yaml
│   └── ddpm.yaml
├── optimizer/
│   ├── adam.yaml
│   └── adamw.yaml
└── trainer/
    ├── single_gpu.yaml
    └── smoke.yaml
```

**Override from command line:**
```bash
python scripts/train.py \
    model=ddpm \
    dataset=cifar10 \
    trainer.max_steps=100000 \
    optimizer.lr=0.0002
```

## Data Flow

### Training
```
Batch → Model.forward() → model_output (dict)
       ↓
model_output + batch → Loss() → loss_dict
       ↓
loss_dict['loss'].backward()
       ↓
Optimizer.step()
```

### Sampling (Diffusion)
```
x_T ~ N(0, I)
       ↓
for t in [T-1, ..., 0]:
    pred = model(x_t, t)
    x_{t-1} = sampler.step(x_t, pred, t)
       ↓
return x_0
```

## Extensibility

### Adding a New Model

1. Implement the model:
```python
from genlab.registries import MODEL_REGISTRY

@MODEL_REGISTRY.register("my_model")
class MyModel(nn.Module):
    def forward(self, batch):
        return {'output': ...}
```

2. Create config:
```yaml
# configs/model/my_model.yaml
name: my_model
param1: value1
param2: value2
```

3. Train:
```bash
python scripts/train.py model=my_model
```

### Adding a New Loss

```python
from genlab.registries import LOSS_REGISTRY

@LOSS_REGISTRY.register("my_loss")
class MyLoss(nn.Module):
    def forward(self, model_output, batch, step):
        loss = ...
        return {'loss': loss}
```

### Adding a New Callback

```python
from genlab.callbacks import BaseCallback
from genlab.registries import CALLBACK_REGISTRY

@CALLBACK_REGISTRY.register("my_callback")
class MyCallback(BaseCallback):
    def on_batch_end(self, trainer, batch, step):
        # Custom logic
        pass
```

## Testing

Tests are organized by type:
- `tests/unit/`: Unit tests for math and components
- `tests/integration/`: End-to-end training tests
- `tests/smoke/`: Quick sanity checks

**Run tests:**
```bash
# All tests
pytest tests/

# Specific category
pytest tests/unit/ -v

# Smoke tests only
pytest -m smoke
```

## Best Practices

1. **Always register components** - Use registries for discoverability
2. **Return dictionaries** - Models and losses return dicts for flexibility
3. **Use configs** - Define all hyperparameters in YAML configs
4. **Checkpoint often** - Set reasonable checkpoint intervals
5. **Use EMA** - Essential for diffusion models
6. **Test math** - Unit test mathematical components
7. **Document shapes** - Include tensor shapes in docstrings
