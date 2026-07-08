# Quickstart Guide

## Installation

### Basic Installation

```bash
# Clone repository
cd Stable-Diffusion-From-Scratch

# Install dependencies
pip install -e .

# Or with development tools
pip install -e . -r requirements/dev.txt
```

### GPU Support (CUDA)

```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -e .
```

### Apple Silicon (MLX Roadmap)

```bash
pip install -e . -r requirements/mlx.txt
```

The current training code uses PyTorch. MLX support is packaged as an optional dependency target but is not a runtime backend in this version.

## Quick Training Examples

### 1. Train an Autoencoder on MNIST (5 minutes)

```bash
python scripts/train.py \
    model=ae \
    dataset=mnist \
    trainer=smoke
```

This runs a 10-step smoke test to verify everything works.

### 2. Train a VAE on MNIST

```bash
python scripts/train.py \
    model=vae \
    dataset=mnist \
    trainer.max_steps=50000 \
    optimizer.lr=0.001
```

### 3. Train DDPM on CIFAR-10

```bash
python scripts/train.py \
    model=ddpm \
    dataset=cifar10 \
    trainer.max_steps=500000 \
    optimizer.lr=0.0002
```

### 4. Experiment with Different Configurations

```bash
# Beta-VAE with different beta values
python scripts/train.py \
    model=vae \
    model.beta=4.0 \
    dataset=mnist

# DDPM with cosine schedule
python scripts/train.py \
    model=ddpm \
    dataset=mnist \
    scheduler=cosine

# Different architecture
python scripts/train.py \
    model=ddpm \
    model.base_channels=128 \
    model.channel_mults=[1,2,2,4]
```

## Understanding the Output

Training creates a timestamped output directory:

```
outputs/runs/YYYY-MM-DD/HH-MM-SS_experiment_name/
├── config.yaml              # Resolved configuration
├── train.log               # Training logs
├── metrics.jsonl           # JSONL training metrics
├── checkpoints/            # Model checkpoints
│   ├── checkpoint_10000.pt
│   ├── best.pt
│   ├── latest.pt
│   └── last.pt
└── samples/                # Generated samples when sample callbacks run
    ├── samples_step_05000.png
    └── samples_step_10000.png
```

## Common Tasks

### Resume Training

```bash
# Automatically resume from the newest latest.pt, last.pt, best.pt, or numbered checkpoint
python scripts/train.py \
    model=ddpm \
    dataset=mnist \
    trainer.resume=auto
```

### Generate Samples

```bash
python scripts/sample.py \
    --checkpoint outputs/runs/.../checkpoints/latest.pt \
    --num_samples 64 \
    --output samples.png
```

### Run Tests

```bash
# Quick smoke test
make test-smoke

# All unit tests
make test-unit

# Full test suite
make test
```

### Code Quality

```bash
# Format code
make format

# Lint
make lint

# Type check
make type-check
```

## Configuration Override

Hydra allows flexible configuration overrides:

```bash
# Change batch size
python scripts/train.py dataset.batch_size=256

# Change multiple parameters
python scripts/train.py \
    model.latent_dim=256 \
    optimizer.lr=0.0001 \
    trainer.gradient_clip_norm=1.0

# Add experiment name
python scripts/train.py \
    experiment.name=my_experiment \
    experiment.tags=[baseline,cosine]
```

## Next Steps

1. **Read the full documentation:**
   - `docs/architecture.md` - System design
   - `docs/configuration.md` - Config guide
   - `docs/experiments.md` - Running experiments

2. **Explore model families:**
   - Start with autoencoders
   - Progress to VAEs
   - Try GANs (coming soon)
   - Master diffusion models

3. **Run ablation studies:**
   - Compare noise schedules
   - Test different architectures
   - Evaluate prediction types (epsilon vs x0 vs v)

4. **Contribute:**
   - Add new models
   - Implement new samplers
   - Improve documentation

## Troubleshooting

### CUDA Out of Memory

```bash
# Reduce batch size
python scripts/train.py dataset.batch_size=64

# Enable gradient accumulation
python scripts/train.py trainer.gradient_accumulation_steps=4

# Use mixed precision
python scripts/train.py runtime.precision=bf16-mixed
```

### Training Too Slow

```bash
# Increase batch size
python scripts/train.py dataset.batch_size=256

# More workers
python scripts/train.py runtime.num_workers=8

# Compile model (PyTorch 2.0+)
python scripts/train.py project.compile=true
```

### NaN Losses

```bash
# Gradient clipping
python scripts/train.py trainer.gradient_clip_norm=1.0

# Lower learning rate
python scripts/train.py optimizer.lr=0.0001

# Check data normalization
# Ensure images are normalized to [-1, 1]
```

## Useful Commands

```bash
# List available models
python -c "from genlab.registries import MODEL_REGISTRY; print(MODEL_REGISTRY.available())"

# List available datasets
python -c "from genlab.registries import DATASET_REGISTRY; print(DATASET_REGISTRY.available())"

# Show default config
python scripts/train.py --help

# Print resolved config
python scripts/train.py --cfg job
```

## Resources

- Paper: Ho et al. "Denoising Diffusion Probabilistic Models" (2020)
- Paper: Song et al. "Score-Based Generative Modeling through SDEs" (2021)
- Paper: Lipman et al. "Flow Matching for Generative Modeling" (2023)
- GitHub Issues: Report bugs and request features
- Documentation: Full technical docs in `docs/`

## Example Workflow

```bash
# 1. Quick smoke test
python scripts/train.py model=ae dataset=mnist trainer=smoke

# 2. Train VAE
python scripts/train.py model=vae dataset=mnist trainer.max_steps=50000

# 3. Train DDPM
python scripts/train.py model=ddpm dataset=mnist trainer.max_steps=100000

# 4. Generate samples
python scripts/sample.py --checkpoint outputs/.../latest.pt --num_samples 64

# 5. Evaluate generated images against references
python scripts/evaluate.py \
    --samples outputs/.../samples \
    --reference data/reference_subset \
    --metrics psnr,ssim \
    --output outputs/.../metrics.json

# 6. Generate a report
python scripts/report.py --metrics outputs/.../metrics.json --output outputs/.../report.md

# 7. Scale up to CIFAR-10
python scripts/train.py model=ddpm dataset=cifar10 trainer.max_steps=500000
```

Happy training! 🚀
