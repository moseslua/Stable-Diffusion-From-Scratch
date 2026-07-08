# Generative Models from First Principles

A research-grade generative modeling framework currently covering autoencoders, variational autoencoders, diffusion training/sampling, checkpointed training, image-directory evaluation, and reporting. GANs, score matching, SDEs, flow matching, and broader conditioning are roadmap areas rather than completed implementations.

## Project Goals

This is not "implement DDPM." This is a miniature research framework for generative modeling: part educational lab, part reproducibility engine, part benchmark suite, and part extensible systems project.

**Core principle:** Every model family shares the same infrastructure—datasets, configs, trainers, metrics, logging, checkpointing, sampling, visualization, evaluation, and reporting.

## Architecture

The framework is organized around clean abstractions:

- **Datasets**: Toy 2D, MNIST, CIFAR-10 with normalization and transforms
- **Models**: AE, DAE, Sparse AE, VAE, β-VAE, Conditional VAE, DDPM, UNet
- **Losses**: Reconstruction, ELBO, diffusion
- **Schedulers**: Optimization schedules and generative noise schedules
- **Samplers**: DDPM and DDIM
- **Trainers**: Single-process CPU/GPU training, mixed precision, gradient accumulation
- **Metrics**: PSNR and SSIM for generated/reference image directories
- **Callbacks**: Checkpointing, EMA, sample generation

## Quick Start

### Installation

```bash
# Base installation
make install

# Development installation (with testing tools)
make install-dev

# CUDA installation
make install-cuda

# Apple Silicon MLX optional dependency target; runtime backend is roadmap
make install-mlx
```

### Training Examples

```bash
# Train vanilla autoencoder on MNIST
python scripts/train.py model=ae dataset=mnist

# Train VAE with custom latent dimension
python scripts/train.py model=vae dataset=mnist model.latent_dim=32

# Train DDPM on CIFAR-10 with cosine schedule
python scripts/train.py model=ddpm dataset=cifar10 scheduler=cosine

# Train with custom config overrides
python scripts/train.py model=ddpm dataset=cifar10 \
    trainer.max_steps=100000 \
    optimizer.lr=0.0002 \
    project.seed=42
```

### Sampling

```bash
# Sample from trained model with DDIM
python scripts/sample.py \
    --checkpoint outputs/runs/ddpm_cifar10_baseline/checkpoints/latest.pt \
    --sampler ddim \
    --num_steps 50 \
    --output samples/ddpm_cifar10.png

# Sample with different number of steps
python scripts/sample.py \
    --checkpoint outputs/runs/ddpm_cifar10_baseline/checkpoints/latest.pt \
    --num_steps 100 \
    --output samples/ddpm_cifar10_100_steps.png
```

### Evaluation

```bash
# Evaluate generated images against references with PSNR and SSIM
python scripts/evaluate.py \
    --samples outputs/runs/ddpm_cifar10_baseline/samples \
    --reference data/cifar10_reference_subset \
    --metrics psnr,ssim \
    --output outputs/runs/ddpm_cifar10_baseline/metrics.json

# Generate a Markdown report from metrics JSON
python scripts/report.py \
    --metrics outputs/runs/ddpm_cifar10_baseline/metrics.json \
    --output outputs/runs/ddpm_cifar10_baseline/report.md
```

## Model Families

### Phase 1: Autoencoders

- Vanilla Autoencoder
- Denoising Autoencoder (DAE)
- Sparse Autoencoder (L1 and KL sparsity)
- Convolutional Autoencoder

### Phase 2: Variational Autoencoders

- Vanilla VAE with ELBO
- β-VAE for disentanglement
- Conditional VAE
- KL annealing and free bits

### Phase 3: GANs

Roadmap; not implemented in this version.

- DCGAN
- Wasserstein GAN (WGAN)
- WGAN with Gradient Penalty (WGAN-GP)
- Least Squares GAN (LSGAN)
- Conditional GAN

### Phase 4: Score Matching

Roadmap; not implemented in this version.

- Denoising Score Matching (DSM)
- Multi-noise-level score networks
- 2D score field visualization
- Langevin dynamics sampling

### Phase 5: Diffusion Models

- DDPM (ε, x₀, and v prediction)
- DDIM sampling
- Multiple noise schedules (linear, cosine, quadratic, sigmoid)
- UNet backbone with attention
- EMA training

### Phase 6: Stochastic Differential Equations

Roadmap; not implemented in this version.

- Variance-Preserving (VP) SDE
- Variance-Exploding (VE) SDE
- Reverse-time SDE sampler
- Probability Flow ODE sampler
- Multiple numerical solvers (Euler-Maruyama, RK4, Heun)

### Phase 7: Flow Matching

Roadmap; not implemented in this version.

- Rectified Flow
- Conditional Flow Matching
- Velocity field learning
- ODE-based generation

### Phase 8: Conditioning

Partial implementation only: `ConditionalVAE` supports class labels. Guidance and text conditioning are roadmap items.

- Class label conditioning
- Classifier guidance
- Classifier-free guidance (CFG)
- Cross-attention for text conditioning (prototype)

## 🧪 Testing

```bash
# Run all tests
make test

# Run specific test categories
make test-unit          # Unit tests
make test-integration   # Integration tests
make test-smoke         # Quick smoke tests
make test-math          # Mathematical correctness tests

# Run smoke training
make train-smoke
```

## 📈 Evaluation Metrics

- **PSNR/SSIM**: Implemented for generated/reference image directories matched by filename
- **Training curves**: Training writes JSONL loss metrics to `metrics.jsonl`
- **FID, Inception Score, LPIPS, precision/recall**: Roadmap metrics requiring additional feature backends
- **Sampling latency**: Roadmap benchmark surface

## 🔬 Research Extensions

- Adaptive noise schedules
- Learned variance for diffusion
- Consistency models
- Latent diffusion
- Robotics world models (trajectory generation)
- MLX backend for Apple Silicon

## 📁 Project Structure

```
generative-models-from-first-principles/
├── configs/          # Hydra configuration files
├── src/genlab/       # Main package
│   ├── data/         # Dataset modules
│   ├── models/       # Model implementations
│   ├── losses/       # Loss functions
│   ├── samplers/     # Sampling algorithms
│   ├── schedulers/   # Noise and LR schedules
│   ├── trainers/     # Training loops
│   ├── metrics/      # Evaluation metrics
│   ├── reporting/    # Markdown report generation
│   ├── callbacks/    # Training callbacks
│   └── utils/        # Utilities
├── scripts/          # Entry points (train, sample, evaluate, report)
├── tests/            # Test suite
├── experiments/      # Experiment configs and results
├── notebooks/        # Analysis notebooks
├── docs/             # Documentation
└── report/           # Technical report
```

## Configuration System

The project uses Hydra for configuration management. All experiments are fully reproducible from saved configs.

Example config override:

```bash
python scripts/train.py \
    model=ddpm \
    dataset=cifar10 \
    model.base_channels=128 \
    trainer.max_steps=500000 \
    optimizer.lr=0.0002 \
    project.seed=42 \
    experiment.name=ddpm_cifar10_large
```

## Learning Objectives

By building this project, you'll deeply understand:

1. **Mathematical Foundations**: ELBO, diffusion noise schedules, and roadmap links to score functions, SDEs, ODEs, flow matching
2. **Implementation Details**: Reparameterization trick, gradient penalties, noise schedules
3. **Training Dynamics**: GAN instability, VAE posterior collapse, diffusion sampling tradeoffs
4. **Engineering Practices**: Mixed precision, checkpointing, config-driven training, logging, reproducibility
5. **Evaluation**: Proper metric usage, ablation studies, benchmark methodology

## Technical Report

Technical report materials accompany the code. Implemented sections should be treated as current only where backed by runnable scripts and tests; broader items remain roadmap research notes:

- Mathematical derivations from first principles
- Connection between model families
- Ablation study and benchmark templates
- Training stability analysis
- Failure modes and debugging strategies
- Roadmap extensions to robotics and alternative backends

## Citation

If you use this framework in your research, please cite:

```bibtex
@misc{genlab2024,
  title={Generative Models from First Principles: A Unified Research Framework},
  author={Research Team},
  year={2024},
  howpublished={\url{https://github.com/example/generative-models-from-first-principles}}
}
```

## License

MIT License - See LICENSE file for details

## Acknowledgments

Built with PyTorch, Hydra, and inspiration from:

- Ho et al. "Denoising Diffusion Probabilistic Models" (2020)
- Song et al. "Score-Based Generative Modeling through SDEs" (2021)
- Lipman et al. "Flow Matching for Generative Modeling" (2023)
- Kingma &amp; Welling "Auto-Encoding Variational Bayes" (2013)
- Goodfellow et al. "Generative Adversarial Networks" (2014)

---

**Status**: 🚧 Active Development

**Version**: 0.1.0

**Requirements**: Python 3.10+, PyTorch 2.0+
