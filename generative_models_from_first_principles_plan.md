# Generative Models from First Principles  
## A Research-Grade Implementation Roadmap

**Project goal:** Build a modular, reproducible generative modeling laboratory that begins with autoencoders and ends with diffusion, SDEs, flow matching, conditioning, and robotics-oriented extensions.

**Final deliverable:** A research-grade generative modeling framework with interchangeable components, reproducible experiment configurations, benchmark tables, ablation studies, visualizations, documentation, unit tests, and a technical report deriving the core objectives from first principles.

---

## 0. Executive Summary

This project is not “implement DDPM.” It is a miniature research framework for generative modeling: part educational lab, part reproducibility engine, part benchmark suite, and part extensible systems project.

The central design principle is:

> Every model family should share the same infrastructure wherever possible: datasets, configs, trainers, metrics, logging, checkpointing, sampling, visualization, evaluation, and reporting.

By the end, the repository should make it easy to run experiments like:

```bash
python train.py model=vae dataset=mnist trainer=single_gpu optimizer=adamw
python train.py model=wgan_gp dataset=cifar10 gan.lambda_gp=10
python train.py model=ddpm dataset=celeba scheduler=cosine sampler=ddim sampler.steps=50
python train.py model=rectified_flow dataset=cifar10 sampler=euler solver.steps=30
python evaluate.py experiment=ddpm_cifar10_baseline metrics=[fid,is,precision_recall]
python report.py experiment_group=diffusion_noise_schedule_ablation
```

The project should ultimately answer questions such as:

- How do VAEs, GANs, score models, diffusion models, SDEs, and flow matching relate mathematically?
- How do objective choices affect sample quality, training stability, and compute cost?
- How do samplers trade off speed and quality?
- How do architecture, noise schedule, optimizer, normalization, and conditioning affect generative performance?
- How do the same ideas transfer from image generation to robotics world models?

---

## 1. Guiding Principles

### 1.1 Build the Framework Before the Models

A weak project implements many models as isolated scripts.  
A strong project builds an experimental system where new models can be added without rewriting training loops, evaluation code, plotting utilities, or configuration plumbing.

The framework should emphasize:

- **Modularity:** Models, losses, samplers, schedulers, datasets, metrics, and trainers are swappable.
- **Reproducibility:** Every experiment can be re-run from a saved config and seed.
- **Observability:** Training curves, generated samples, GPU memory, throughput, gradient norms, and metrics are logged.
- **Comparability:** Different generative paradigms can be benchmarked under consistent settings.
- **Mathematical transparency:** Objectives are implemented in a way that reflects the equations in the report.
- **Engineering quality:** Unit tests, integration tests, CI, type hints, linting, and documentation are part of the project.
- **Research velocity:** Adding a new loss, sampler, or conditioning method should be easy.

### 1.2 Prefer a Small Correct Version Over a Large Broken Version

Each phase should have a minimal complete implementation before expanding.

For example, for DDPM:

1. First train on 2D toy data.
2. Then MNIST.
3. Then CIFAR-10.
4. Then CelebA.
5. Then benchmark samplers and schedules.

This prevents spending weeks debugging high-resolution image generation before the math is validated.

### 1.3 Every Phase Produces an Artifact

Each phase should produce at least one of the following:

- A working model implementation.
- A reproducible experiment config.
- A mathematical derivation.
- A visualization.
- A benchmark table.
- A unit test.
- A report section.

No phase is considered complete merely because the model “runs.”

---

## 2. Final Repository Vision

The finished repository should read like a compact generative modeling research platform:

```text
generative-models-from-first-principles/
│
├── README.md
├── pyproject.toml
├── requirements/
│   ├── base.txt
│   ├── dev.txt
│   ├── cuda.txt
│   └── mlx.txt
│
├── configs/
│   ├── config.yaml
│   ├── dataset/
│   ├── model/
│   ├── loss/
│   ├── optimizer/
│   ├── scheduler/
│   ├── sampler/
│   ├── trainer/
│   ├── metric/
│   ├── logger/
│   ├── experiment/
│   └── callbacks/
│
├── src/
│   └── genlab/
│       ├── __init__.py
│       ├── registries.py
│       ├── typing.py
│       ├── utils/
│       ├── data/
│       ├── models/
│       ├── losses/
│       ├── schedulers/
│       ├── samplers/
│       ├── trainers/
│       ├── metrics/
│       ├── callbacks/
│       ├── visualization/
│       ├── reporting/
│       ├── robotics/
│       └── backends/
│
├── scripts/
│   ├── train.py
│   ├── sample.py
│   ├── evaluate.py
│   ├── report.py
│   ├── profile.py
│   ├── sweep.py
│   └── export.py
│
├── experiments/
│   ├── autoencoders/
│   ├── vae/
│   ├── gan/
│   ├── score_matching/
│   ├── diffusion/
│   ├── sde/
│   ├── flow_matching/
│   ├── conditioning/
│   ├── robotics/
│   └── mlx/
│
├── notebooks/
│   ├── 00_toy_data.ipynb
│   ├── 01_latent_spaces.ipynb
│   ├── 02_gan_dynamics.ipynb
│   ├── 03_score_fields.ipynb
│   ├── 04_diffusion_schedules.ipynb
│   ├── 05_sde_trajectories.ipynb
│   └── 06_flow_matching_paths.ipynb
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── math/
│   ├── regression/
│   └── smoke/
│
├── docs/
│   ├── index.md
│   ├── architecture.md
│   ├── configuration.md
│   ├── experiments.md
│   ├── metrics.md
│   ├── troubleshooting.md
│   └── api/
│
├── report/
│   ├── main.md
│   ├── sections/
│   ├── figures/
│   ├── tables/
│   └── references.bib
│
├── outputs/
│   ├── runs/
│   ├── checkpoints/
│   ├── samples/
│   ├── metrics/
│   ├── reports/
│   └── profiles/
│
└── Makefile
```

---

## 3. Core Deliverables

### 3.1 Software Deliverables

The repository should contain:

- A unified training entry point.
- A unified sampling entry point.
- A unified evaluation entry point.
- A Hydra/YAML configuration system.
- Dataset modules for toy data, MNIST, CIFAR-10, and CelebA.
- Model implementations for:
  - Vanilla Autoencoder.
  - Denoising Autoencoder.
  - Sparse Autoencoder.
  - Convolutional Autoencoder.
  - VAE.
  - β-VAE.
  - Conditional VAE.
  - DCGAN.
  - WGAN.
  - WGAN-GP.
  - LSGAN.
  - Conditional GAN.
  - Denoising score matching model.
  - DDPM.
  - DDIM.
  - SDE-based score model.
  - Probability Flow ODE sampler.
  - Rectified Flow.
  - Flow Matching.
  - Class-conditioned diffusion.
  - Classifier-guided diffusion.
  - Classifier-free-guided diffusion.
- Reusable samplers:
  - DDPM ancestral sampler.
  - DDIM sampler.
  - Euler sampler.
  - Heun sampler.
  - DPM-Solver-style sampler.
  - Euler-Maruyama SDE sampler.
  - RK4 ODE sampler.
  - Adaptive ODE solver wrapper.
- Evaluation metrics:
  - Loss.
  - FID.
  - Inception Score.
  - LPIPS.
  - PSNR.
  - SSIM.
  - Precision/Recall.
  - CLIP score, optional.
  - GPU utilization.
  - Memory usage.
  - Throughput.
  - Sampling latency.
- Training engineering:
  - Mixed precision.
  - Gradient accumulation.
  - Gradient checkpointing.
  - EMA.
  - Gradient clipping.
  - DDP.
  - Optional FSDP.
  - Profiling.
  - `torch.compile` / JIT experiments.
- Logging:
  - TensorBoard.
  - Weights & Biases.
  - CSV.
  - Saved configs.
  - Saved environment metadata.
  - Automatic checkpoints.
  - Automatic resume.

### 3.2 Research Deliverables

The final report should include:

- Derivation of the autoencoder reconstruction objective.
- Derivation of the VAE ELBO.
- Explanation of the reparameterization trick.
- Derivation of β-VAE as a constrained representation learning objective.
- Explanation of GAN minimax optimization.
- Comparison of GAN losses: BCE, Wasserstein, least-squares.
- Derivation of denoising score matching.
- Connection between score matching and diffusion.
- DDPM forward and reverse process derivation.
- DDPM variational lower bound.
- ε-prediction, x₀-prediction, and v-prediction comparison.
- SDE formulation of score-based generative modeling.
- Probability Flow ODE derivation.
- Flow matching objective derivation.
- Rectified Flow intuition and implementation.
- Conditioning and guidance derivations.
- Benchmark and ablation results.
- Failure cases and debugging notes.
- Robotics extension discussion.

### 3.3 Experiment Deliverables

The repository should include reproducible experiments for:

- Latent dimension sweeps.
- KL annealing.
- β-VAE sweeps.
- GAN optimizer and learning-rate sweeps.
- WGAN-GP gradient penalty sweeps.
- Diffusion noise schedule comparison.
- Diffusion prediction target comparison: ε, x₀, v.
- Sampler comparison: DDPM, DDIM, Euler, Heun, DPM-Solver-style.
- Sampling step comparison: 10, 20, 50, 100, 250, 1000.
- CFG scale sweeps.
- Conditional dropout sweeps.
- EMA decay sweeps.
- Mixed precision vs full precision.
- Batch size and gradient accumulation sweeps.
- Flow matching vs diffusion comparison.
- Robotics latent trajectory modeling, stretch goal.
- PyTorch vs MLX backend comparison, stretch goal.

---

## 4. Definition of Done

A phase is complete only when all of the following are true:

1. **Code works on at least one small dataset.**
2. **A config exists for a baseline experiment.**
3. **The run is reproducible from the saved config.**
4. **Samples or reconstructions are saved automatically.**
5. **Relevant metrics are logged.**
6. **At least one unit test validates a mathematical component.**
7. **At least one integration or smoke test validates the training path.**
8. **The report has a short section explaining the model and objective.**
9. **The experiment has documented expected behavior and known failure modes.**
10. **The phase has a benchmark table or diagnostic plot.**

---

## 5. Milestone Timeline

This plan can be completed in different time budgets. The timeline below assumes serious part-time work or focused research-engineering work.

| Milestone | Scope | Approximate Duration | Exit Gate |
|---|---:|---:|---|
| M0 | Infrastructure | 1-2 weeks | Train script, configs, logging, checkpoints, tests |
| M1 | Autoencoders | 1-2 weeks | AE/DAE/Sparse/ConvAE on MNIST/CIFAR |
| M2 | VAEs | 2 weeks | VAE, β-VAE, CVAE, latent visualizations |
| M3 | GANs | 2-3 weeks | DCGAN, WGAN, WGAN-GP, LSGAN, diagnostics |
| M4 | Score Matching | 1-2 weeks | DSM on toy data and images |
| M5 | Diffusion | 4-6 weeks | DDPM/DDIM, schedules, prediction targets |
| M6 | SDEs | 2-4 weeks | Reverse SDE and Probability Flow ODE |
| M7 | Flow Matching | 2-3 weeks | Rectified Flow and Flow Matching comparisons |
| M8 | Conditioning | 2-4 weeks | class labels, CFG, cross-attention prototype |
| M9 | Training Engineering | continuous, 2-3 week focus | AMP, EMA, DDP, profiling |
| M10 | Evaluation Suite | continuous, 2-3 week focus | reports, metrics, ablations |
| M11 | Research Extensions | open-ended | latent diffusion, consistency, video/3D |
| S1 | Robotics World Models | 4-8 weeks | latent trajectory generation |
| S2 | MLX Backend | 4-8 weeks | VAE and DDPM training on Apple Silicon |

A high-quality version is likely a 4-8 month project. A lighter version can be built in 8-12 weeks by limiting datasets and model variants.

---

## 6. System Architecture

### 6.1 Core Abstractions

The framework should be organized around interfaces rather than scripts.

#### Dataset Module

Responsibilities:

- Download or locate data.
- Apply transforms.
- Create train/validation/test loaders.
- Normalize and denormalize images.
- Expose dataset metadata such as shape, number of classes, and channel count.

Suggested interface:

```python
class DatasetModule:
    name: str
    image_shape: tuple[int, int, int]
    num_classes: int | None

    def setup(self, stage: str | None = None) -> None:
        ...

    def train_dataloader(self) -> DataLoader:
        ...

    def val_dataloader(self) -> DataLoader:
        ...

    def test_dataloader(self) -> DataLoader:
        ...

    def denormalize(self, x: Tensor) -> Tensor:
        ...
```

#### Model

Responsibilities:

- Define forward pass.
- Expose sample or reconstruction functions where appropriate.
- Report parameter counts.
- Optionally expose architecture-specific visualizations.

Suggested interface:

```python
class GenerativeModel(nn.Module):
    model_type: str

    def forward(self, batch: dict[str, Tensor], **kwargs) -> dict[str, Tensor]:
        ...

    def sample(self, num_samples: int, **kwargs) -> Tensor:
        ...

    def configure_optimizers(self, cfg: DictConfig):
        ...
```

For adversarial models, use separate generator and discriminator components.

#### Loss

Responsibilities:

- Compute scalar objective.
- Return a dictionary of diagnostic terms.
- Support reductions and weighting.
- Be independent of the trainer where possible.

```python
class Loss:
    def __call__(self, model_output: dict, batch: dict, step: int) -> dict[str, Tensor]:
        return {
            "loss": loss,
            "reconstruction_loss": recon,
            "kl_loss": kl,
        }
```

#### Scheduler

There are two meanings of scheduler in this project:

1. **Optimization scheduler:** learning-rate scheduling.
2. **Generative scheduler:** diffusion noise schedule or sampling time schedule.

Keep them separate.

```text
optim_schedulers/
generative_schedulers/
```

#### Sampler

Responsibilities:

- Turn a trained model into generated samples.
- Support step counts, guidance, stochasticity, and solver configuration.
- Log intermediate samples when requested.

```python
class Sampler:
    def sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        conditioning: dict | None = None,
        num_steps: int = 50,
        seed: int | None = None,
    ) -> Tensor:
        ...
```

#### Trainer

Responsibilities:

- Own the training loop.
- Call model, loss, optimizer, callbacks, loggers, checkpointers, evaluators.
- Support single-GPU, multi-GPU, mixed precision, gradient accumulation, and resume.

Keep the trainer as model-agnostic as possible, but allow specialized trainers for:

- Autoencoder-style single-objective training.
- VAE training with KL scheduling.
- GAN alternating optimization.
- Diffusion/score model training.
- Flow matching training.

#### Metric

Responsibilities:

- Accumulate predictions and targets.
- Compute final score.
- Save intermediate artifacts if needed.
- Work in distributed settings where possible.

```python
class Metric:
    higher_is_better: bool

    def update(self, preds: Tensor, targets: Tensor | None = None) -> None:
        ...

    def compute(self) -> dict[str, float]:
        ...

    def reset(self) -> None:
        ...
```

#### Callback

Callbacks should handle cross-cutting features:

- Checkpointing.
- EMA updates.
- Sample generation.
- Reconstruction logging.
- Gradient norm logging.
- GPU memory logging.
- Early stopping.
- Validation.
- Profiling.
- Config archival.

---

## 7. Configuration System

Use Hydra or a compatible YAML-based approach.

### 7.1 Top-Level Config

```yaml
defaults:
  - dataset: mnist
  - model: ddpm
  - loss: diffusion_simple
  - optimizer: adamw
  - trainer: single_gpu
  - sampler: ddpm
  - logger: tensorboard
  - metric: fid
  - callbacks:
      - checkpoint
      - sample_grid
      - ema
  - _self_

project:
  name: generative-models-from-first-principles
  output_dir: outputs/runs
  seed: 42
  deterministic: true
  compile: false

experiment:
  name: ddpm_mnist_baseline
  tags: ["ddpm", "mnist", "baseline"]
  notes: "Initial DDPM baseline on MNIST."

runtime:
  device: cuda
  precision: bf16-mixed
  num_workers: 8
  pin_memory: true
```

### 7.2 Dataset Config

```yaml
name: cifar10
root: data/cifar10
image_size: 32
channels: 3
batch_size: 128
num_workers: 8
drop_last: true
normalize:
  mean: [0.5, 0.5, 0.5]
  std: [0.5, 0.5, 0.5]
augmentations:
  random_horizontal_flip: true
  random_crop: false
```

### 7.3 Model Config

```yaml
name: ddpm
architecture: unet
prediction_type: epsilon
in_channels: 3
out_channels: 3
base_channels: 128
channel_mults: [1, 2, 2, 4]
num_res_blocks: 2
attention_resolutions: [16]
dropout: 0.1
time_embedding_dim: 512
class_conditioning: false
num_classes: null
```

### 7.4 Diffusion Scheduler Config

```yaml
name: cosine
num_train_timesteps: 1000
beta_start: 0.0001
beta_end: 0.02
clip_sample: true
prediction_type: epsilon
variance_type: fixed_small
```

### 7.5 Sampler Config

```yaml
name: ddim
num_steps: 50
eta: 0.0
guidance_scale: 1.0
save_intermediates: true
intermediate_every: 10
```

### 7.6 Optimizer Config

```yaml
name: adamw
lr: 0.0002
betas: [0.9, 0.999]
weight_decay: 0.01
eps: 1e-8
```

### 7.7 Trainer Config

```yaml
name: diffusion_trainer
max_steps: 500000
max_epochs: null
gradient_accumulation_steps: 1
gradient_clip_norm: 1.0
mixed_precision: true
log_every_n_steps: 100
validate_every_n_steps: 5000
sample_every_n_steps: 5000
checkpoint_every_n_steps: 10000
resume: auto
ema:
  enabled: true
  decay: 0.9999
```

---

## 8. Experiment Lifecycle

Every experiment should follow the same lifecycle.

### 8.1 Before Training

The framework should:

1. Parse config.
2. Resolve config defaults.
3. Set random seeds.
4. Create output directory.
5. Save resolved config.
6. Save Git commit hash.
7. Save environment metadata.
8. Initialize logger.
9. Initialize dataset.
10. Initialize model.
11. Initialize loss.
12. Initialize optimizer.
13. Initialize scheduler.
14. Initialize callbacks.
15. Check for resumable checkpoint.
16. Run sanity checks.

### 8.2 During Training

The trainer should log:

- Training loss.
- Loss subterms.
- Learning rate.
- Gradient norm.
- Parameter norm.
- EMA/non-EMA sample grids.
- GPU memory allocated.
- GPU memory reserved.
- Iteration time.
- Samples per second.
- Validation metrics.
- Checkpoint paths.
- Warnings and numerical anomalies.

### 8.3 After Training

The framework should automatically produce:

- Final checkpoint.
- Best checkpoint by selected metric.
- Final samples.
- Metric JSON.
- Metric CSV.
- Training curves.
- Generated report stub.
- Reproducibility manifest.

### 8.4 Reproducibility Manifest

Each run should save:

```yaml
run_id: 2026-07-04_153000_ddpm_cifar10
git_commit: abc123
dirty_worktree: false
seed: 42
python_version: "3.x"
torch_version: "x.y.z"
cuda_version: "x.y"
cudnn_version: "x.y"
device_name: "NVIDIA ..."
config_hash: ...
dataset_hash: ...
checkpoint_hash: ...
command: "python train.py model=ddpm dataset=cifar10"
```

---

## 9. Testing Strategy

### 9.1 Unit Tests

Test individual mathematical and software components.

Examples:

- Reparameterization returns correct shape.
- VAE KL term is zero when μ = 0 and log σ² = 0.
- Diffusion α, β, and cumulative α products have correct monotonicity.
- q(xₜ | x₀) produces correct mean and variance.
- DDPM posterior coefficients have correct shapes.
- v-prediction conversion is invertible within tolerance.
- EMA update matches manual calculation.
- Gradient penalty is nonnegative.
- Spectral normalization constrains operator norm approximately.
- CFG combines conditional and unconditional predictions correctly.
- Flow matching target velocity has expected shape and direction.

### 9.2 Integration Tests

Test short runs that complete quickly.

Examples:

```bash
pytest tests/integration/test_train_vae_mnist.py
pytest tests/integration/test_train_ddpm_toy.py
pytest tests/integration/test_sample_ddim.py
pytest tests/integration/test_evaluate_fid_tiny.py
```

Each test should run with a tiny config:

- 1-2 epochs or 20-100 steps.
- Tiny model.
- Tiny dataset subset.
- CPU-compatible where possible.

### 9.3 Regression Tests

Use fixed seeds and tiny models to verify:

- Loss decreases over a small number of steps.
- Sample shapes are stable.
- Checkpoint loading is stable.
- Config overrides are stable.
- Saved metrics have expected keys.

### 9.4 Mathematical Tests

For core equations, include tests that compare implementation to analytic results.

Examples:

- Diffusion closed-form noising distribution.
- KL divergence between diagonal Gaussians.
- ELBO decomposition.
- Score of a known Gaussian distribution.
- Euler-Maruyama simulation moments.
- ODE solver behavior on simple systems.

### 9.5 Smoke Tests

Run:

```bash
python scripts/train.py model=vae dataset=mnist trainer.max_steps=10
python scripts/train.py model=ddpm dataset=toy2d trainer.max_steps=10
python scripts/sample.py experiment=latest sampler.num_steps=5
python scripts/evaluate.py experiment=latest metrics=[psnr,ssim]
```

---

## 10. Coding Standards

### 10.1 Style

Use:

- Type hints.
- Docstrings for public APIs.
- Small functions.
- Explicit tensor shapes in comments.
- Structured logging.
- No silent shape assumptions.
- No global mutable state unless justified.
- No hard-coded paths inside model code.
- No hidden config dependencies.

### 10.2 Tensor Shape Convention

Document shapes consistently.

Examples:

```python
# Images: x [B, C, H, W]
# Latents: z [B, D]
# Timesteps: t [B]
# Class labels: y [B]
# Text embeddings: c [B, L, D]
# Noise: eps [B, C, H, W]
# Velocity: v [B, C, H, W]
```

### 10.3 Numerical Safety

Add checks for:

- NaN loss.
- Infinite loss.
- Exploding gradients.
- Invalid β schedules.
- Non-monotonic cumulative α.
- Negative variance.
- Out-of-range timestep indexing.
- Device mismatches.
- dtype mismatches.

### 10.4 Documentation Standard

Every model family should have:

- A short README.
- Equation summary.
- Config examples.
- Expected inputs and outputs.
- Training command.
- Sampling command.
- Known failure modes.
- Reference results.

---

## 11. Phase 0 — Infrastructure

### Objective

Build the foundation before implementing serious models.

### Why This Phase Matters

Most research projects fail because experiments become impossible to reproduce. This phase prevents that by establishing the repository structure, configuration system, logging, checkpointing, metrics API, and test harness before the model zoo grows.

### Implementation Tasks

#### Repository Setup

- Create `src/genlab` package.
- Add `pyproject.toml`.
- Add linting and formatting tools.
- Add test runner.
- Add pre-commit hooks.
- Add Makefile commands.
- Add dependency files.
- Add a minimal README.

Suggested Makefile:

```makefile
install:
	pip install -e . -r requirements/dev.txt

test:
	pytest tests

format:
	ruff format src tests

lint:
	ruff check src tests

train-smoke:
	python scripts/train.py model=ae dataset=mnist trainer.max_steps=10

sample-smoke:
	python scripts/sample.py experiment=latest sampler.num_steps=5
```

#### Config System

- Add Hydra config hierarchy.
- Add config validation.
- Add command-line overrides.
- Save resolved config into each run directory.
- Add config hashing.
- Add experiment naming convention.

#### Logging

Support:

- TensorBoard.
- Weights & Biases.
- CSV.
- JSONL event logs.

Log every run into:

```text
outputs/runs/{timestamp}_{experiment_name}/
```

#### Checkpointing

Checkpoints should contain:

- Model weights.
- Optimizer state.
- LR scheduler state.
- EMA weights.
- Step.
- Epoch.
- Random number generator states.
- Full config.
- Metric state where relevant.

Support:

```bash
trainer.resume=auto
trainer.resume=/path/to/checkpoint.pt
```

#### Dataset Interface

Implement:

- Toy 2D distributions.
- MNIST.
- CIFAR-10.
- CelebA placeholder or implementation.

Toy distributions:

- Gaussian mixture.
- Swiss roll.
- Two moons.
- Checkerboard.
- Spiral.

#### Metrics Interface

Implement minimal first:

- Loss.
- Reconstruction MSE.
- PSNR.
- SSIM placeholder or implementation.
- FID wrapper placeholder.

Defer expensive metrics until training works.

#### Visualization Utilities

Implement:

- Image grid saving.
- Reconstruction grid.
- Latent scatter plot.
- Training curve plot.
- Noise schedule plot.
- Score field plot for 2D data.
- Sampling trajectory plot.

#### CI and Tests

Add:

- Unit test for config loading.
- Unit test for dataset shapes.
- Unit test for image grid saving.
- Smoke test for a 10-step training loop.

### Phase 0 Success Criteria

- `python scripts/train.py model=ae dataset=mnist trainer.max_steps=10` runs.
- Run directory is created.
- Config is saved.
- Checkpoint is saved.
- CSV log is saved.
- Sample/reconstruction image is saved.
- Tests pass.

### Phase 0 Artifacts

- `docs/architecture.md`
- `docs/configuration.md`
- `tests/unit/test_config.py`
- `tests/unit/test_dataset_shapes.py`
- `tests/smoke/test_train_smoke.py`
- `experiments/infrastructure/smoke.yaml`

---

## 12. Phase 1 — Classical Autoencoders

### Objective

Learn deterministic latent representations and build the simplest end-to-end generative/reconstruction pipeline.

### Models

Implement:

- Vanilla Autoencoder.
- Denoising Autoencoder.
- Sparse Autoencoder with L1 sparsity.
- Sparse Autoencoder with KL sparsity.
- Convolutional Autoencoder.

### Core Concepts

- Backpropagation.
- Reconstruction loss.
- Latent spaces.
- Bottlenecks.
- Regularization.
- Normalization.
- Optimization.
- Overcomplete vs undercomplete representations.

### Implementation Plan

#### Vanilla Autoencoder

Components:

```text
Encoder: x -> z
Decoder: z -> x_hat
Loss: MSE(x_hat, x)
```

Start with:

- MLP Autoencoder on MNIST.
- Conv Autoencoder on MNIST/CIFAR.

#### Denoising Autoencoder

Add corruptions:

- Gaussian noise.
- Masking noise.
- Salt-and-pepper noise.
- Random crop/dropout corruption.

Training:

```text
x_corrupt = corrupt(x)
z = encoder(x_corrupt)
x_hat = decoder(z)
loss = mse(x_hat, x)
```

#### Sparse Autoencoder

Add sparsity penalties:

- L1 penalty on latent activations.
- KL sparsity against target activation ρ.

Loss:

```text
loss = reconstruction_loss + lambda_sparse * sparsity_penalty
```

#### Latent Visualization

For 2D latent spaces:

- Scatter plot colored by class.
- Interpolation grid.
- Nearest-neighbor latent retrieval.
- Latent norm histogram.

For higher-dimensional latents:

- PCA projection.
- t-SNE or UMAP, optional.
- Latent traversal.

### Experiments

| Experiment | Dataset | Variable | Metrics |
|---|---|---|---|
| AE latent sweep | MNIST | latent_dim=[2,8,32,128] | MSE, PSNR, latent plot |
| DAE corruption sweep | MNIST | noise_std=[0.1,0.3,0.5] | MSE, PSNR |
| Sparse AE L1 sweep | MNIST | λ=[1e-5,1e-4,1e-3] | MSE, sparsity |
| ConvAE scale-up | CIFAR-10 | architecture depth | MSE, SSIM |
| CelebA reconstruction | CelebA | latent_dim | MSE, LPIPS |

### Tests

- Encoder output shape.
- Decoder output shape.
- Reconstruction loss decreases on tiny dataset.
- Denoising corruption preserves input shape.
- Sparse penalty is nonnegative.
- KL sparsity penalty is near zero when activation equals target.

### Success Criteria

- AE reconstructs MNIST clearly.
- ConvAE reconstructs CIFAR-10 with recognizable structure.
- DAE improves over direct reconstruction from corrupted input.
- Sparse AE shows measurable latent sparsity.
- Latent interpolation produces smooth transitions.

### Report Section

Include:

- Reconstruction objective.
- Bottleneck intuition.
- Denoising as learning stable representations.
- Sparsity as a regularization prior.
- Failure cases:
  - Blurry reconstructions.
  - Latent collapse.
  - Overcomplete identity mapping.
  - Poor normalization.

---

## 13. Phase 2 — Variational Autoencoders

### Objective

Move from deterministic latent encodings to probabilistic latent variable models.

### Models

Implement:

- VAE.
- β-VAE.
- Conditional VAE.
- Optional hierarchical VAE prototype.

### Core Concepts

- Latent variables.
- Approximate posterior.
- Prior.
- ELBO.
- KL divergence.
- Reparameterization trick.
- Maximum likelihood.
- MAP estimation.
- Variational inference.
- Posterior collapse.

### Mathematical Objective

For data point `x` and latent variable `z`:

```text
log p(x) >= E_q(z|x)[log p(x|z)] - KL(q(z|x) || p(z))
```

Loss to minimize:

```text
L = reconstruction_loss + beta * KL(q(z|x) || p(z))
```

For diagonal Gaussian posterior:

```text
q(z|x) = N(mu(x), diag(sigma^2(x)))
p(z) = N(0, I)
```

KL term:

```text
KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
```

### Implementation Plan

#### Encoder

Outputs:

```python
mu, logvar = encoder(x)
```

#### Reparameterization

```python
std = exp(0.5 * logvar)
eps = randn_like(std)
z = mu + eps * std
```

#### Decoder

```python
x_hat = decoder(z)
```

#### Loss

Support:

- MSE reconstruction.
- BCE reconstruction for normalized binary-like images.
- Continuous Bernoulli, optional.
- KL annealing.
- Free bits, optional.

### Experiments

| Experiment | Dataset | Variable | Metrics |
|---|---|---|---|
| Latent dimension sweep | MNIST | z_dim=[2,8,16,32,64] | ELBO, recon, KL |
| KL annealing | MNIST | schedule=[linear, sigmoid, cyclical] | recon, KL |
| β-VAE | MNIST/CelebA | β=[0.5,1,2,4,8] | recon, KL, disentanglement proxy |
| CVAE class conditioning | MNIST | class label | conditional sample accuracy |
| Posterior collapse test | MNIST | decoder capacity | KL usage |

### Visualizations

- Reconstruction grid.
- Random samples from prior.
- Latent interpolation.
- Latent 2D scatter.
- Traversal over latent dimensions.
- KL per dimension.
- Active latent units.

### Tests

- KL is zero for standard normal posterior.
- Reparameterization output shape matches `mu`.
- Gradients flow through `mu` and `logvar`.
- β scaling changes total loss.
- KL annealing schedule reaches expected values.
- Conditional label embedding shape is correct.

### Success Criteria

- VAE samples look plausible on MNIST.
- Latent interpolation is smooth.
- KL annealing visibly changes KL dynamics.
- β-VAE trades reconstruction quality for more structured latents.
- CVAE can generate class-conditional samples.

### Report Section

Include:

- ELBO derivation.
- Reparameterization trick explanation.
- β-VAE interpretation.
- Posterior collapse discussion.
- Comparison with deterministic autoencoders.

---

## 14. Phase 3 — GANs

### Objective

Study adversarial generative modeling, instability, mode collapse, and optimization dynamics.

### Models

Implement:

- DCGAN.
- WGAN.
- WGAN-GP.
- LSGAN.
- Conditional GAN.
- StyleGAN concepts, not necessarily full StyleGAN.

### Core Concepts

- Generator/discriminator game.
- Minimax optimization.
- Jensen-Shannon divergence.
- Wasserstein distance.
- Lipschitz constraints.
- Gradient penalty.
- Spectral normalization.
- Mode collapse.
- Alternating optimization.
- Optimizer sensitivity.

### Implementation Plan

#### DCGAN

Generator:

```text
z -> transposed conv blocks -> image
```

Discriminator:

```text
image -> conv blocks -> real/fake logit
```

Loss:

```text
D loss = -E[log D(x)] - E[log(1 - D(G(z)))]
G loss = -E[log D(G(z))]
```

#### WGAN

Use critic instead of discriminator.

```text
D loss = E[D(fake)] - E[D(real)]
G loss = -E[D(fake)]
```

Start with weight clipping for educational purposes, then move to WGAN-GP.

#### WGAN-GP

Gradient penalty:

```text
lambda_gp * E[(||grad D(x_hat)||_2 - 1)^2]
```

#### LSGAN

Use least-squares losses to stabilize gradients.

#### Conditional GAN

Condition with:

- Class embedding concatenated to latent vector.
- Projection discriminator, optional.
- Conditional batch norm, optional.

#### StyleGAN Concepts

Implement small modules or notebook demos for:

- Mapping network.
- Style modulation.
- Noise injection.
- Progressive growing explanation.
- Path length regularization explanation.

A full StyleGAN is optional because the project already has many major components.

### Experiments

| Experiment | Dataset | Variable | Metrics |
|---|---|---|---|
| DCGAN baseline | MNIST/CIFAR | architecture | FID, IS |
| Learning-rate sweep | CIFAR | G/D LR | FID, stability |
| Optimizer sweep | CIFAR | Adam betas | FID, collapse rate |
| WGAN clipping | CIFAR | clip value | FID, critic loss |
| WGAN-GP λ sweep | CIFAR | λ=[1,5,10,20] | FID, grad norm |
| Spectral norm | CIFAR | on/off | stability |
| Conditional GAN | MNIST/CIFAR | label conditioning | class consistency |

### Visualizations

- Generated sample grid over training.
- Loss curves for G and D.
- Critic score histograms.
- Gradient penalty curve.
- Mode coverage on 2D mixture.
- Nearest-neighbor samples to detect memorization.
- Latent interpolation.

### Tests

- Generator output shape.
- Discriminator output shape.
- Alternating optimizer step updates correct parameters.
- Gradient penalty is nonnegative.
- WGAN critic outputs scalar.
- Conditional labels affect generator input.
- Spectral norm wrapper applies to expected layers.

### Success Criteria

- DCGAN generates recognizable MNIST and reasonable CIFAR samples.
- WGAN-GP is more stable than weight clipping.
- 2D GAN demonstrates mode collapse and recovery under WGAN-GP.
- Conditional GAN obeys labels on MNIST.
- Report includes instability analysis rather than hiding failed runs.

### Report Section

Include:

- GAN minimax derivation.
- Non-saturating generator loss.
- JS divergence intuition.
- Wasserstein distance motivation.
- Gradient penalty derivation.
- Mode collapse examples.
- Why GANs are powerful but difficult to train.

---

## 15. Phase 4 — Score Matching

### Objective

Introduce score-based modeling before full diffusion.

### Models

Implement:

- Score network for 2D data.
- Denoising score matching on images.
- Multi-noise-level score network.

### Core Concepts

- Score function: ∇ₓ log p(x).
- Denoising score matching.
- Noise-conditioned score networks.
- Probability geometry.
- Stein identities, conceptual.
- Connection between denoising and diffusion.

### Implementation Plan

#### Toy 2D Score Matching

Train on:

- Gaussian mixture.
- Swiss roll.
- Checkerboard.

For known distributions, compare learned score to analytic score where possible.

#### Denoising Score Matching

Corrupt data:

```text
x_tilde = x + sigma * eps
```

Target score:

```text
target = -(x_tilde - x) / sigma^2
```

Loss:

```text
E[ || s_theta(x_tilde, sigma) - target ||^2 ]
```

#### Multi-Noise-Level Score Matching

Sample σ from a distribution:

```text
sigma ~ p(sigma)
x_sigma = x + sigma * eps
score_target = -eps / sigma
```

Condition the network on σ.

### Experiments

| Experiment | Dataset | Variable | Metrics |
|---|---|---|---|
| 2D score field | Gaussian mixture | model size | vector field error |
| DSM noise sweep | MNIST | σ values | denoising MSE |
| Multi-noise DSM | MNIST/CIFAR | σ schedule | score loss |
| Langevin sampling | 2D toy | step size | sample quality |

### Visualizations

- 2D score vector field.
- Density contours with learned gradients.
- Denoising trajectories.
- Noise-level-conditioned score fields.
- Langevin sampling paths.
- Score norm histograms.

### Tests

- Analytic Gaussian score test.
- DSM target shape.
- Noise conditioning embedding shape.
- Langevin sampler preserves shape.
- Score norm finite under normal inputs.

### Success Criteria

- Learned 2D score field points toward high-density regions.
- Denoising samples improve corrupted images.
- Langevin sampling works on 2D toy distributions.
- Report explains why score estimation avoids normalized density estimation.

### Report Section

Include:

- Score function definition.
- Hyvärinen score matching intuition.
- Denoising score matching objective.
- Link between noise prediction and score prediction.
- Transition to diffusion models.

---

## 16. Phase 5 — Diffusion Models

### Objective

Implement the core diffusion framework and make it the centerpiece of the project.

### Models

Implement:

- DDPM.
- DDIM.
- UNet backbone.
- ε-prediction.
- x₀-prediction.
- v-prediction.
- Learned variance, optional.
- Latent diffusion prototype, stretch.

### Core Concepts

- Forward noising process.
- Reverse denoising process.
- Markov chains.
- Gaussian transitions.
- Variational lower bound.
- Noise schedules.
- Score estimation.
- Sampling speed/quality tradeoff.
- Prediction parameterizations.

### Forward Process

Define:

```text
q(x_t | x_{t-1}) = N(sqrt(1 - beta_t) x_{t-1}, beta_t I)
```

Closed form:

```text
q(x_t | x_0) = N(sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I)
```

where:

```text
alpha_t = 1 - beta_t
alpha_bar_t = product_{s=1}^t alpha_s
```

Sampling:

```text
x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps
```

### Reverse Process

Learn:

```text
p_theta(x_{t-1} | x_t)
```

Common prediction targets:

- ε: predict noise.
- x₀: predict clean image.
- v: predict velocity-like combination.

### Noise Schedules

Implement:

- Linear.
- Cosine.
- Quadratic.
- Sigmoid.
- Custom/adaptive, stretch.

Visualize:

- βₜ.
- αₜ.
- ᾱₜ.
- signal-to-noise ratio.
- sample corruption over time.

### UNet Backbone

Include:

- Residual blocks.
- GroupNorm.
- SiLU.
- Time embeddings.
- Attention at selected resolutions.
- Downsampling.
- Upsampling.
- Skip connections.
- Optional class embedding.
- Optional cross-attention.

### Samplers

Implement:

- DDPM ancestral sampling.
- DDIM deterministic/stochastic sampling.
- Euler.
- Heun.
- DPM-Solver-style sampler.

### Experiments

| Experiment | Dataset | Variable | Metrics |
|---|---|---|---|
| DDPM baseline | MNIST | 1000 steps | FID, sample grid |
| DDPM CIFAR | CIFAR-10 | architecture size | FID, IS |
| Noise schedule ablation | CIFAR-10 | linear/cosine/quadratic/sigmoid | FID |
| Prediction target ablation | CIFAR-10 | ε/x₀/v | FID, loss |
| Sampler step sweep | CIFAR-10 | 10/20/50/100/250/1000 | FID, latency |
| EMA ablation | CIFAR-10 | on/off/decay | FID |
| Learned variance | CIFAR-10 | fixed vs learned | NLL proxy, FID |
| CelebA samples | CelebA | image size | FID, LPIPS |

### Visualizations

- Forward noising grid.
- Reverse denoising trajectory.
- Sample grid by training step.
- Noise schedule curves.
- SNR curve.
- ε/x₀/v prediction comparisons.
- Sampler trajectory comparisons.
- Quality vs speed plot.
- FID vs training step.
- FID vs number of sampling steps.

### Tests

- β schedule values in valid range.
- ᾱ monotonic decreasing.
- q_sample shape and variance.
- q_sample at t=0 approximately equals x₀.
- q_sample at large t is close to noise.
- posterior mean coefficients shape.
- ε to x₀ conversion.
- x₀ to ε conversion.
- v conversion invertibility.
- DDPM sampler output shape.
- DDIM sampler output shape.
- deterministic DDIM reproducibility with fixed seed.

### Success Criteria

- DDPM generates recognizable MNIST samples.
- CIFAR-10 samples improve over training.
- Noise schedule comparison is logged and plotted.
- Sampler speed/quality tradeoff is quantified.
- ε/x₀/v parameterization is implemented and compared.
- Report contains full DDPM derivation.

### Report Section

Include:

- Forward process derivation.
- Reverse posterior derivation.
- ELBO decomposition.
- Simplified noise prediction objective.
- Prediction parameterization comparison.
- Schedule comparison.
- Sampler comparison.
- Engineering lessons.

---

## 17. Phase 6 — SDE Formulation

### Objective

Move from discrete-time diffusion to continuous-time score-based generative modeling.

### Models

Implement:

- Variance-preserving SDE.
- Variance-exploding SDE.
- Sub-VP SDE, optional.
- Reverse-time SDE sampler.
- Probability Flow ODE sampler.

### Core Concepts

- Stochastic differential equations.
- Brownian motion.
- Itô calculus.
- Continuous-time diffusion.
- Reverse-time stochastic process.
- Probability Flow ODE.
- Numerical solvers.

### Forward SDE

General form:

```text
dx = f(x, t) dt + g(t) dW
```

Examples:

#### VP SDE

```text
dx = -0.5 beta(t) x dt + sqrt(beta(t)) dW
```

#### VE SDE

```text
dx = sqrt(d sigma(t)^2 / dt) dW
```

### Reverse SDE

```text
dx = [f(x,t) - g(t)^2 ∇x log p_t(x)] dt + g(t) dW_bar
```

### Probability Flow ODE

```text
dx = [f(x,t) - 0.5 g(t)^2 ∇x log p_t(x)] dt
```

### Numerical Solvers

Implement:

- Euler-Maruyama.
- Euler ODE.
- Heun.
- RK4.
- Adaptive solver wrapper.

### Experiments

| Experiment | Dataset | Variable | Metrics |
|---|---|---|---|
| VP SDE toy | 2D data | solver | distribution match |
| VE SDE toy | 2D data | σ schedule | distribution match |
| Reverse SDE image | MNIST/CIFAR | steps | FID |
| Probability Flow ODE | MNIST/CIFAR | solver | FID, latency |
| Solver comparison | CIFAR | Euler/Heun/RK4 | FID, NFE |
| Continuous trajectory plot | 2D data | trajectory type | visual |

### Visualizations

- Continuous noising trajectory.
- Reverse SDE trajectories.
- Probability Flow ODE trajectories.
- Solver step comparison.
- Vector field over time.
- Function evaluations vs sample quality.
- Stochastic vs deterministic paths.

### Tests

- SDE marginal probability shape.
- Drift and diffusion coefficient shapes.
- Euler-Maruyama step shape.
- ODE solver preserves shape.
- Probability Flow ODE deterministic under fixed seed.
- SDE stochasticity changes samples under different seeds.
- Known simple SDE moment test.

### Success Criteria

- 2D SDE sampling produces target toy distributions.
- Probability Flow ODE samples are deterministic under fixed initial noise.
- Solver comparisons are logged.
- Report clearly connects discrete DDPM to continuous SDEs.

### Report Section

Include:

- From DDPM to SDE.
- Forward SDE examples.
- Reverse-time SDE.
- Probability Flow ODE.
- Solver error and NFE discussion.
- Deterministic vs stochastic generation.

---

## 18. Phase 7 — Flow Matching

### Objective

Replace stochastic denoising paths with learned deterministic velocity fields.

### Models

Implement:

- Conditional Flow Matching.
- Rectified Flow.
- Basic Continuous Normalizing Flow components.
- Optional optimal-transport path variants.

### Core Concepts

- ODE-based generative modeling.
- Velocity prediction.
- Transport paths.
- Conditional vector fields.
- Rectified flows.
- Optimal transport intuition.
- Sampling by integrating a learned velocity field.

### Basic Setup

Sample:

```text
x_0 ~ base distribution
x_1 ~ data distribution
t ~ Uniform(0, 1)
```

Interpolate:

```text
x_t = (1 - t) x_0 + t x_1
```

Target velocity for simple linear path:

```text
u_t = x_1 - x_0
```

Train model:

```text
L = E[ || v_theta(x_t, t) - u_t ||^2 ]
```

Sample by solving:

```text
dx / dt = v_theta(x, t)
```

from noise at t=0 to data at t=1.

### Implementation Plan

#### Rectified Flow

- Use linear interpolation between noise and data.
- Train velocity model.
- Use Euler or RK4 solver.
- Compare one-step, few-step, and many-step sampling.

#### Conditional Flow Matching

- Support different probability paths.
- Add class conditioning.
- Add image UNet velocity model.

#### ODE Solvers

Reuse SDE/ODE solver infrastructure.

### Experiments

| Experiment | Dataset | Variable | Metrics |
|---|---|---|---|
| Rectified Flow toy | 2D data | solver steps | visual match |
| Flow Matching MNIST | MNIST | architecture | FID |
| Flow Matching CIFAR | CIFAR-10 | steps | FID, latency |
| Diffusion vs Flow | CIFAR-10 | matched model size | FID, NFE |
| Stability comparison | CIFAR-10 | LR, batch size | loss curves |
| One-step generation | MNIST | distillation-like behavior | sample quality |

### Visualizations

- Flow trajectories in 2D.
- Vector field over time.
- Straightness of learned paths.
- Sampling trajectory with different solvers.
- Flow vs diffusion trajectory comparison.
- FID vs NFE comparison.

### Tests

- Interpolation endpoints correct.
- Velocity target shape correct.
- ODE sampling shape correct.
- Euler solver moves in expected direction on simple velocity field.
- Rectified flow loss decreases on tiny toy data.

### Success Criteria

- Flow matching generates 2D toy samples.
- MNIST samples are recognizable.
- Sampling requires fewer steps than DDPM for reasonable quality.
- Report compares stochastic diffusion and deterministic flow matching.

### Report Section

Include:

- Flow matching objective.
- Rectified Flow objective.
- Relationship to continuous normalizing flows.
- Relationship to diffusion ODEs.
- Speed/quality tradeoff.

---

## 19. Phase 8 — Conditioning

### Objective

Add conditional generation using labels, classifiers, classifier-free guidance, text embeddings, and cross-attention.

### Conditioning Types

Implement:

- Class label conditioning.
- Classifier guidance.
- Classifier-free guidance.
- Text embedding conditioning.
- Cross-attention.
- Negative prompt interface, for text-conditioned prototype.

### Core Concepts

- Conditional probability.
- Conditional score functions.
- Guidance.
- Attention.
- Cross-attention.
- Prompt conditioning.
- Conditional dropout.
- Tradeoff between fidelity and diversity.

### Implementation Plan

#### Class Conditioning

Add class embeddings to:

- VAE.
- GAN.
- Diffusion.
- Flow Matching.

Methods:

- Concatenate class embedding with latent.
- Add class embedding to time embedding.
- Conditional normalization.
- Projection discriminator for GANs.

#### Classifier Guidance

Train classifier:

```text
p_phi(y | x_t, t)
```

Modify diffusion score/noise prediction using classifier gradient.

#### Classifier-Free Guidance

During training:

- Randomly drop conditioning with probability `p_uncond`.

During sampling:

```text
eps = eps_uncond + scale * (eps_cond - eps_uncond)
```

#### Text Embeddings

Start simple:

- Use frozen text encoder or mocked embedding interface.
- Build cross-attention blocks.
- Store text-conditioning datasets separately.

The goal is not to build full Stable Diffusion. The goal is to implement the conditioning mechanics.

### Experiments

| Experiment | Dataset | Variable | Metrics |
|---|---|---|---|
| Class-conditioned DDPM | MNIST/CIFAR | labels | class consistency |
| CFG scale sweep | CIFAR | scale=[0,1,2,4,7.5] | FID, diversity |
| Conditional dropout sweep | CIFAR | p=[0.05,0.1,0.2] | FID, consistency |
| Classifier guidance | MNIST | guidance scale | accuracy, FID |
| Cross-attention toy | synthetic captions | attention sanity | qualitative |
| Negative prompts | toy text | positive/negative conditioning | qualitative |

### Visualizations

- Samples grouped by class.
- CFG scale grid.
- Diversity vs guidance scale.
- Conditional dropout effect.
- Attention maps, optional.
- Failure cases for over-guidance.

### Tests

- Conditional dropout produces unconditional tokens at expected rate.
- CFG formula matches manual computation.
- Class embedding shape.
- Cross-attention output shape.
- Classifier guidance gradient has correct shape.
- Conditional sampler produces requested batch size.

### Success Criteria

- Class-conditioned MNIST/CIFAR generation works.
- CFG scale visibly changes sample fidelity/diversity.
- Conditional dropout is implemented and tested.
- Cross-attention prototype runs.
- Report explains guidance mathematically.

### Report Section

Include:

- Conditional generation objective.
- Classifier guidance derivation.
- Classifier-free guidance derivation.
- Cross-attention mechanism.
- Guidance scale tradeoffs.

---

## 20. Phase 9 — Training Engineering

### Objective

Make the framework efficient, scalable, and observable.

### Features

Implement:

- Mixed precision.
- Gradient accumulation.
- Gradient checkpointing.
- EMA.
- Gradient clipping.
- DDP.
- FSDP, optional.
- Profiling.
- `torch.compile`.
- JIT experiments.
- Memory profiling.
- Throughput logging.
- Latency benchmarking.

### Implementation Plan

#### Mixed Precision

Support:

- fp32.
- fp16 mixed precision.
- bf16 mixed precision.

Log:

- dtype.
- GradScaler scale if fp16.
- overflow events.

#### Gradient Accumulation

Support effective batch size:

```text
effective_batch_size = batch_size * gradient_accumulation_steps * world_size
```

#### Gradient Checkpointing

Add model-level flag:

```yaml
model:
  gradient_checkpointing: true
```

#### EMA

Add:

- EMA model weights.
- EMA decay schedule.
- Save EMA in checkpoint.
- Sample using raw and EMA weights.

#### DDP

Support:

```bash
torchrun --nproc_per_node=4 scripts/train.py model=ddpm dataset=cifar10 trainer=ddp
```

Requirements:

- Distributed sampler.
- Rank-aware logging.
- Rank-zero checkpointing.
- Metric synchronization.

#### FSDP

Optional, for larger UNets.

#### Profiling

Add:

```bash
python scripts/profile.py experiment=ddpm_cifar10_baseline
```

Profile:

- Step time.
- Data loading time.
- Forward time.
- Backward time.
- Optimizer time.
- Memory.
- FLOPs, optional.
- Kernel bottlenecks, optional.

### Experiments

| Experiment | Variable | Metrics |
|---|---|---|
| AMP vs FP32 | precision | speed, memory, FID |
| EMA decay sweep | decay | FID |
| Gradient accumulation | effective batch size | speed, stability |
| DDP scaling | number of GPUs | throughput |
| compile on/off | torch.compile | speed, correctness |
| checkpointing on/off | activation checkpointing | memory, speed |

### Tests

- EMA update correctness.
- Gradient accumulation matches large batch approximately.
- AMP run completes.
- Checkpoint resume preserves step count.
- DDP smoke test, if hardware available.
- Profile output exists.

### Success Criteria

- Training can resume automatically.
- Mixed precision works for main model families.
- EMA improves or at least does not break diffusion sampling.
- Throughput and memory are logged.
- DDP works or is documented as pending based on hardware access.
- Report includes engineering tradeoffs.

---

## 21. Phase 10 — Evaluation Suite

### Objective

Automatically generate reliable metrics, plots, ablation summaries, and report-ready tables.

### Metrics

Implement or integrate:

- Loss.
- FID.
- Inception Score.
- CLIP score, optional.
- Precision/Recall.
- LPIPS.
- PSNR.
- SSIM.
- Training curves.
- GPU memory.
- Gradient norms.
- Sampling latency.
- Number of function evaluations.
- Throughput.

### Evaluation Principles

- Separate training from evaluation.
- Cache real dataset statistics for FID.
- Use deterministic evaluation seeds.
- Save generated images used for metrics.
- Save metric configs.
- Log confidence intervals where feasible.
- Never compare FID from different preprocessing pipelines.

### Evaluation CLI

```bash
python scripts/evaluate.py \
  experiment=outputs/runs/ddpm_cifar10_baseline \
  metrics=[fid,is,precision_recall] \
  num_samples=50000 \
  batch_size=256
```

### Report Generation

```bash
python scripts/report.py experiment_group=diffusion_noise_schedule_ablation
```

Should produce:

- Markdown report.
- CSV summary.
- LaTeX table, optional.
- Plots.
- Sample grids.

### Ablation Matrix

Core ablations:

| Category | Values |
|---|---|
| Optimizer | Adam, AdamW, RMSProp |
| Learning rate | 1e-4, 2e-4, 5e-4 |
| Normalization | BatchNorm, GroupNorm, LayerNorm |
| Scheduler | linear, cosine, quadratic, sigmoid |
| Sampler | DDPM, DDIM, Euler, Heun |
| Prediction target | ε, x₀, v |
| Architecture | small, base, large |
| EMA | off, 0.999, 0.9999 |
| Precision | fp32, fp16, bf16 |
| Conditioning | none, class, CFG |

### Visualizations

Automatically generate:

- Loss curves.
- FID curves.
- GPU memory curves.
- Gradient norm curves.
- Noise schedule curves.
- Sampling speed vs quality plots.
- Generated sample grids.
- Reconstruction grids.
- Latent interpolation grids.
- Score fields.
- Flow trajectories.
- Ablation heatmaps.

### Tests

- Metric outputs have stable keys.
- FID cache loads.
- Report generation runs on fake metrics.
- Plot files are created.
- CSV summary has expected columns.
- Evaluation uses correct checkpoint.

### Success Criteria

- A full experiment group can be summarized with one command.
- Plots are report-ready.
- Benchmark tables can be regenerated from saved runs.
- Metrics are clearly documented.
- Known metric caveats are included in docs.

---

## 22. Phase 11 — Research Extensions

### Objective

Explore ideas beyond baseline implementations.

### Extension Ideas

#### Adaptive β Schedule

Learn or adapt the noise schedule based on:

- SNR.
- Loss by timestep.
- Gradient magnitude.
- Perceptual degradation.
- Sampling error.

Experiments:

- Compare fixed schedules vs adaptive schedules.
- Plot timestep loss distribution.
- Evaluate sample quality and training stability.

#### Adaptive Timestep Sampling

Instead of uniform timestep sampling, sample timesteps based on:

- Loss magnitude.
- SNR weighting.
- Importance sampling.
- Curriculum from low noise to high noise.

#### Alternative Losses

Try:

- Perceptual loss.
- Hybrid ε/x₀ loss.
- SNR-weighted loss.
- Min-SNR loss.
- Huber loss.
- Frequency-domain loss.

#### Learned Variance

Implement DDPM learned variance variants:

- Fixed small.
- Fixed large.
- Learned.
- Learned range.

#### Consistency Models

Implement simplified consistency training:

- Teacher-student distillation.
- Consistency loss across noise levels.
- Few-step sampling.

#### Latent Diffusion

Train:

1. Autoencoder or VAE image compressor.
2. Diffusion model in latent space.
3. Decoder from latent to image.

Compare:

- Pixel diffusion vs latent diffusion.
- Speed.
- Memory.
- FID.
- Reconstruction bottleneck quality.

#### Video Diffusion

Prototype:

- Tiny video dataset.
- 3D UNet or temporal attention.
- Frame consistency metric.
- Short clips only.

#### 3D Diffusion

Prototype:

- Point cloud diffusion.
- Voxel diffusion.
- Robot scene representation diffusion.

### Success Criteria

Research extensions should not be required for the base project to be successful. They are valuable if they produce:

- One novel comparison.
- One clean ablation.
- One reusable module.
- One report section.
- One clear lesson.

---

## 23. Stretch Goal A — Robotics Latent World Models

### Objective

Bridge generative modeling with robotics research by modeling latent state trajectories instead of only images.

### Motivation

Robotics often requires predicting possible future observations or latent states under uncertainty. Generative models can represent multimodal futures better than deterministic predictors.

### Scope

Build a latent trajectory generative model:

```text
robot observations -> encoder -> latent states
latent states + actions -> trajectory generative model
trajectory samples -> decoder or evaluator
```

### Data Options

Use one or more:

- Synthetic 2D control environment.
- Simple Gymnasium environment.
- Offline RL dataset.
- Robot image observations, if available.
- Simulated manipulation trajectories.

### Architecture

Components:

- Observation encoder.
- Action encoder.
- Latent transition model.
- Diffusion or flow matching model over trajectories.
- Optional reward or termination head.
- Optional decoder.

### Trajectory Representation

For horizon `H`:

```text
z_t:t+H = [z_t, z_{t+1}, ..., z_{t+H}]
a_t:t+H = [a_t, a_{t+1}, ..., a_{t+H}]
```

Condition on:

- Current latent state.
- Action sequence.
- Goal embedding.
- Task label, optional.

### Model Variants

Implement:

- Latent diffusion over trajectories.
- Flow matching over trajectories.
- Conditional VAE trajectory model baseline.
- Deterministic dynamics baseline.

### Experiments

| Experiment | Variable | Metrics |
|---|---|---|
| Deterministic baseline | MSE dynamics | prediction error |
| CVAE trajectory model | latent dimension | NLL proxy, diversity |
| Latent diffusion | noise schedule | prediction error, diversity |
| Flow matching | solver steps | speed, error |
| Action conditioning | on/off | controllability |
| Horizon sweep | H=[5,10,20,50] | error over horizon |

### Metrics

- Latent prediction MSE.
- Observation reconstruction error.
- Trajectory diversity.
- Goal-reaching success, if environment supports.
- Action consistency.
- Long-horizon rollout error.
- Calibration of uncertainty.
- Planning performance, optional.

### Visualizations

- Rollout trajectories.
- Multimodal future samples.
- Latent trajectory PCA.
- Prediction error over horizon.
- Generated vs real trajectory overlays.
- Action-conditioned branching futures.

### Success Criteria

- Generative trajectory model produces diverse plausible futures.
- Conditional model responds to action changes.
- Flow/diffusion model beats deterministic baseline on multimodal futures.
- Report connects project to world models and robotics research.

---

## 24. Stretch Goal B — MLX Backend

### Objective

Implement an Apple Silicon training backend for at least VAE and DDPM.

### Motivation

Most generative modeling research code targets CUDA/PyTorch. An MLX backend makes the project distinctive and deepens understanding of both math and systems.

### Scope

Implement:

- MLX tensor utilities.
- MLX modules for MLP/Conv blocks.
- VAE training in MLX.
- DDPM forward noising in MLX.
- DDPM UNet subset or compact denoiser in MLX.
- MLX sampler.
- PyTorch-to-MLX comparison tests.

### Backend Abstraction

Use backend-specific modules without overcomplicating the whole framework.

```text
src/genlab/backends/
├── torch/
│   ├── modules.py
│   ├── trainer.py
│   └── ops.py
└── mlx/
    ├── modules.py
    ├── trainer.py
    ├── ops.py
    └── samplers.py
```

### Implementation Strategy

Start with:

1. MLP VAE on MNIST.
2. Conv VAE on MNIST.
3. Tiny DDPM on MNIST.
4. Compact UNet.
5. Sampling benchmark.

### Experiments

| Experiment | Variable | Metrics |
|---|---|---|
| VAE PyTorch vs MLX | same config | loss, speed |
| DDPM PyTorch vs MLX | same tiny model | loss, sample quality |
| Apple Silicon batch sweep | batch size | throughput, memory |
| dtype comparison | fp32/fp16/bf16 where supported | speed, stability |

### Tests

- Same seed produces comparable initialization where possible.
- VAE forward shapes match PyTorch.
- KL implementation matches PyTorch numerically.
- q_sample implementation matches PyTorch numerically.
- MLX checkpoint save/load works.
- Tiny training loss decreases.

### Success Criteria

- VAE trains in MLX.
- Tiny DDPM trains in MLX.
- Sampling works.
- Benchmark table compares MLX and PyTorch.
- Documentation explains limitations and differences.

---

## 25. Benchmark Tables to Produce

### 25.1 Autoencoder Benchmarks

| Model | Dataset | Latent Dim | Recon Loss | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|---:|---:|
| AE | MNIST | 32 | TBD | TBD | TBD | TBD |
| DAE | MNIST | 32 | TBD | TBD | TBD | TBD |
| Sparse AE | MNIST | 32 | TBD | TBD | TBD | TBD |
| ConvAE | CIFAR-10 | 128 | TBD | TBD | TBD | TBD |

### 25.2 VAE Benchmarks

| Model | Dataset | z Dim | β | Recon | KL | ELBO | FID |
|---|---|---:|---:|---:|---:|---:|---:|
| VAE | MNIST | 16 | 1 | TBD | TBD | TBD | TBD |
| β-VAE | MNIST | 16 | 4 | TBD | TBD | TBD | TBD |
| CVAE | MNIST | 16 | 1 | TBD | TBD | TBD | TBD |

### 25.3 GAN Benchmarks

| Model | Dataset | FID | IS | Stability Notes | Collapse? |
|---|---|---:|---:|---|---|
| DCGAN | CIFAR-10 | TBD | TBD | TBD | TBD |
| WGAN | CIFAR-10 | TBD | TBD | TBD | TBD |
| WGAN-GP | CIFAR-10 | TBD | TBD | TBD | TBD |
| LSGAN | CIFAR-10 | TBD | TBD | TBD | TBD |

### 25.4 Diffusion Benchmarks

| Model | Dataset | Schedule | Target | Sampler | Steps | FID | IS | Latency |
|---|---|---|---|---|---:|---:|---:|---:|
| DDPM | CIFAR-10 | linear | ε | DDPM | 1000 | TBD | TBD | TBD |
| DDPM | CIFAR-10 | cosine | ε | DDPM | 1000 | TBD | TBD | TBD |
| DDIM | CIFAR-10 | cosine | ε | DDIM | 50 | TBD | TBD | TBD |
| DDPM-v | CIFAR-10 | cosine | v | DDIM | 50 | TBD | TBD | TBD |

### 25.5 SDE and Flow Benchmarks

| Model | Dataset | Solver | NFE | FID | Latency | Notes |
|---|---|---|---:|---:|---:|---|
| Reverse SDE | CIFAR-10 | Euler-Maruyama | TBD | TBD | TBD | TBD |
| Probability Flow ODE | CIFAR-10 | RK4 | TBD | TBD | TBD | TBD |
| Rectified Flow | CIFAR-10 | Euler | TBD | TBD | TBD | TBD |
| Flow Matching | CIFAR-10 | Heun | TBD | TBD | TBD | TBD |

### 25.6 Conditioning Benchmarks

| Model | Dataset | Conditioning | Guidance Scale | FID | Diversity | Consistency |
|---|---|---|---:|---:|---:|---:|
| DDPM | MNIST | class | 1.0 | TBD | TBD | TBD |
| DDPM-CFG | CIFAR-10 | class | 2.0 | TBD | TBD | TBD |
| DDPM-CFG | CIFAR-10 | class | 4.0 | TBD | TBD | TBD |
| Flow-CFG | CIFAR-10 | class | 2.0 | TBD | TBD | TBD |

---

## 26. Suggested Experiment Naming Convention

Use names that encode the main axis of comparison:

```text
{model}_{dataset}_{architecture}_{main_variant}_{seed}
```

Examples:

```text
vae_mnist_mlp_z32_beta1_seed42
betavae_mnist_conv_z16_beta4_seed42
dcgan_cifar10_base_lr2e4_seed42
wgangp_cifar10_base_gp10_seed42
ddpm_cifar10_unet_cosine_eps_seed42
ddim_cifar10_unet_cosine_eps_50steps_seed42
rectifiedflow_cifar10_unet_euler_30steps_seed42
cfg_ddpm_cifar10_scale4_dropout10_seed42
```

Every experiment group should have a README:

```text
experiments/diffusion/noise_schedule_ablation/README.md
```

Include:

- Purpose.
- Configs.
- Commands.
- Expected outputs.
- Results table.
- Notes.
- Known caveats.

---

## 27. CLI Examples

### Train

```bash
python scripts/train.py model=ae dataset=mnist
python scripts/train.py model=vae dataset=mnist model.latent_dim=32
python scripts/train.py model=dcgan dataset=cifar10
python scripts/train.py model=wgan_gp dataset=cifar10 gan.lambda_gp=10
python scripts/train.py model=ddpm dataset=cifar10 generative_scheduler=cosine
python scripts/train.py model=rectified_flow dataset=mnist sampler=euler
```

### Resume

```bash
python scripts/train.py experiment=ddpm_cifar10_baseline trainer.resume=auto
python scripts/train.py trainer.resume=outputs/runs/.../checkpoints/last.pt
```

### Sample

```bash
python scripts/sample.py experiment=outputs/runs/ddpm_cifar10_baseline sampler=ddim sampler.num_steps=50
python scripts/sample.py experiment=outputs/runs/flow_cifar10 sampler=euler sampler.num_steps=30
```

### Evaluate

```bash
python scripts/evaluate.py experiment=outputs/runs/ddpm_cifar10_baseline metrics=[fid,is]
python scripts/evaluate.py experiment_group=diffusion_sampler_sweep metrics=[fid,latency]
```

### Report

```bash
python scripts/report.py experiment_group=diffusion_noise_schedule_ablation
python scripts/report.py experiment_group=gan_optimizer_sweep output=report/tables/gan_optimizer.md
```

### Sweep

```bash
python scripts/sweep.py \
  experiment=diffusion_noise_schedule_ablation \
  generative_scheduler.name=linear,cosine,quadratic,sigmoid \
  project.seed=42,43,44
```

---

## 28. Report Structure

The final report should read like a paper.

```text
report/
├── main.md
├── sections/
│   ├── 00_abstract.md
│   ├── 01_introduction.md
│   ├── 02_framework.md
│   ├── 03_autoencoders.md
│   ├── 04_variational_autoencoders.md
│   ├── 05_gans.md
│   ├── 06_score_matching.md
│   ├── 07_diffusion.md
│   ├── 08_sde.md
│   ├── 09_flow_matching.md
│   ├── 10_conditioning.md
│   ├── 11_training_engineering.md
│   ├── 12_evaluation.md
│   ├── 13_robotics_world_models.md
│   ├── 14_mlx_backend.md
│   ├── 15_discussion.md
│   └── 16_appendix.md
├── figures/
├── tables/
└── references.bib
```

### Report Outline

#### Abstract

Summarize:

- Project scope.
- Implemented model families.
- Main empirical findings.
- Engineering contributions.

#### Introduction

Explain:

- Why generative modeling matters.
- Why comparing paradigms under one framework is useful.
- What “from first principles” means.

#### Framework

Discuss:

- Repository design.
- Config system.
- Training loop.
- Metrics.
- Reproducibility.
- Logging.
- Testing.

#### Autoencoders

Include:

- Objective.
- Variants.
- Reconstructions.
- Latent visualizations.

#### VAEs

Include:

- ELBO derivation.
- KL term.
- Reparameterization.
- β-VAE.
- Conditional VAE.
- Experiments.

#### GANs

Include:

- Minimax objective.
- Loss variants.
- WGAN-GP.
- Training instability.
- Mode collapse.
- Experiments.

#### Score Matching

Include:

- Score definition.
- Denoising score matching.
- 2D score fields.
- Connection to diffusion.

#### Diffusion

Include:

- Forward process.
- Reverse process.
- ELBO.
- Prediction targets.
- Noise schedules.
- Samplers.
- Main benchmark tables.

#### SDEs

Include:

- Forward SDE.
- Reverse SDE.
- Probability Flow ODE.
- Solver comparison.

#### Flow Matching

Include:

- Objective.
- Rectified Flow.
- Flow trajectories.
- Diffusion comparison.

#### Conditioning

Include:

- Class conditioning.
- Classifier guidance.
- CFG.
- Cross-attention prototype.

#### Training Engineering

Include:

- AMP.
- EMA.
- DDP.
- Profiling.
- Memory tradeoffs.

#### Evaluation

Include:

- Metrics.
- Caveats.
- Benchmark methodology.
- Ablation design.

#### Robotics World Models

Include:

- Latent trajectory formulation.
- Connection to world models.
- Experiments.
- Future work.

#### MLX Backend

Include:

- Backend design.
- VAE/DDPM port.
- PyTorch comparison.
- Apple Silicon notes.

#### Discussion

Include:

- What unified the paradigms.
- What differed in practice.
- Most important lessons.
- Open questions.

---

## 29. Reading Roadmap

Use the reading list to support implementation and report writing. The goal is not to read everything first. Read just enough before each phase, then return to the papers after implementing.

### Autoencoders and VAEs

- Auto-Encoding Variational Bayes.
- β-VAE.
- Representation learning surveys.

### GANs

- Generative Adversarial Nets.
- DCGAN.
- Wasserstein GAN.
- Improved Training of Wasserstein GANs.
- Least Squares GAN.
- Spectral Normalization for GANs.
- StyleGAN papers, for concepts.

### Score Matching and Diffusion

- Score Matching.
- Denoising Score Matching.
- Deep Unsupervised Learning using Nonequilibrium Thermodynamics.
- Denoising Diffusion Probabilistic Models.
- Improved DDPM.
- DDIM.
- Score-Based Generative Modeling through SDEs.
- DPM-Solver papers.
- Classifier-Free Diffusion Guidance.
- Latent Diffusion Models.

### Flow Matching

- Flow Matching for Generative Modeling.
- Rectified Flow.
- Conditional Flow Matching.
- Continuous Normalizing Flows.
- Neural ODEs.
- Optimal transport introductions.

### Robotics and World Models

- World Models.
- Dreamer-style latent dynamics.
- Diffusion policies.
- Generative trajectory modeling.
- Model-based reinforcement learning surveys.

---

## 30. Risk Register

| Risk | Impact | Mitigation |
|---|---|---|
| Project scope becomes too large | High | Use milestone gates and tiny datasets first |
| Metrics are slow or inconsistent | High | Cache stats, document preprocessing, evaluate separately |
| Diffusion training is expensive | High | Start with MNIST and tiny CIFAR models |
| GAN instability wastes time | Medium | Use 2D toy data and WGAN-GP diagnostics |
| Hydra config becomes messy | Medium | Keep config groups small and documented |
| Too many abstractions too early | Medium | Start concrete, abstract after two implementations |
| Report falls behind code | High | Write report section at each phase gate |
| Tests are neglected | High | Require tests in definition of done |
| Hardware limits block large models | Medium | Use scaled-down baselines and profile carefully |
| DDP/FSDP complexity delays progress | Medium | Keep distributed training optional until single-GPU path is solid |
| MLX backend expands scope too much | Medium | Limit MLX to VAE and tiny DDPM |
| Robotics extension lacks data | Medium | Start with synthetic trajectories |

---

## 31. Debugging Playbooks

### 31.1 Autoencoder Debugging

Symptoms:

- Reconstructions are blank.
- Loss does not decrease.
- Output range is wrong.

Checks:

- Verify normalization and denormalization.
- Overfit one batch.
- Check decoder output activation.
- Plot input and target side by side.
- Confirm learning rate.
- Check latent shape.

### 31.2 VAE Debugging

Symptoms:

- KL collapses to zero.
- Samples look like noise.
- Reconstructions are blurry.

Checks:

- Plot recon loss and KL separately.
- Try KL annealing.
- Reduce decoder capacity.
- Inspect latent μ and σ histograms.
- Overfit one batch.
- Check reconstruction loss scale.

### 31.3 GAN Debugging

Symptoms:

- Discriminator wins immediately.
- Generator collapses to one image.
- Losses oscillate violently.

Checks:

- Use 2D toy dataset.
- Lower discriminator learning rate.
- Add gradient penalty.
- Add spectral normalization.
- Check optimizer betas.
- Visualize fixed latent samples.
- Track discriminator output on real and fake.

### 31.4 Diffusion Debugging

Symptoms:

- Samples remain noise.
- Loss decreases but samples are bad.
- Reverse process explodes.

Checks:

- Verify q_sample visually.
- Overfit tiny dataset.
- Check β schedule and ᾱ values.
- Check timestep indexing.
- Compare ε target and predicted ε scales.
- Test x₀ reconstruction from ε.
- Sample with many steps first.
- Try EMA weights.
- Verify model output channels.
- Check normalization range.

### 31.5 SDE Debugging

Symptoms:

- Trajectories diverge.
- ODE samples collapse.
- SDE samples are too noisy.

Checks:

- Test on simple Gaussian.
- Reduce step size.
- Check drift sign.
- Check time direction.
- Plot vector field.
- Compare stochastic and deterministic solvers.
- Verify score scaling.

### 31.6 Flow Matching Debugging

Symptoms:

- Samples do not move from noise.
- ODE integration diverges.
- Flow trajectories curve strangely.

Checks:

- Train on 2D linear Gaussian first.
- Verify interpolation endpoints.
- Verify target velocity.
- Reduce learning rate.
- Plot vector field.
- Use smaller solver step size.
- Compare Euler and RK4.

---

## 32. Minimum Viable Version

If time becomes limited, the minimum impressive version is:

1. Infrastructure with Hydra, logging, checkpointing, and tests.
2. AE, VAE, DCGAN, DDPM, and Rectified Flow.
3. Datasets: toy 2D, MNIST, CIFAR-10.
4. Metrics: loss, FID, PSNR, SSIM, throughput, memory.
5. Visualizations: reconstructions, samples, latent plots, noising trajectories, score/flow fields.
6. Ablations:
   - VAE latent dimension.
   - GAN loss comparison.
   - Diffusion schedule comparison.
   - Diffusion sampler step comparison.
   - Flow vs diffusion sampling cost.
7. Report with derivations of:
   - AE reconstruction.
   - VAE ELBO.
   - GAN minimax.
   - DSM.
   - DDPM.
   - Flow matching.
8. Unit tests for all mathematical pieces.

This version is still strong enough to demonstrate research-engineering depth.

---

## 33. Recommended Build Order

Do not build phases strictly as isolated silos. Use this order:

1. **Infrastructure smoke path:** train a tiny AE.
2. **Autoencoder family:** validate training, logging, recon visualization.
3. **VAE:** add probabilistic losses and latent analysis.
4. **2D GAN and DCGAN:** add adversarial trainer.
5. **2D score matching:** validate score fields.
6. **DDPM on toy/MNIST:** validate diffusion math.
7. **DDPM on CIFAR:** add serious UNet and samplers.
8. **Evaluation suite:** formalize FID and reports once samples exist.
9. **SDE:** reuse score/diffusion model and solver infrastructure.
10. **Flow matching:** reuse ODE solver infrastructure.
11. **Conditioning:** add class conditioning and CFG.
12. **Engineering upgrades:** mixed precision, EMA, DDP, profiling.
13. **Research extensions:** adaptive schedules, latent diffusion.
14. **Robotics and MLX stretch goals.**

---

## 34. Phase Gate Checklists

### Gate 0 — Infrastructure

- [ ] Repo structure created.
- [ ] Package install works.
- [ ] Hydra config loads.
- [ ] Train script runs.
- [ ] Logger writes scalar.
- [ ] Checkpoint saves.
- [ ] Resume works.
- [ ] Seed setting works.
- [ ] Dataset module returns correct shape.
- [ ] Unit tests pass.

### Gate 1 — Autoencoders

- [ ] AE implemented.
- [ ] DAE implemented.
- [ ] Sparse AE implemented.
- [ ] ConvAE implemented.
- [ ] Reconstruction grids saved.
- [ ] Latent plots saved.
- [ ] Latent sweep complete.
- [ ] Tests pass.
- [ ] Report section drafted.

### Gate 2 — VAEs

- [ ] Encoder outputs μ/logvar.
- [ ] Reparameterization implemented.
- [ ] ELBO loss implemented.
- [ ] β-VAE implemented.
- [ ] CVAE implemented.
- [ ] KL annealing implemented.
- [ ] Latent interpolation saved.
- [ ] KL tests pass.
- [ ] Report section drafted.

### Gate 3 — GANs

- [ ] DCGAN implemented.
- [ ] WGAN implemented.
- [ ] WGAN-GP implemented.
- [ ] LSGAN implemented.
- [ ] Conditional GAN implemented.
- [ ] Alternating trainer works.
- [ ] Mode collapse demo exists.
- [ ] Gradient penalty tests pass.
- [ ] Report section drafted.

### Gate 4 — Score Matching

- [ ] 2D score network implemented.
- [ ] DSM loss implemented.
- [ ] Multi-noise conditioning implemented.
- [ ] Score field visualization works.
- [ ] Langevin sampler works.
- [ ] Analytic Gaussian score test passes.
- [ ] Report section drafted.

### Gate 5 — Diffusion

- [ ] β schedules implemented.
- [ ] q_sample implemented.
- [ ] UNet implemented.
- [ ] ε/x₀/v targets implemented.
- [ ] DDPM sampler implemented.
- [ ] DDIM sampler implemented.
- [ ] Noise schedule plots saved.
- [ ] Sampler sweep complete.
- [ ] Diffusion math tests pass.
- [ ] Report section drafted.

### Gate 6 — SDEs

- [ ] VP SDE implemented.
- [ ] VE SDE implemented.
- [ ] Reverse SDE implemented.
- [ ] Probability Flow ODE implemented.
- [ ] Euler-Maruyama implemented.
- [ ] RK4 implemented.
- [ ] Trajectory plots saved.
- [ ] Solver tests pass.
- [ ] Report section drafted.

### Gate 7 — Flow Matching

- [ ] Rectified Flow implemented.
- [ ] Conditional Flow Matching implemented.
- [ ] Velocity objective implemented.
- [ ] ODE sampler integrated.
- [ ] Flow trajectory visualization works.
- [ ] Flow vs diffusion comparison complete.
- [ ] Tests pass.
- [ ] Report section drafted.

### Gate 8 — Conditioning

- [ ] Class conditioning works.
- [ ] Classifier guidance works.
- [ ] Classifier-free guidance works.
- [ ] Conditional dropout works.
- [ ] Cross-attention prototype works.
- [ ] CFG scale sweep complete.
- [ ] Tests pass.
- [ ] Report section drafted.

### Gate 9 — Training Engineering

- [ ] AMP works.
- [ ] Gradient accumulation works.
- [ ] Gradient checkpointing works.
- [ ] EMA works.
- [ ] Gradient clipping works.
- [ ] DDP works or is documented.
- [ ] Profiling works.
- [ ] Memory metrics logged.
- [ ] Throughput metrics logged.

### Gate 10 — Evaluation

- [ ] FID works.
- [ ] IS works.
- [ ] Precision/Recall works.
- [ ] LPIPS works.
- [ ] PSNR/SSIM work.
- [ ] Report generation works.
- [ ] Ablation summaries work.
- [ ] Plot generation works.
- [ ] Metric caveats documented.

### Gate 11 — Research Extensions

- [ ] At least one adaptive schedule experiment.
- [ ] At least one alternative loss experiment.
- [ ] At least one latent diffusion or consistency prototype.
- [ ] Results documented.

### Gate S1 — Robotics

- [ ] Dataset selected.
- [ ] Observation encoder implemented.
- [ ] Latent trajectories extracted.
- [ ] Conditional trajectory model trained.
- [ ] Rollout visualizations saved.
- [ ] Baseline comparison complete.
- [ ] Robotics report section drafted.

### Gate S2 — MLX

- [ ] VAE forward implemented.
- [ ] VAE training implemented.
- [ ] DDPM q_sample implemented.
- [ ] Tiny DDPM training implemented.
- [ ] MLX sampler works.
- [ ] PyTorch comparison complete.
- [ ] MLX docs drafted.

---

## 35. What Makes This Project Stand Out

A typical portfolio project says:

> I implemented a DDPM.

A strong research-engineering project says:

> I built a unified generative modeling framework from first principles, implemented autoencoders, VAEs, GANs, score matching, DDPM, DDIM, SDE samplers, flow matching, and conditioning under one reproducible config system; derived their objectives in a technical report; benchmarked quality/speed/stability tradeoffs; added tests for core mathematical components; and extended the system toward robotics world models and Apple Silicon training.

That is a fundamentally different level of project.

---

## 36. Final Success Criteria

The project is successful if a reader can:

1. Clone the repository.
2. Install dependencies.
3. Run a small training job.
4. Reproduce at least one benchmark table.
5. Read the report and understand the mathematical progression from AE to VAE to GAN to score matching to diffusion to flow matching.
6. Inspect tests that validate important equations.
7. View sample grids and plots.
8. Add a new model, sampler, or loss without rewriting the framework.
9. Understand the tradeoffs between model families.
10. See a clear bridge to robotics and systems research.

The project is exceptional if it also includes:

- A robotics latent world model extension.
- An MLX training backend.
- A polished documentation site.
- A reproducibility manifest for every run.
- Report-ready figures and tables generated automatically from experiment outputs.

---

## 37. First Ten Concrete Tasks

Start here.

1. Create the repository structure.
2. Add `pyproject.toml`, `requirements`, `Makefile`, and `README.md`.
3. Implement Hydra config loading and resolved config saving.
4. Implement dataset module for MNIST and toy 2D distributions.
5. Implement a base trainer with CSV logging and checkpointing.
6. Implement vanilla MLP autoencoder.
7. Add reconstruction grid visualization.
8. Add unit tests for config, dataset shapes, and AE forward pass.
9. Run a 10-step smoke test and save outputs.
10. Write the first report stub: “Framework and Autoencoder Objective.”

After these ten tasks, the project has a real backbone. Every later model plugs into the same spine.

---

## 38. Suggested Initial Directory Tree

Create this first:

```text
generative-models-from-first-principles/
├── README.md
├── pyproject.toml
├── Makefile
├── requirements/
│   ├── base.txt
│   └── dev.txt
├── configs/
│   ├── config.yaml
│   ├── dataset/
│   │   ├── mnist.yaml
│   │   ├── cifar10.yaml
│   │   └── toy2d.yaml
│   ├── model/
│   │   ├── ae.yaml
│   │   ├── vae.yaml
│   │   ├── dcgan.yaml
│   │   └── ddpm.yaml
│   ├── optimizer/
│   │   └── adamw.yaml
│   ├── trainer/
│   │   ├── single_gpu.yaml
│   │   └── smoke.yaml
│   └── logger/
│       ├── csv.yaml
│       ├── tensorboard.yaml
│       └── wandb.yaml
├── scripts/
│   ├── train.py
│   ├── sample.py
│   ├── evaluate.py
│   └── report.py
├── src/
│   └── genlab/
│       ├── data/
│       ├── models/
│       ├── losses/
│       ├── trainers/
│       ├── metrics/
│       ├── visualization/
│       └── utils/
└── tests/
    ├── unit/
    ├── integration/
    └── smoke/
```

---

## 39. Closing Notes

This plan is intentionally ambitious. The key is to preserve the spine of the project:

```text
shared infrastructure
→ simple models
→ probabilistic models
→ adversarial models
→ score models
→ diffusion
→ SDEs
→ flow matching
→ conditioning
→ evaluation
→ research extensions
```

The intellectual payoff is that diffusion and flow matching will stop looking like isolated tricks. They will become part of a continuous progression:

```text
reconstruction
→ latent variable modeling
→ adversarial density matching
→ score estimation
→ stochastic denoising paths
→ continuous-time stochastic processes
→ deterministic transport flows
```

That is exactly the conceptual transition from implementation-level familiarity to research-level understanding.
