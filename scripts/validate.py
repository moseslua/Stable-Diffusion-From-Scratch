#!/usr/bin/env python
"""Validation script to verify framework integrity."""

import sys
from importlib import import_module
from pathlib import Path


def _require_import(module_name, names=()):
    module = import_module(module_name)
    for name in names:
        getattr(module, name)
    return module


def check_imports():
    """Test that all components can be imported."""
    print("Checking imports...")

    try:
        _require_import("genlab")
        _require_import(
            "genlab.registries",
            (
                "DATASET_REGISTRY",
                "MODEL_REGISTRY",
                "LOSS_REGISTRY",
                "SAMPLER_REGISTRY",
                "TRAINER_REGISTRY",
                "CALLBACK_REGISTRY",
                "GENERATIVE_SCHEDULER_REGISTRY",
            ),
        )
        print("✓ Core imports successful")

        _require_import("genlab.data", ("MNISTDataset", "CIFAR10Dataset", "Toy2DDataset"))
        print("✓ Data imports successful")

        _require_import(
            "genlab.models",
            (
                "Autoencoder",
                "DenoisingAutoencoder",
                "SparseAutoencoder",
                "VAE",
                "BetaVAE",
                "ConditionalVAE",
                "UNet",
                "DDPM",
            ),
        )
        print("✓ Model imports successful")

        _require_import("genlab.losses", ("ReconstructionLoss", "ELBOLoss", "DiffusionLoss"))
        print("✓ Loss imports successful")

        _require_import(
            "genlab.metrics",
            ("evaluate_image_directories", "peak_signal_noise_ratio", "structural_similarity"),
        )
        print("✓ Metric imports successful")

        _require_import("genlab.reporting", ("write_report",))
        print("✓ Reporting imports successful")

        _require_import(
            "genlab.schedulers",
            ("LinearSchedule", "CosineSchedule", "QuadraticSchedule", "SigmoidSchedule"),
        )
        print("✓ Scheduler imports successful")

        _require_import("genlab.samplers", ("DDPMSampler", "DDIMSampler"))
        print("✓ Sampler imports successful")

        _require_import("genlab.trainers", ("BaseTrainer",))
        print("✓ Trainer imports successful")

        _require_import(
            "genlab.callbacks",
            ("BaseCallback", "CheckpointCallback", "EMACallback", "SampleCallback"),
        )
        print("✓ Callback imports successful")

        _require_import(
            "genlab.utils",
            (
                "set_seed",
                "get_device",
                "save_checkpoint",
                "load_checkpoint",
                "save_config",
                "load_config",
            ),
        )
        print("✓ Utils imports successful")

        return True

    except Exception as e:
        print(f"✗ Import failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def check_registries():
    """Check that components are registered."""
    print("\nChecking registries...")

    from genlab.registries import (
        CALLBACK_REGISTRY,
        DATASET_REGISTRY,
        GENERATIVE_SCHEDULER_REGISTRY,
        LOSS_REGISTRY,
        MODEL_REGISTRY,
        SAMPLER_REGISTRY,
    )

    # Check datasets
    datasets = DATASET_REGISTRY.available()
    print(f"✓ Datasets registered: {datasets}")
    assert "mnist" in datasets
    assert "cifar10" in datasets
    assert "toy2d" in datasets

    # Check models
    models = MODEL_REGISTRY.available()
    print(f"✓ Models registered: {models}")
    assert "ae" in models or "autoencoder" in models
    assert "vae" in models
    assert "ddpm" in models

    # Check losses
    losses = LOSS_REGISTRY.available()
    print(f"✓ Losses registered: {losses}")
    assert "reconstruction" in losses or "mse" in losses
    assert "elbo" in losses or "vae_loss" in losses

    # Check schedulers
    schedulers = GENERATIVE_SCHEDULER_REGISTRY.available()
    print(f"✓ Schedulers registered: {schedulers}")
    assert "linear" in schedulers
    assert "cosine" in schedulers

    # Check samplers
    samplers = SAMPLER_REGISTRY.available()
    print(f"✓ Samplers registered: {samplers}")
    assert "ddpm" in samplers
    assert "ddim" in samplers

    # Check callbacks
    callbacks = CALLBACK_REGISTRY.available()
    print(f"✓ Callbacks registered: {callbacks}")
    assert "checkpoint" in callbacks
    assert "ema" in callbacks

    return True


def check_configs():
    """Check that config files exist."""
    print("\nChecking configuration files...")

    config_dir = Path("configs")

    required_configs = [
        "config.yaml",
        "dataset/mnist.yaml",
        "dataset/cifar10.yaml",
        "dataset/toy2d.yaml",
        "model/ae.yaml",
        "model/vae.yaml",
        "model/ddpm.yaml",
        "optimizer/adam.yaml",
        "optimizer/adamw.yaml",
        "trainer/single_gpu.yaml",
        "trainer/smoke.yaml",
        "sampler/ddpm.yaml",
        "sampler/ddim.yaml",
        "scheduler/linear.yaml",
        "scheduler/cosine.yaml",
        "logger/file.yaml",
    ]

    all_exist = True
    for config_path in required_configs:
        full_path = config_dir / config_path
        if full_path.exists():
            print(f"✓ {config_path}")
        else:
            print(f"✗ {config_path} missing")
            all_exist = False

    return all_exist


def check_scripts():
    """Check that entry point scripts exist."""
    print("\nChecking scripts...")

    scripts = [
        "scripts/train.py",
        "scripts/sample.py",
        "scripts/evaluate.py",
        "scripts/report.py",
    ]

    all_exist = True
    for script in scripts:
        if Path(script).exists():
            print(f"✓ {script}")
        else:
            print(f"✗ {script} missing")
            all_exist = False

    return all_exist


def check_tests():
    """Check that test files exist."""
    print("\nChecking tests...")

    test_files = [
        "tests/unit/test_vae_kl.py",
        "tests/unit/test_diffusion_math.py",
        "tests/smoke/test_smoke.py",
    ]

    all_exist = True
    for test_file in test_files:
        if Path(test_file).exists():
            print(f"✓ {test_file}")
        else:
            print(f"✗ {test_file} missing")
            all_exist = False

    return all_exist


def main():
    """Run all validation checks."""
    print("=" * 60)
    print("Generative Models Framework Validation")
    print("=" * 60)

    checks = [
        ("Imports", check_imports),
        ("Registries", check_registries),
        ("Configs", check_configs),
        ("Scripts", check_scripts),
        ("Tests", check_tests),
    ]

    results = {}
    for name, check_fn in checks:
        try:
            results[name] = check_fn()
        except Exception as e:
            print(f"\n✗ {name} check failed: {e}")
            results[name] = False

    print("\n" + "=" * 60)
    print("Validation Summary")
    print("=" * 60)

    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:20s} {status}")

    all_passed = all(results.values())

    print("=" * 60)
    if all_passed:
        print("✓ All validation checks passed!")
        print("\nFramework is ready to use. Try:")
        print("  python scripts/train.py model=ae dataset=mnist trainer=smoke")
        return 0
    else:
        print("✗ Some validation checks failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
