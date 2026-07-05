"""Configuration utilities."""

import hashlib
import subprocess
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as e:
    raise ImportError("PyYAML is required. Install with: pip install pyyaml") from e

try:
    from omegaconf import DictConfig, OmegaConf
except ImportError as e:
    raise ImportError(
        "omegaconf is required for configuration management. "
        "Install with: pip install omegaconf hydra-core"
    ) from e


def save_config(cfg: DictConfig, path: Path) -> None:
    """Save configuration to YAML file.

    Args:
        cfg: Configuration to save
        path: Path to save configuration
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Resolve config (substitute variables)
    cfg_resolved = OmegaConf.to_container(cfg, resolve=True)

    with open(path, "w") as f:
        yaml.dump(cfg_resolved, f, default_flow_style=False, sort_keys=False)


def load_config(path: Path) -> DictConfig:
    """Load configuration from YAML file.

    Args:
        path: Path to configuration file

    Returns:
        Loaded configuration
    """
    with open(path) as f:
        cfg_dict = yaml.safe_load(f)
    cfg = OmegaConf.create(cfg_dict)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Expected mapping config in {path}")
    return cfg


def config_hash(cfg: DictConfig) -> str:
    """Compute hash of configuration.

    Args:
        cfg: Configuration to hash

    Returns:
        Hex digest of configuration hash
    """
    cfg_str = OmegaConf.to_yaml(cfg, resolve=True)
    return hashlib.sha256(cfg_str.encode()).hexdigest()[:8]


def get_git_info() -> dict[str, Any]:
    """Get git repository information.

    Returns:
        Dictionary with git info (commit, branch, dirty)
    """
    info: dict[str, Any] = {
        "commit": None,
        "branch": None,
        "dirty": False,
    }

    try:
        # Get commit hash
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        info["commit"] = result.stdout.strip()

        # Get branch name
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        info["branch"] = result.stdout.strip()

        # Check if worktree is dirty
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        info["dirty"] = len(result.stdout.strip()) > 0

    except (subprocess.CalledProcessError, FileNotFoundError):
        pass  # Not a git repo or git not installed

    return info
