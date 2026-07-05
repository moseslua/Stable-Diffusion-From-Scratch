"""Device utilities."""

import torch


def get_device(device: str = "auto") -> torch.device:
    """Get torch device.

    Args:
        device: Device string ("auto", "cuda", "mps", "cpu")

    Returns:
        Torch device
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device)


def get_device_name(device: torch.device) -> str:
    """Get human-readable device name.

    Args:
        device: Torch device

    Returns:
        Device name string
    """
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    elif device.type == "mps":
        return "Apple Silicon (MPS)"
    else:
        return "CPU"
