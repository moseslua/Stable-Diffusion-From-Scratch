"""Component registries for dynamic instantiation."""

from collections.abc import Callable
from typing import Any


class Registry:
    """Registry for component classes."""

    def __init__(self, name: str):
        self.name = name
        self._registry: dict[str, type] = {}

    def register(self, name: str | None = None) -> Callable:
        """Register a class with the registry.

        Can be used as a decorator:
            @registry.register("my_component")
            class MyComponent:
                pass

        Or called directly:
            registry.register("my_component")(MyComponent)
        """

        def decorator(cls: type) -> type:
            key = name if name is not None else cls.__name__
            if key in self._registry:
                raise ValueError(f"{key} already registered in {self.name}")
            self._registry[key] = cls
            return cls

        return decorator

    def get(self, name: str) -> type:
        """Get a registered class by name."""
        if name not in self._registry:
            raise KeyError(
                f"{name} not found in {self.name} registry. "
                f"Available: {list(self._registry.keys())}"
            )
        return self._registry[name]

    def build(self, name: str, **kwargs) -> Any:
        """Build an instance of a registered class."""
        cls = self.get(name)
        return cls(**kwargs)

    def available(self) -> list[str]:
        """Get list of registered names."""
        return list(self._registry.keys())

    def __contains__(self, name: str) -> bool:
        """Check if name is registered."""
        return name in self._registry

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.name}, {len(self._registry)} items)"


# Create global registries
DATASET_REGISTRY = Registry("datasets")
MODEL_REGISTRY = Registry("models")
LOSS_REGISTRY = Registry("losses")
OPTIMIZER_REGISTRY = Registry("optimizers")
SCHEDULER_REGISTRY = Registry("schedulers")
SAMPLER_REGISTRY = Registry("samplers")
TRAINER_REGISTRY = Registry("trainers")
METRIC_REGISTRY = Registry("metrics")
CALLBACK_REGISTRY = Registry("callbacks")
GENERATIVE_SCHEDULER_REGISTRY = Registry("generative_schedulers")  # For noise schedules
