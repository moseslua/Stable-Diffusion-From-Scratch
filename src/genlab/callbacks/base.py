"""Base callback class."""


class BaseCallback:
    """Base class for training callbacks."""

    def on_train_start(self, trainer) -> None:
        """Called at the start of training."""
        pass

    def on_train_end(self, trainer) -> None:
        """Called at the end of training."""
        pass

    def on_epoch_start(self, trainer, epoch: int) -> None:
        """Called at the start of each epoch."""
        pass

    def on_epoch_end(self, trainer, epoch: int) -> None:
        """Called at the end of each epoch."""
        pass

    def on_batch_start(self, trainer, batch, step: int) -> None:
        """Called at the start of each batch."""
        pass

    def on_batch_end(self, trainer, batch, step: int) -> None:
        """Called at the end of each batch."""
        pass

    def on_checkpoint_load(self, trainer, metadata: dict) -> None:
        pass
