from collections.abc import Mapping, Sequence
from typing import cast

from torch import Tensor


def get_batch_input(batch) -> Tensor:
    if isinstance(batch, Mapping):
        for key in ("image", "data", 0):
            if key in batch:
                return cast(Tensor, batch[key])
    elif isinstance(batch, Sequence) and not isinstance(batch, (str, bytes)):
        if batch:
            return cast(Tensor, batch[0])
    elif isinstance(batch, Tensor):
        return batch

    raise KeyError("Batch must contain an image/data tensor or a first positional tensor")
