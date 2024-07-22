"""Example module with torch."""

import torch

print(torch.backends.cuda.is_built())
print(torch.__version__)


def dummy_function(x: int) -> int:
    """Increment `x` by one."""
    return x + 1
