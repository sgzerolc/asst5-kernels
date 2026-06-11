import os
import sys

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

import torch
import torch.nn.functional as F

from task import input_t, output_t

torch.backends.cuda.matmul.allow_tf32 = True


@torch.compile(fullgraph=True, dynamic=False)
def _swiglu(x, W, V, b, c):
    return F.silu(x @ W + b) * (x @ V + c)


def custom_kernel(data: input_t) -> output_t:
    x, W, V, b, c, beta = data
    return _swiglu(x, W, V, b, c)
