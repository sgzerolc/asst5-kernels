import os
import sys

# eval.py's PopcornOutput takes fd 1 non-inheritable, so the spawn worker
# starts with sys.stdout = None. load_inline's ninja subprocess crashes on
# that — re-bind to /dev/null before importing torch.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline

from task import input_t, output_t

_CUDA_SRC = (Path(__file__).parent / "submission.cu").read_text()
_CPP_SRC = (
    "torch::Tensor custom_kernel("
    "torch::Tensor u0, double alpha, double hx, double hy, double hz, "
    "int64_t n_steps);"
)

# -fmad=false: stop nvcc fusing multiply-add into FMA. The reference computes
# `acc + c*x` as two separate ops (one rounding each); FMA only rounds once,
# so the bit patterns diverge and the 1e-6 checker fails on small-magnitude
# cells. -O3 doesn't re-enable FMA after this flag.
_mod = load_inline(
    name="rk4_inline",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["custom_kernel"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


def custom_kernel(data: input_t) -> output_t:
    u0, alpha, hx, hy, hz, n_steps = data
    # generate_input returns alpha/hx/hy/hz as 1-element fp32 tensors;
    # .item() gives a Python float (= the fp32 value losslessly).
    if torch.is_tensor(alpha):
        alpha = alpha.item()
    if torch.is_tensor(hx):
        hx = hx.item()
    if torch.is_tensor(hy):
        hy = hy.item()
    if torch.is_tensor(hz):
        hz = hz.item()
    return _mod.custom_kernel(u0.contiguous(), alpha, hx, hy, hz, int(n_steps))
