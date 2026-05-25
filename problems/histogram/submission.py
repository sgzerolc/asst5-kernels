import os
import sys

# eval.py's PopcornOutput takes fd 1 and sets it non-inheritable, so the
# spawn worker starts with sys.stdout/stderr = None. load_inline's ninja
# subprocess explodes on that. Re-bind to /dev/null before importing it.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

import torch
from torch.utils.cpp_extension import load_inline

from task import input_t, output_t


_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

// v2: vectorized uint8 loads (uint32_t = 4 bytes/thread) + larger BLOCK_C
//     so each warp's transaction approaches a full 128-byte cache line.
constexpr int BLOCK_C         = 64;          // channels / block; smem = 64*256*4 = 64 KB
constexpr int VEC             = 4;           // bytes / load
constexpr int THREADS_PER_ROW = BLOCK_C / VEC;   // = 16
constexpr int THREADS         = 256;
constexpr int ROWS_PER_ITER   = THREADS / THREADS_PER_ROW;   // = 16

__global__ void hist_priv_kernel(
    const uint8_t* __restrict__ array,   // [L, C], row-major
    int32_t*       __restrict__ out,     // [C, num_bins]
    int L, int C, int num_bins
) {
    extern __shared__ int32_t smem[];    // [BLOCK_C, num_bins]

    const int c_base   = blockIdx.x * BLOCK_C;
    const int t        = threadIdx.x;
    const int col_lane = t % THREADS_PER_ROW;     // 0..15
    const int row_lane = t / THREADS_PER_ROW;     // 0..15
    const int c_off0   = col_lane * VEC;          // first channel for this thread
    const int n_smem   = BLOCK_C * num_bins;

    for (int i = t; i < n_smem; i += THREADS) smem[i] = 0;
    __syncthreads();

    const int rows_per_block = (L + gridDim.y - 1) / gridDim.y;
    const int l_start = blockIdx.y * rows_per_block;
    const int l_end   = min(l_start + rows_per_block, L);

    const bool channels_in_range = (c_base + c_off0 + VEC - 1) < C;

    if (channels_in_range) {
        for (int l = l_start + row_lane; l < l_end; l += ROWS_PER_ITER) {
            // 4-byte aligned load: c_base is multiple of 64, c_off0 is multiple of 4,
            // C=512 is multiple of 4 ⇒ &array[l*C + c_base + c_off0] is uint32-aligned.
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                &array[l * C + c_base + c_off0]);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                uint8_t v = (uint8_t)((packed >> (k * 8)) & 0xFFu);
                atomicAdd(&smem[(c_off0 + k) * num_bins + v], 1);
            }
        }
    } else {
        // tail: scalar loop for channels that fall off the end of C
        for (int l = l_start + row_lane; l < l_end; l += ROWS_PER_ITER) {
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                int c = c_base + c_off0 + k;
                if (c < C) {
                    uint8_t v = array[l * C + c];
                    atomicAdd(&smem[(c_off0 + k) * num_bins + v], 1);
                }
            }
        }
    }
    __syncthreads();

    for (int i = t; i < n_smem; i += THREADS) {
        int dc = i / num_bins;
        int b  = i % num_bins;
        int gc = c_base + dc;
        if (gc < C) {
            int32_t cnt = smem[i];
            if (cnt > 0) atomicAdd(&out[gc * num_bins + b], cnt);
        }
    }
}

torch::Tensor histogram_priv(torch::Tensor array, int64_t num_bins) {
    TORCH_CHECK(array.is_cuda(), "array must be CUDA");
    TORCH_CHECK(array.dtype() == torch::kUInt8, "array must be uint8");
    TORCH_CHECK(array.is_contiguous(), "array must be contiguous");

    const int L = array.size(0);
    const int C = array.size(1);
    const int B = (int)num_bins;

    auto out = torch::zeros({C, B},
        torch::dtype(torch::kInt32).device(array.device()));

    const int grid_x = (C + BLOCK_C - 1) / BLOCK_C;
    const int grid_y = 16;     // tuned: y={8,16}≈0.86 ms (flat optimum); y=32→0.87; y=64→0.90.
    dim3 grid(grid_x, grid_y);
    const size_t smem_bytes = (size_t)BLOCK_C * B * sizeof(int32_t);

    // 64 KB > the 48 KB default smem limit per block — opt in.
    static bool s_attr_set = false;
    if (!s_attr_set) {
        cudaFuncSetAttribute(
            hist_priv_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smem_bytes);
        s_attr_set = true;
    }

    hist_priv_kernel<<<grid, THREADS, smem_bytes>>>(
        array.data_ptr<uint8_t>(),
        out.data_ptr<int32_t>(),
        L, C, B
    );
    return out;
}
"""

_CPP_SRC = "torch::Tensor histogram_priv(torch::Tensor array, int64_t num_bins);"


_mod = load_inline(
    name="hist_priv_inline",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["histogram_priv"],
    verbose=False,
    extra_cuda_cflags=["-O3"],
)


def custom_kernel(data: input_t) -> output_t:
    array, num_bins = data
    return _mod.histogram_priv(array, num_bins)
