# FlashAttention Subsystem

> **TL;DR:** Fused, tiled scaled-dot-product attention —
> `O = softmax(QK^T / sqrt(D)) V` — computed block-by-block with online
> softmax so the `S×S` scores matrix is never materialized. Test shape is
> `(B, N, S, D)` fp16. **Compute-bound** on two matmuls (opposite of the
> bandwidth-bound histogram). ✅ Triton kernel at **0.422 ms / 11.671 ms**
> (small / medium) — ~1.05× faster than SDPA. See [`optimize.md`](optimize.md).
>
> **Last touched:** 2026-05

## What it computes

For each `(batch, head)` and each query row:

```
O = softmax( Q·Kᵀ / sqrt(D) ) · V
```

- Inputs `Q, K, V`: shape `(batch, num_heads, seq_len, head_dim)`, fp16.
- Output `O`: same shape. No attention mask (the reference applies none).
- Checker: `rtol = atol = 1e-2` (`reference.py:78`) — generous, so fp16
  matmul with fp32 accumulation is fine.

### Reference test cases (`test_cases/test.txt`)

| Name | B | N | S | D | scores (fp16) | Local? |
| --- | --- | --- | --- | --- | --- | --- |
| small | 1 | 64 | 1024 | 128 | 0.13 GB | yes |
| medium | 2 | 64 | 4096 | 128 | 4.29 GB | yes (tight) |
| large | 4 | 64 | 8192 | 128 | 34.4 GB | **no — checker OOMs at 16 GB** |

`check_implementation` runs the materializing `ref_kernel` to compare, so the
large case can't even be *verified* locally regardless of our kernel. Local
runs use `test_cases/test_local.txt` (small + medium). Large is server-only.

### Reference shape (PyTorch)

`reference.py`'s `ref_kernel` is the textbook O(N²) path: `matmul → softmax →
matmul`, materializing the full `B·N·S·S` scores tensor. The `template.py`
"PyTorch FlashAttention" baseline is just `F.scaled_dot_product_attention`,
which dispatches to a tensor-core flash kernel.

## Where the code lives

| File | Role |
| --- | --- |
| `problems/flashattention/reference.py` | PyTorch baseline + correctness checker |
| `problems/flashattention/task.py` | TestSpec / shape config |
| `problems/flashattention/test_cases/test.txt` | All three shapes (incl. large) |
| `problems/flashattention/test_cases/test_local.txt` | small + medium (local) |
| `problems/flashattention/templates/template.py` | SDPA one-liner baseline |
| `problems/flashattention/templates/template_triton.py` | Triton skeleton |
| `problems/flashattention/templates/template.cu` | Naive 1-thread/token CUDA |
| `problems/flashattention/wrap_cuda_submission.py` | `.cu` → `load_inline` wrapper |
| `problems/flashattention/submission.py` | our implementation |

## Baselines (5070 Ti, `eval.py benchmark`, 2026-05)

| Config | Reference | SDPA (flash) | SDPA speedup |
| --- | --- | --- | --- |
| small | 1.303 ms | 0.445 ms | 2.93× |
| medium | 45.235 ms | 12.287 ms | 3.68× |

Reference is the floor to beat; SDPA is the strong target to close on.

## Status

- [x] `submission.py` implements a fused Triton flash kernel (online softmax,
  `tl.dot`, autotuned block sizes)
- [x] Correctness pass via `eval.py test` on `test_local.txt`
- [x] Benchmark recorded — see [`docs/benchmarks/flashattention/2026-05.md`](../../benchmarks/flashattention/2026-05.md)
- [x] Profile interpreted — compute-bound at 75–82 % compute throughput, DRAM 11 %

Final: **0.422 ms / 11.671 ms** (small / medium), 3.09× / 3.88× over the
reference and ~1.05× faster than SDPA. See [`optimize.md`](optimize.md) for the
plan, work log, and debrief.
