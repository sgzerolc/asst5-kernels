# SwiGLU Subsystem

> **TL;DR:** Fused activation `Swish(xW + b) ⊙ (xV + c)` mapping
> `[B, S, in] → [B, S, hidden]`, fp32. ✅ **12.307 ms — 1.69× over the
> reference**. Two cuBLAS TF32 GEMMs (95 % compute peak) + one Inductor-fused
> Triton epilogue (87 % DRAM peak). Hand-written Triton dual-GEMM lost to
> cuBLAS — see [`optimize.md`](optimize.md).
>
> **Last touched:** 2026-06

## What it computes

```
SwiGLU(x, W, V, b, c, beta) = Swish(xW + b) ⊙ (xV + c)
where Swish(x) = x * sigmoid(beta * x)
```

- `x`: `[B, S, in_features]`
- `W`, `V`: `[in_features, hidden_size]`
- `b`, `c`: `[hidden_size]`
- `beta`: scalar (always 1.0 in the test)

Output: `[B, S, hidden_size]`. fp32 throughout. Checker
`rtol = atol = 1e-2` (`reference.py:77`).

Structurally two GEMMs sharing the same `x`, followed by an elementwise
gate. With beta=1, `Swish == F.silu`.

## Where the code lives

| File | Role |
| --- | --- |
| `problems/swiglu/reference.py` | PyTorch baseline + correctness checker |
| `problems/swiglu/task.py` | TestSpec / shape config |
| `problems/swiglu/test_cases/test.txt` | Shapes used by `eval.py` |
| `problems/swiglu/templates/template.py` | Submission skeleton |
| `problems/swiglu/templates/template.cu` | Submission skeleton (CUDA) |
| `problems/swiglu/submission.py` | our implementation |

## Test shape (`test_cases/test.txt`)

```
batch_size: 256; in_features: 2048; hidden_size: 4096; seed: 8846; seq: 64
```

`M = B*S = 16384`, `K = 2048`, `N = 4096`. Two GEMMs ≈ 550 GFLOP total,
AI ≈ 1200 FLOP/byte → **compute-bound**.

## Baseline (2026-06, RTX 5070 Ti)

| Config | mean | notes |
| --- | --- | --- |
| Reference (`ref_kernel`, fp32 cuBLAS) | 20.815 ms | floor to beat |
| **Submission (`@torch.compile` + TF32)** | **12.307 ms** | 1.69× over reference |

## Status

- [x] `submission.py` implements TF32-enabled `F.silu(x@W+b) * (x@V+c)` under
  `@torch.compile(fullgraph=True)` — cuBLAS for the GEMMs, Inductor-fused
  Triton kernel for the silu/multiply/store epilogue.
- [x] Correctness pass via `eval.py test`
- [x] Benchmark recorded — see
  [`docs/benchmarks/swiglu/2026-06.md`](../../benchmarks/swiglu/2026-06.md)
- [x] Profile interpreted — compute-bound at 95 % compute throughput on the
  GEMMs; epilogue bandwidth-bound at 87 % DRAM

See [`optimize.md`](optimize.md) for the plan, work log (including the failed
hand-written Triton dual-GEMM path), and debrief.
