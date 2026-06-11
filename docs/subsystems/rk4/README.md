# RK4 Subsystem

> **TL;DR:** 3-D heat equation, 8th-order radius-4 Laplacian + 4-stage RK4.
> 600³ fp32 input, 10 time steps. Tight `rtol = atol = 1e-6` checker.
> ✅ Custom CUDA kernel: **8.9 / 73.6 / 189.9 ms** at 200³ / 400³ / 550³ —
> ~14×/20×/21× over the PyTorch reference. Bandwidth-bound at 70-80 % DRAM
> on the stencil kernels.
>
> **Last touched:** 2026-06

## What it computes

```
∂u/∂t = α ∇²u            (3-D heat equation)
∇²u   ≈ Σ 8th-order central FD over x, y, z   (radius-4 stencil)
u_{n+1} = u_n + (Δt/6)(k1 + 2k2 + 2k3 + k4)    (classical RK4)
```

Each `k_i = α · ∇²(u_n + a_i·Δt·k_{i-1})`. Boundary cells (within 4 of any
edge) are not updated — Dirichlet BC, fixed to `u_0`.

- `u_0`: shape `(Nz, Ny, Nx) = (G, G, G)`, fp32.
- `α, hx, hy, hz`: 1-element fp32 tensors. `Δt = 0.05 / (α (1/hx² + 1/hy² + 1/hz²))`.
- `n_steps`: how many RK4 steps to take.
- Output: same shape as `u_0`.
- Checker: `rtol = atol = 1e-6` (`reference.py:181`). Very tight — bit-exact
  ordering of fp32 ops vs the reference is the operational requirement.

## Where the code lives

| File | Role |
| --- | --- |
| `problems/rk4/reference.py` | PyTorch baseline + correctness checker |
| `problems/rk4/task.py` | TestSpec / shape config |
| `problems/rk4/test_cases/test.txt` | Reference shape (600³, 10 steps) |
| `problems/rk4/test_cases/test_local.txt` | 200/400/550³ — local-fitting subset |
| `problems/rk4/templates/template.cu` | Submission skeleton |
| `problems/rk4/wrap_cuda_submission.py` | `.cu` → `load_inline` wrapper |
| `problems/rk4/submission.cu` | our CUDA kernel |
| `problems/rk4/submission.py` | inline-CUDA host wrapper |

## Test cases

| Name | grid | n_steps | peak mem during ref | Local? |
| --- | --- | --- | --- | --- |
| reference | 600³ | 10 | ~14 GB | **no — reference OOMs at 16 GB** |
| local-large | 550³ | 10 | 10.2 GB | yes (tight) |
| local-medium | 400³ | 10 | 3.9 GB | yes |
| local-small | 200³ | 10 | 0.5 GB | yes |

The PyTorch reference materialises ~15 intermediate `(G-8)³` tensors per
laplacian call. At 600³ that's >12 GB — exceeds the 16 GB card, and
`check_implementation` can't even verify locally. Local runs use
`test_local.txt`; the 600³ case is server-only.

## Baseline (PyTorch reference) — 2026-06, 5070 Ti

| grid | reference mean | notes |
| --- | --- | --- |
| 200³ | 129 ms | |
| 400³ | 1502 ms | |
| 550³ | 3971 ms | |
| 600³ | (OOM locally) | README extrapolation ≈ 1458 ms reported on an H100 |

## Status

- [x] `submission.cu` implements the fused stencil + RK4 epilogue
- [x] Correctness via `eval.py test` on `test_local.txt` (all three sizes,
  rtol/atol = 1e-6)
- [x] Benchmark recorded — see
  [`docs/benchmarks/rk4/2026-06.md`](../../benchmarks/rk4/2026-06.md)
- [x] Profile interpreted — bandwidth-bound at 70-80 % DRAM throughput

See [`optimize.md`](optimize.md) for the plan, work log (including the
shared-memory tiling experiment that was 1.4× *slower*), and debrief.
