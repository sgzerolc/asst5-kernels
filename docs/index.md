# Docs Index

Navigation for the asst5-kernels project documentation. Each entry is a one-line
hook — open the file for the full doc.

**Target hardware:** local RTX 5070 Ti (Blackwell consumer, sm_120, 16 GB).
The course handout assumes H100 (sm_90 Hopper). We are *not* targeting H100
and are *not* submitting to the popcorn leaderboard — see
[`playbooks/local-dev-setup.md`](playbooks/local-dev-setup.md).

## Playbooks

| Doc | TL;DR |
| --- | --- |
| [local-dev-setup](playbooks/local-dev-setup.md) | How to install the toolchain and run `eval.py test/benchmark/profile` on this machine. |

## Subsystems

One per kernel actively being optimized. Add a new subdirectory when a new
kernel comes into scope.

| Kernel | TL;DR |
| --- | --- |
| [swiglu](subsystems/swiglu/README.md) | Fused Swish-gated MLP — `Swish(xW+b) ⊙ (xV+c)`. ✅ 12.307 ms (1.69× over ref) via `@torch.compile` + TF32 cuBLAS. |
| [histogram](subsystems/histogram/README.md) | Multi-channel histogram, `[1048576, 512] → [512, 256]`. |
| [flashattention](subsystems/flashattention/README.md) | Fused tiled SDPA, `(B,N,S,D)` fp16. Compute-bound; Triton kernel at 0.422/11.671 ms, ~1.05× faster than SDPA. |
| [rk4](subsystems/rk4/README.md) | 3-D heat equation, 8th-order Laplacian + 4-stage RK4, `(G,G,G)` fp32. ✅ CUDA kernel at 8.9/73.6/189.9 ms (200/400/550³), ~14×/20×/21× over PyTorch. Bandwidth-bound at 70–80 % DRAM. |
| [1d-occupancy-decoder](subsystems/1d-occupancy-decoder/README.md) | Roblox occupancy-decoder forward pass — 250 k queries cross-attend to 1024 latents (12 heads × 64), fp16. ✅ 16.4 ms, 1.60× over ref via `@torch.compile(max-autotune)` + qi_out ∘ c_q algebraic fold. |

## Conventions

| Doc | TL;DR |
| --- | --- |
| [style](conventions/style.md) | Coding conventions for kernel work — measure-before-optimize, bandwidth-floor-first, `uv run` verification, the `load_inline` stdout guard. |

## Lessons

| Doc | TL;DR |
| --- | --- |
| [bandwidth-vs-compute](lessons/bandwidth-vs-compute.md) | Roofline model — how to tell which ceiling a kernel hits and what cures help. Ridge ≈ 49 FLOPs/byte on this 5070 Ti. |
| [precision-vs-reference](lessons/precision-vs-reference.md) | A 1e-2 checker against a cuBLAS reference is a backend-equality constraint — Triton TF32 ≠ cuBLAS TF32 bit-pattern-wise at K~2000. |
| [docs-bootstrap](lessons/docs-bootstrap.md) | How and why this docs/ tree was set up — env discovery findings. |

## Completed tasks

| Doc | TL;DR |
| --- | --- |
| [histogram/optimize](subsystems/histogram/optimize.md) | ✅ 0.731 ms — 84× over PyTorch ref. Ladder: Triton naive → CUDA privatization → vectorized loads → occupancy fix. Bandwidth-bound at DRAM 84.5 % (v2's 67.7 % was a misdiagnosed latency-bound state). |
| [flashattention/optimize](subsystems/flashattention/optimize.md) | ✅ 0.422 / 11.671 ms (small / medium) — 3.09× / 3.88× over ref, ~1.05× faster than SDPA. Triton fused flash forward, tensor cores via `tl.dot`. Compute-bound at 75–82 % compute throughput. |
| [swiglu/optimize](subsystems/swiglu/optimize.md) | ✅ 12.307 ms — 1.69× over ref via `@torch.compile`: cuBLAS TF32 GEMMs at 95 % compute peak + Inductor-fused Triton epilogue at 87 % DRAM. Hand-written Triton dual-GEMM lost — see [`lessons/precision-vs-reference.md`](lessons/precision-vs-reference.md). |
| [rk4/optimize](subsystems/rk4/optimize.md) | ✅ 8.9/73.6/189.9 ms (200/400/550³) — ~14×/20×/21× over PyTorch. CUDA 8th-order stencil + RK4 driver, 1e-6 tolerance via exact-op-order replication. Bandwidth-bound at 70–80 % DRAM. Smem tiling was 1.4× *slower* and rejected. |
| [1d-occupancy-decoder/optimize](subsystems/1d-occupancy-decoder/optimize.md) | ✅ 16.41 ms — 1.60× over ref. `@torch.compile(max-autotune)` + algebraic fold of qi_out ∘ c_q (one fewer 250k × 768 × 768 matmul). All three dominant kernels at ≥95 % compute peak. |

## Benchmarks

Runtime snapshots and profile dumps land in `benchmarks/<kernel>/<date>.md`.
Empty until the first benchmark is recorded.
