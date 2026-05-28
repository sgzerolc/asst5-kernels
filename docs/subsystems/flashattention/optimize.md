# FlashAttention — Optimize

> **TL;DR:** ✅ Triton fused FlashAttention forward. **0.422 ms small /
> 11.671 ms medium** on the 5070 Ti — 3.09× / 3.88× over the reference and
> ~1.05× **faster than SDPA** on both. Compute-bound at 75–82 % compute
> throughput (DRAM 11 %); tensor cores via `tl.dot` + online softmax.
>
> **Last touched:** 2026-05

## Preparation

- **Read**:
  - `docs/index.md` — nav; no flashattention subsystem existed yet.
  - `docs/conventions/style.md` — measure-before-optimize, ~70 % bandwidth
    ceiling rule, verify through `eval.py`, `load_inline` stdout guard,
    document the failures, commit order doc → helper → feature → test.
  - `docs/playbooks/local-dev-setup.md` — `uv run` workflow, 5070 Ti specs
    (sm_120, 70 SMs, 16.6 GB), ncu setup.
  - `docs/lessons/bandwidth-vs-compute.md` — roofline; ridge ≈ 49 FLOP/byte.
  - `problems/flashattention/{reference,task}.py`, `test_cases/test.txt`,
    `templates/{template.py,template.cu,template_triton.py}`,
    `wrap_cuda_submission.py` — problem shape and the provided skeletons.
  - `problems/histogram/submission.py` — proven `load_inline` pattern.

- **Relevant history**:
  - `docs/subsystems/histogram/optimize.md` — histogram was **bandwidth**-bound;
    its lesson (always read achieved occupancy before declaring a wall) is the
    template for measuring, but the bottleneck class here is the opposite:
    attention is **compute**-bound on matmuls.
  - No prior attention work in the repo.

- **What the kernel computes**: `O = softmax(QK^T / sqrt(D)) V`, no mask
  (reference applies none). Q,K,V,O all `(B, N, S, D)` fp16. Checker tol
  `rtol=atol=1e-2` (`reference.py:78`).

- **Test shapes** (`test_cases/test.txt`):
  | Name | B | N | S | D | Local? |
  | --- | --- | --- | --- | --- | --- |
  | small | 1 | 64 | 1024 | 128 | yes |
  | medium | 2 | 64 | 4096 | 128 | yes (tight) |
  | large | 4 | 64 | 8192 | 128 | **no — reference checker OOMs** |

  The reference materializes the `B·N·S·S` scores matrix: large = 34 GB fp16,
  exceeds the 16 GB card. `check_implementation` runs `ref_kernel` to compare,
  so even a non-materializing kernel can't be *checked* locally on large.
  Local work uses `test_cases/test_local.txt` (small + medium); large is
  server-only.

- **Baselines measured through `eval.py benchmark` (2026-05, 5070 Ti)**:
  | Config | Reference (materialized softmax) | SDPA (flash backend) | SDPA speedup |
  | --- | --- | --- | --- |
  | small | 1.303 ms | 0.445 ms | 2.93× |
  | medium | 45.235 ms | 12.287 ms | 3.68× |

  (RTX 5090 numbers in the handout README: SDPA 0.23 / 6.3 ms — our card is
  ~2× slower, consistent.) **Reference = floor to beat; SDPA = strong target.**

- **Why tensor cores are non-negotiable**: large case ≈ 9 TFLOP across the two
  batched matmuls (QK^T + PV). The naive `template.cu` (1 thread per query
  token, fp32 CUDA cores) cannot approach SDPA. The win comes from a tiled,
  fused, tensor-core matmul with online softmax.

- **Plan (recommended: Triton primary)**:
  1. ✅ Baselines (done above).
  2. Implement Triton flash-attention forward in `submission.py` from the
     `template_triton.py` skeleton: BLOCK_M queries × BLOCK_N keys tiling,
     online softmax (running max + sum in fp32), `tl.dot` for both matmuls,
     D=128 in one block, **no causal mask**.
     → verify: `uv run python ../eval.py test test_cases/test_local.txt` passes.
  3. Benchmark small + medium → record mean/best ms, speedup vs reference & SDPA.
  4. Autotune BLOCK_M ∈ {64,128}, BLOCK_N ∈ {32,64,128}, num_warps, num_stages
     → re-benchmark, keep best.
  5. Profile (`eval.py profile`) → confirm tensor-core/occupancy; locate the gap
     to SDPA; apply the convention's stop rule rather than chasing PTX.
  6. Document: subsystem README, this work log (incl. dead-ends), benchmark
     snapshot, index row; commit doc → feat.

- **Alternative (fallback): hand-written CUDA WMMA/mma.** Authentic and higher
  learning value, but high effort and unlikely to beat Triton's tensor-core
  codegen on this timeline. Pursue only if hand-written CUDA is the explicit goal.

- **Risks / open questions**:
  - Triton 3.6.0 `tl.dot` fp16 on sm_120 (Blackwell consumer) — expected to
    work; if codegen breaks, fall back to block-size tuning or CUDA WMMA.
  - fp16 precision: accumulate softmax stats and PV in fp32 (tol 1e-2 is loose).
  - Local ceiling is medium; large is server-only (OOM in the checker).

## Execution Log

### Step 1: Baselines (done in Preparation)
- Reference 1.303 / 45.235 ms; SDPA 0.445 / 12.287 ms (small / medium).

### Step 2: Triton flash forward — first correct version
- Wrote `_attn_fwd` in `submission.py`: `make_block_ptr` tiles, K loaded
  transposed (logical (D,N)) so `tl.dot(q, k)` is QKᵀ directly, online softmax
  with fp32 `m_i`/`l_i`/`acc`, `p` cast to fp16 for the PV `tl.dot`, no mask.
  Fixed BLOCK_M=BLOCK_N=64, num_warps=4, num_stages=2.
- `eval.py test` → **pass** (both shapes, rtol/atol 1e-2).
- `eval.py benchmark` → small **0.606 ms**, medium **17.457 ms**. Beats the
  reference (2.15× / 2.59×), still ~1.4× behind SDPA. Result: success.

### Step 3: Autotune + exp2
- Added `@triton.autotune` (key=`N_CTX`) and switched `exp`→`exp2` by folding
  `1/ln2` into the score scale (exp2 is a hardware instruction).
- → small **0.422 ms**, medium **11.671 ms** — **crossed SDPA** (1.05× faster).
- Autotune winner for both shapes: **BLOCK_M=128, BLOCK_N=32, warps=4, stages=2**.
- Pruned the 36-config sweep to 8 (winner + neighbours) for cheaper first-call
  cost while leaving room for the server-only N_CTX=8192 to retune.

### Step 4: Profile (ncu, small, `_attn_fwd`)
- Compute_Throughput **75–82 %**, DRAM **11–12 %**, L2 hit **78–88 %**.
- Compute-bound and well-utilized → applied the stop rule.

### Unexpected
- **`_RCP_LN2` as a module global broke compilation.** Referencing a Python
  module-level float inside `@triton.jit` raised `CompilationError` pointing at
  the use site. Fix: inline the literal `1.4426950408889634`. Removed the now-
  unused global.
- **H100 tutorial config is wrong for this card.** The canonical Triton flash
  config (BM128/BN64, stages 3–4) lost to BN=32/stages=2 here — limited smem /
  occupancy on consumer Blackwell. Autotune found it; intuition would not have.
- **Local ceiling is medium.** The large case can't even be *verified* locally:
  `check_implementation` runs the materializing reference (34 GB scores) → OOM.

## Debrief

- **Outcome**: ✅ Working Triton FlashAttention forward at **0.422 ms / 11.671 ms**
  (small / medium), **3.09× / 3.88×** over the reference and **~1.05× faster than
  PyTorch SDPA** on both — verified through `eval.py` at rtol/atol 1e-2.
- **Pitfalls encountered**:
  - Triton `@jit` can't read arbitrary module globals → inline numeric constants.
  - Large case is server-only (checker OOM), so local tuning is blind to it; the
    shipped autotune set keeps neighbours so the server can retune.
- **Lessons learned**:
  - Attention is **compute-bound**: the win came from tensor cores (`tl.dot`) +
    fused online softmax, not memory tricks. The residual ~20 % is softmax
    (`exp2`/max/sum) interleaved with the mma pipeline — inherent.
  - **Re-tune block sizes per GPU.** Consumer Blackwell (sm_120) prefers smaller
    key tiles and shallow pipelining than the H100 tutorial — echoes the
    histogram occupancy lesson and the playbook's "re-measure on this card."
    Recorded as a worked example in
    [`lessons/bandwidth-vs-compute.md`](../../lessons/bandwidth-vs-compute.md).
- **Follow-ups**:
  - Server-only: validate + benchmark large (4,64,8192,128); autotune will pick
    its own config from the shipped neighbour set.
  - Optional learning rung: a hand-written CUDA WMMA version for comparison
    (the deferred alternative from the plan).
