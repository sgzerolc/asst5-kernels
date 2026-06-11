# 1D Occupancy Decoder — Optimize

> **TL;DR:** ✅ **16.406 ms** — **1.60× over the PyTorch reference**
> (26.37 ms) at rtol/atol = 1e-2. `@torch.compile(max-autotune)` over a
> direct functional pipeline, plus an algebraic fold of two consecutive
> linears (qi_out ∘ c_q) into a single matmul (saves ~3 ms — one 250 k ×
> 768 × 768 GEMM). Compute-bound: SDPA + two 250 k × 768 × 768 GEMMs all
> at ≥ 95 % compute throughput.
>
> **Last touched:** 2026-06

## Preparation

- **Read**:
  - `docs/conventions/style.md` — measure-before-optimize, stop at the
    ceiling, commit order doc → feat.
  - `docs/playbooks/local-dev-setup.md` — `uv run`, ncu setup.
  - `docs/lessons/precision-vs-reference.md` — checkers tighter than the
    matmul backend's drift become backend-equality constraints (here:
    1e-2 is loose, so any cuBLAS/Triton tf16 path is fine).
  - `docs/subsystems/swiglu/optimize.md` — established the
    `@torch.compile` default-mode pattern (keeps ATen matmuls, fuses
    epilogues with Inductor).
  - `docs/subsystems/flashattention/optimize.md` — established the
    `tl.dot`-based attention kernel; not directly reusable here (built for
    self-attention, not cross-attention shapes).
  - `problems/1d-occupancy-decoder/{model,reference,task}.py`,
    `test_cases/test.txt`, `templates/template.py`,
    `wrap_cuda_submission.py`.

- **Relevant history**:
  - `docs/subsystems/swiglu/optimize.md` — `@torch.compile` won there
    against hand-written Triton. Same pattern likely applies here.

- **Workload analysis** (fp16, B=1, L=250 000, S=1024, D=768, H=12, Hd=64):
  - `query_in.in_layer` (3 → 768): ~0.6 GFLOP — negligible.
  - `query_in.out_layer` (768 → 768): ~147 GFLOP.
  - `c_q`, `c_proj`: ~147 GFLOP each — same workload as `qi_out`.
  - SDPA: QK^T + softmax + PV ≈ 786 GFLOP.
  - `out_proj` (768 → 1): ~0.2 GFLOP — negligible.
  - Total ≈ 1.2 TFLOP. At ~200 TFLOPS effective fp16 on this 5070 Ti,
    theoretical floor ≈ 6 ms (compute). Memory traffic ≈ 3-5 GB, so
    bandwidth floor ≈ 4-6 ms. Realistic target: **15-25 ms.**

- **Plan**:
  1. Direct functional pipeline in `submission.py` — skip the reference's
    per-call `nn.Module` rebuild. → verify: `eval.py test` passes,
    benchmark.
  2. `@torch.compile(default)` — Inductor fuses epilogues around ATen
    GEMMs. → benchmark.
  3. Try `mode="max-autotune"` (Triton matmul kernels). Risk: TF16
    precision drift, but the 1e-2 tolerance is loose enough that it
    likely passes here (unlike swiglu's fp32/cuBLAS at K=2048).
    → benchmark.
  4. Algebraic fold: `qi_out ∘ c_q` (two linears with no nonlinearity
    between them) → one matmul. Pre-compute and cache by data-pointer.
  5. Profile → confirm all big kernels at compute peak; apply the
    stop rule.
  6. Document: README, this log, benchmark snapshot, index. Commit
    doc → feat.

- **Risks / open questions**:
  - The flash-attention kernel for L=250 000 (very tall query) vs S=1024
    (short key) is an unusual aspect ratio; SDPA might dispatch a
    suboptimal config. If so, we can't easily replace it — the
    flashattention submission was written for self-attention.

## Execution Log

### Step 1: Direct functional pipeline
- Replaced the reference's per-call `OneDOccupancyDecoder()` constructor +
  16 weight `.copy_()` calls with direct `F.linear` / `F.silu` /
  `F.scaled_dot_product_attention` / `F.layer_norm` calls in
  `submission.py`. The reference creates a new model object every
  `ref_kernel(data)` — that's a few ms of Python/torch overhead we avoid.
- `eval.py test` → pass. `eval.py benchmark` → **25.02 ms** (ref 26.37 ms;
  1.05× — basically just saving the model-construction overhead).

### Step 2: `@torch.compile` (default mode)
- Wrapped the pipeline in `@torch.compile(fullgraph=True, dynamic=False)`.
- → **20.81 ms** (1.27× over ref). Inductor fuses LN with `c_proj`'s bias
  add and the `out_proj` epilogue; ATen handles the big matmuls.

### Step 3: Drop the LN's explicit fp32 upcast
- Reference does `super().forward(input.float()).type_as(input)`. Tried
  `F.layer_norm(y, [D], eps=1e-6)` directly (no `.float()`): PyTorch's LN
  already accumulates reductions in fp32 internally, so the explicit
  upcast just paid 768 MB of bandwidth for no precision win.
- → 20.81 → ~20.8 ms (no measurable change once compiled — Inductor was
  probably folding it anyway). Cleaner, kept it.

### Step 4: `mode="reduce-overhead"` (CUDA graphs)
- → **21.59 ms** — *slightly worse*. The launch overhead between kernels
  is small compared with the 10 ms of SDPA + 7 ms of matmuls; CUDA-graph
  capture costs more than it saves at this scale.

### Step 5: `mode="max-autotune"`
- → **19.44 ms** (1.36× over ref). Inductor swaps in Triton matmul
  kernels that win marginally over ATen for these shapes. The fp16 +
  1e-2 tolerance absorbs the Triton-vs-cuBLAS rounding drift (unlike
  swiglu's fp32/1e-2 + K=2048 case).

### Step 6: Algebraic qi_out ∘ c_q fold
- `q_out = F.linear(silu(q_in), w_qo, b_qo)` followed by
  `qx = F.linear(q_out, w_cq, b_cq)` — no nonlinearity between. Fold:

  ```
  F.linear(F.linear(z, w_qo, b_qo), w_cq, b_cq)
    = z @ (w_cq @ w_qo).T + (b_qo @ w_cq.T + b_cq)
    = F.linear(z, w_cq @ w_qo, F.linear(b_qo, w_cq, b_cq))
  ```

  Eliminates one 250 k × 768 × 768 matmul (~3 ms). Composed weights are
  cached on first call (`(w_qo, b_qo, w_cq, b_cq).data_ptr()` key); the
  matmul amortises to zero across the benchmark loop.
- → **16.41 ms** (1.60× over ref).

### Step 7: Profile (ncu)
- `flash_fwd_kernel` (SDPA): **10.34 ms, 95.4 % compute throughput** —
  saturated.
- Fused `qi_out ∘ c_q + silu`: **3.74 ms, 96.5 % compute** — saturated.
- `c_proj` matmul: **3.65 ms, 99.0 % compute** — saturated.
- LN-fused kernel: 0.98 ms at 86 % DRAM (bandwidth-bound).
- `out_proj` fused: 0.51 ms at 87 % DRAM.

- All three dominant matmuls are at compute peak; the small epilogue
  kernels are at DRAM peak. There's no remaining headroom on either
  ceiling. **Apply the stop rule** at 16.41 ms.

## Debrief

- **Outcome**: ✅ **16.406 ms — 1.60× over the PyTorch reference** at
  rtol/atol = 1e-2. The win came from (a) avoiding the reference's
  per-call `nn.Module` rebuild, (b) Inductor fusion via
  `@torch.compile(max-autotune)`, and (c) an algebraic fold that
  eliminates one 250 k × 768 × 768 matmul.
- **Pitfalls encountered**:
  - **`mode="reduce-overhead"` is a regression here.** With ~17 ms of
    compute across just a handful of kernels, the CUDA-graph capture
    overhead outweighs the launch savings. The same flag won swiglu
    nothing either — broadly, CUDA graphs help when launch is a large
    fraction of total time, which is rarely the case for compute-bound
    workloads on Blackwell.
  - **Forgetting that the reference rebuilds the network** is easy when
    you read it as just "the math". The construction itself is a few ms
    of free win for any kernel that just does the math directly.
- **Lessons learned**:
  - **Algebraic fusion across linear layers is cheap and effective when
    the topology allows.** Two consecutive linears with no nonlinearity
    between them compose into one. Cache the composition by
    `data_ptr()` keys when the weights are constants across a benchmark
    loop.
  - **`max-autotune` is safe when the checker is loose.** swiglu lost
    correctness with `max-autotune` at fp32 + 1e-2 + K=2048; here at
    fp16 + 1e-2 + the same K, Triton-vs-cuBLAS rounding drift stays
    well under tolerance. **Tolerance × dtype × K-depth** determines
    whether the swap is safe.
  - **Compute-peak on 95 %+ of the kernel time = stop signal.** No
    second-order optimisation pays off when the dominant kernels are
    already saturated. Anything further would need a different
    *algorithm* (e.g., lower precision in attention, sparse attention),
    not a better kernel.
- **Follow-ups**:
  - Could write a custom flash-attention kernel for the cross-attention
    aspect ratio (L ≫ S) — but the existing `flash_fwd_kernel` is
    already at 95 % compute peak, so absolute headroom is small.
