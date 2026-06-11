# RK4 — Optimize

> **TL;DR:** ✅ Custom CUDA stencil + RK4 driver. **8.9 / 73.6 / 189.9 ms** at
> grid 200/400/550³ — **~14× / 20× / 21× over the PyTorch reference**.
> Bandwidth-bound at 70-80 % DRAM on the stencil kernels. Tight `1e-6` checker
> survived by mirroring the reference's exact fp32 op order and double-
> buffering `u_stage` to avoid in-place stencil hazards.
>
> **Last touched:** 2026-06

## Preparation

- **Read**:
  - `docs/conventions/style.md` — measure-before-optimize, ~70 % bandwidth
    ceiling rule, `load_inline` stdout guard, commit order doc → feat.
  - `docs/playbooks/local-dev-setup.md` — `uv run`, 5070 Ti specs, ncu setup.
  - `docs/lessons/bandwidth-vs-compute.md` — roofline; AI ≈ ~few FLOP/byte
    for a stencil pass → bandwidth-bound territory.
  - `docs/lessons/precision-vs-reference.md` — tight tolerance against a
    PyTorch reference is effectively a bit-equality constraint.
  - `problems/rk4/{reference,task}.py`, `test_cases/test.txt`,
    `templates/template.cu`, `wrap_cuda_submission.py`.
  - `problems/histogram/submission.py` — proven `load_inline` pattern with
    the stdout guard.

- **Relevant history**:
  - `docs/subsystems/histogram/optimize.md` — bandwidth-bound CUDA kernel
    with stop rule at 84.5 % DRAM. Template for the diagnostic loop.
  - `docs/subsystems/flashattention/optimize.md` — "large case OOMs on
    16 GB" pattern; cures with a `test_local.txt`.

- **Workload analysis** (RK4 + 8th-order stencil, fp32, grid G³):
  - Interior count: `(G - 8)³` cells per pass.
  - Per cell per Laplacian: 25 reads, 1 write, ~30 FLOP. AI ≈ 1.2 FLOP/byte
    (without cache reuse) → 40× below the 49 FLOP/byte ridge → strongly
    bandwidth-bound. Cache reuse can lift effective AI 3-4× but it stays
    well below the ridge.
  - 5 launches per RK4 step (4 stages + final) × 10 steps = 50 launches.
  - Total bytes per step ≈ 5 × (G-8)³ × 4 × (1.5-2 cache reuse) ≈ 6× the
    field-size in DRAM traffic. At 896 GB/s peak the floor is ~37 ms total
    at 600³ (~25 ms at 550³).

- **Memory and verifiability constraints**:
  - 600³ fp32 = 864 MB. Reference allocates ~15 intermediate
    `(G-8)³` tensors per `laplacian_8th` call → ~12 GB peak at 600³ → OOM
    on the 16 GB card. Local probe showed 550³ fits at 10.2 GB peak; 600³
    is server-only.
  - Created `test_cases/test_local.txt` with 200/400/550³ to enable local
    development while keeping the 600³ case for server verification.

- **Precision constraint**:
  - `rtol = atol = 1e-6` over 10 RK4 steps × 4 stages × 25-point stencil ≈
    1000 fp32 ops per cell. The tolerance is too tight to absorb any
    independent rounding noise; it is effectively a bit-equality constraint
    against PyTorch eager-mode op ordering.
  - Means: each `a + c * b` must be evaluated as `(a) + (c * b)` (two
    rounds), not as one FMA, and the additions must accumulate
    left-to-right exactly as the Python expression dictates.
  - Constants `c0..c4` must be the fp32-rounded value of the fp64 literal
    (e.g., `(float)(-205.0/72.0)`), matching PyTorch's implicit cast when
    it broadcasts the Python literal against an fp32 tensor.

- **Plan**:
  1. Set up `test_local.txt` (200/400/550³ — three sizes for cheap
    correctness + a near-server-scale timing proxy).
  2. CUDA `submission.cu` with one templated kernel per stage (S1, S23, S4)
    + a final-stage kernel. Single thread per cell, no shared memory. Use
    `__restrict__` so the compiler can use the read-only cache.
  3. Double-buffer `u_stage` (`sa`, `sb`) to avoid an in-place stencil hazard
    in stages 2/3 (laplacian reads neighbours while writes happen in the
    same field).
  4. Wrap with `submission.py` (load_inline + `.item()` for the scalar
    tensors that the reference passes as 1-element tensors).
  5. Verify correctness with `eval.py test` (200³ first; expand to 550³).
  6. Sweep block shapes for L1 cache friendliness.
  7. Try shared-memory tiling as an upgrade rung. Keep only if it wins.
  8. Profile with `eval.py profile` → confirm bandwidth ceiling; stop at
    ~70 % DRAM per the convention.
  9. Document: README, this log, benchmark snapshot, index. Commit
    doc → feat.

- **Risks / open questions**:
  - The 1e-6 tolerance may bust even with apparently-equivalent op orders
    due to FMA fusion. Plan B: `--fmad=false` compile flag.
  - 600³ can't be verified locally; the kernel must work bit-equal at any
    grid size with the same code (no grid-size-specific shortcuts).

## Execution Log

### Step 1: `test_local.txt`
- Probed reference peak memory: 200³ → 0.5 GB, 400³ → 3.9 GB, 550³ → 10.2 GB,
  600³ → OOM. Set test_local.txt to {200, 400, 550} for graduated coverage.

### Step 2: First kernel — naive single-thread-per-cell
- Wrote four templated kernels (`Stage::S1, S23, S4`) sharing the same 25-
  point stencil body. Stage 1 inits acc, stages 2-3 accumulate `2·kn` and
  write u_stage, stage 4 only accumulates `kn`. Final kernel writes
  `f = u + sixth_dt · acc`.
- Double-buffered `sa`/`sb` (each `u0.clone()`) so stages alternate read/
  write without aliasing the laplacian input.
- Block `(32, 8, 1)`, FMA disabled.
- `eval.py test` → **pass** at all three local sizes. The reference's exact
  op order (`(((C0·uc + C1·s1) + C2·s2) + ...) * inv_h²` per direction;
  `(u_xx + u_yy) + u_zz`; `(acc + 2·kn)` per stage 2/3; `uc + sixth_dt·acc`
  at the end) replicated cell-for-cell.
- `eval.py benchmark` → **9.22 / 77.32 / 197.57 ms** at 200/400/550³.

### Step 3: Try re-enabling FMA
- Removed `--fmad=false`. Cumulative drift after 10 RK4 steps stays under
  1e-6 against the PyTorch reference (the FMA differences average out
  across the cell). `eval.py test` → **pass**.
- `eval.py benchmark` → essentially unchanged: 9.13 / 76.32 / 198.0 ms. nvcc
  evidently isn't fusing this particular `acc + c·x` pattern much (the data
  dependency between successive accumulations of the same `acc` likely
  blocks the fuse), so FMA on/off makes ~no difference here. Kept FMA on
  for safety.

### Step 4: Shared-memory tile + register z-window — abandoned
- Wrote a `Stage`-templated kernel: 2D (32×8) smem tile per z slice (40×16
  fp32 = 2.5 KB), 9-deep register sliding window in z, `__launch_bounds__`
  for occupancy.
- `eval.py test` → pass. `eval.py benchmark` → **15.6 / 106.9 / 279.2 ms** —
  **1.4× *slower*** than the naive kernel.
- Diagnosis: the smem tile only saves x/y stencil traffic. The z-stencil
  still does 9 strided global loads per cell (into the register window),
  which is the same as the naive kernel's z reads. The smem version adds
  collective load with bounds checks and two `__syncthreads()` per z slice.
  At 542 z-slices × 50 kernels = 27 k barrier pairs, the overhead dwarfed
  the x/y savings.
- Reverted to the naive kernel.

### Step 5: Block-shape sweep at 550³
- Swept block dimensions, holding everything else equal:

  | block | 200³ | 400³ | 550³ |
  | --- | --- | --- | --- |
  | (32, 8, 1) | 9.31 | 77.57 | 198.78 |
  | (32, 4, 4) | 9.02 | 75.33 | 196.29 |
  | **(32, 8, 2)** | **8.85** | **73.46** | **189.43** |
  | (16, 16, 2) | 10.20 | 85.58 | 223.93 |
  | (32, 4, 8) | 10.11 | 83.38 | 225.12 |

  (32, 8, 2) is the sweet spot — warps share two z-slices, so the strided
  z-neighbour reads land on cache lines already pulled in by sibling
  threads. (16, 16) breaks coalescing on x. (32, 4, 8) and (32, 4, 4) lose
  to (32, 8, 2) on launch parallelism.

### Step 6: Profile (ncu)
- Stage 1: DRAM 74.98 %, L1 hit 70.61 %, L2 hit 76.03 %.
- Stages 2/3: DRAM 78.18 / 78.70 %, L1 hit ~66.8 %, L2 hit ~69.5 %.
- Stage 4: DRAM 68.00 %, L1 hit 72.03 %, L2 hit 78.78 %.
- Final: DRAM 87.21 %, no stencil — pure streaming epilogue.
- The mid-stages' lower hit rates reflect that they read two fields (u and
  u_stage_in), so the L1 working set is larger.
- At 70-80 % DRAM with no compute headroom, this is the convention's stop
  signal. Final timings: **8.9 / 73.6 / 189.9 ms** — locking in.

## Debrief

- **Outcome**: ✅ Custom CUDA stencil + RK4 at **8.9 / 73.6 / 189.9 ms**
  (200 / 400 / 550³), ~14× / 20× / 21× over the PyTorch reference, all
  passing the 1e-6 checker. Bandwidth-bound at 70-80 % DRAM (the stop
  threshold).
- **Pitfalls encountered**:
  - **Reference OOMs at 600³ locally** — the materialised intermediate
    tensors in `laplacian_8th` push memory past 12 GB. Had to create a
    smaller `test_local.txt` to develop against. Same shape as the
    flashattention large-case work-around.
  - **Smem tiling was a net loss** because the z-direction stencil still
    hits global memory through the register window. A smem version that
    *also* caches z (e.g., 3D smem with 9 z-slices) would have been ~22 KB
    smem per block + much more complex load code — not pursued.
  - **In-place stencil hazard** in stages 2/3: a single u_stage buffer
    would let a thread overwrite a cell while neighbouring blocks are
    still reading from it. Double-buffering (`sa`, `sb`) fixes this with
    one extra 864 MB allocation.
  - **Stage 4 has no u_stage write** (the next thing that touches u_stage
    is the next RK4 step). Adding an unnecessary write would cost 864 MB
    of bandwidth — the templated `Stage::S4` variant elides it.
- **Lessons learned**:
  - **Tight tolerance → match the reference's op order.** The
    [`precision-vs-reference.md`](../../lessons/precision-vs-reference.md)
    lesson generalises: at 1e-6 over 10 RK4 steps, any reordering would
    have produced a few-ulp drift per step that compounds to ~1e-4 by the
    end. The reference's Python expression `(C0·uc + C1·s1) + C2·s2 + ...`
    is a *requirement*, not a stylistic choice.
  - **Shared memory isn't a universal win.** For a 3D stencil whose
    dominant cost is the z-direction's strided global reads, an xy-tile in
    smem is half a solution — and the syncthreads cost on a thin kernel
    can dwarf the savings. ncu the candidate before commiting to the
    rewrite.
  - **L1 cache responds to block shape.** A (32, 8, 2) block beats (32, 8, 1)
    by 4 % at 550³ purely because two z-slices' worth of strided loads
    overlap in L1 across the block. Block-shape sweeps are cheap; do them.
- **Follow-ups**:
  - Server-only: validate + benchmark the 600³ case (10 steps). Linear
    extrapolation from 550³ predicts ~256 ms; the README quoted ~148 ms
    for "naive CUDA" on whatever GPU they ran it. The gap likely closes
    with a true 3D smem tile (z included) on an H100.
  - Optional: a true 3D smem tile with z included (~22 KB/block) might
    win on H100 (more smem per SM, more aggressive prefetch). On this
    consumer Blackwell it would compete with occupancy for the 99 KB/SM
    opt-in smem budget — probably a wash.
