# Optimize Histogram

> **TL;DR:** ✅ Done. Final: **0.731 ms** (84× over PyTorch reference of
> 61.4 ms), DRAM **84.5 %** — genuinely bandwidth-bound. Ladder: Triton naive
> global atomics (8.864 ms) → CUDA shared-mem privatization (1.024 ms) →
> vectorized `uint8` loads (0.861 ms) → **occupancy fix (BLOCK_C 64→32,
> grid_y 16→256): 0.731 ms**. The v2 "bandwidth-bound" call was wrong — it was
> latency-bound at 16.75 % occupancy; see the Second Pass section.
>
> **Last touched:** 2026-05-28

## Preparation

- **Read:**
  - `docs/index.md` — repo doc navigation
  - `docs/playbooks/local-dev-setup.md` — toolchain, `uv run` workflow
  - `docs/subsystems/histogram/README.md` — kernel spec + roofline note
  - `docs/lessons/bandwidth-vs-compute.md` — the diagnostic frame for this work
  - `problems/histogram/reference.py` — `uint8` input, Python for-loop over
    `torch.bincount` (512 sequential launches)
  - `problems/histogram/task.py`, `test_cases/test.txt` —
    `length=1048576, num_channels=512, num_bins=256, seed=1001`
  - `problems/histogram/templates/template.py` — `custom_kernel(data) -> Tensor`
  - `problems/eval.py` — `clear_l2_cache()` between iterations; `cuda.Event`
    ms-resolution timing; spawn-based multiprocessing

- **Relevant history:** no prior task docs in this repo — this is the first.

- **Plan:**
  1. (Setup) Install `ncu` + `nvcc`, write modprobe config, reboot, verify
     profiler permission. → *verify: `ncu` as user succeeds, no `ERR_NVGPUCTRPERM`.*
  2. **v0 — naive Triton baseline.** 1D grid over `length`, each program
     loads a tile of `(rows × channels)` elements, `tl.atomic_add` directly
     into the global `[C, B]` output. → *verify: `eval.py test` passes; record
     benchmark to `docs/benchmarks/histogram/2026-05.md`.*
  3. **v1 — shared-memory privatization.** Each program owns a tile of
     channels (e.g. 16 ch × 256 bins fits comfortably in shared mem),
     accumulates locally, then one global `atomic_add` per `(ch, bin)` at end.
     → *verify: passes test; benchmark improves; new line in the benchmark file.*
  4. **v2 — vectorized `uint8` loads.** Pack 4+ bytes per load. → *verify:
     passes test; record number.*
  5. **Profile + decide.** `eval.py profile`. Read `DRAM_Throughput` and
     `SM_Busy`. If we're within ~80% of the 0.57 ms floor or DRAM > 80% → stop.
     Otherwise try per-warp sub-histograms (v3). → *verify: a written
     conclusion citing the metric values.*
  6. **Debrief** below.

- **Risks / open questions:**
  - Triton on sm_120 (Blackwell consumer) with Triton 3.6 is recent — if a
    codegen bug shows up, fallback is inline CUDA via `torch.utils.cpp_extension`
    (we now have `nvcc`).
  - `clear_l2_cache()` in `eval.py:238` means we cannot rely on L2 holding the
    512 MB input across iterations — single-pass bandwidth is the real ceiling.
  - The `eval.py` benchmark runs `custom_kernel` *with the original `data`* on
    every iteration (`eval.py:241`), so output tensor allocation happens inside
    `custom_kernel`. Zero-init the output each call.

## Execution Log

### Step 1 — Tool install (Setup)

Done. Diverged from the original plan (which assumed deferring the install) —
the user asked to install `ncu` first.

What I actually did:
- `sudo apt-get install -y nsight-compute-2025.4.1 cuda-toolkit-13-1` —
  pulled ~3 GB; landed `ncu` at `/opt/nvidia/nsight-compute/2025.4.1/` and
  `nvcc` at `/usr/local/cuda-13.1/bin/`.
- Wrote `/etc/profile.d/cuda.sh` → `export PATH="/usr/local/cuda/bin:$PATH"`.
- Wrote `/etc/modprobe.d/ncu-permission.conf` → `options nvidia NVreg_RestrictProfilingToAdminUsers=0`.
- Tried `rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia` — `nvidia_uvm`
  unloaded (refcount 0), the rest failed because `gdm` holds `nvidia_drm`.
- After accidentally unloading `nvidia_uvm`, torch couldn't init CUDA
  (`CUDA unknown error`). `sudo modprobe nvidia_uvm` restored it.
- User rebooted. Post-reboot verify: `ncu --version` works, no-sudo
  `ncu --section LaunchStats` against a tiny torch script succeeded (no
  `ERR_NVGPUCTRPERM`). `nvidia-smi` clean.

Result: ✅ — profiler usable.

Side-finding from the verify probe: `ncu` noted the 1-block launch
underutilized the 70 SMs (98.57% est speedup if grid covers all SMs). Not
relevant to the probe, but confirms `ncu` is giving real optimization
signal as the user.

### Step 2 — v0 naive Triton baseline

Triton kernel, 2D grid over `(L, C)`. Each program loads a `[BLOCK_L, BLOCK_C]`
tile of uint8, decodes to int32, and issues `tl.atomic_add(out[c, val], 1)`
straight to the global `[C, B]` output. `BLOCK_L=32, BLOCK_C=128`.

Result: ✅ correctness pass, **mean 8.864 ms**.

### Step 3 — v1 shared-memory privatization

Two iterations.

**v1a (Triton, failed).** Tried to emulate per-block privatization by holding
a `[BLOCK_C, NUM_BINS]` accumulator in register tiles and incrementing with
dense one-hot `(bin_idx == val).int32`. Triton has no shared-memory
`atomic_add` primitive, so this was the only available shape. Result:
**42.6 ms — 5× *slower* than v0.** The one-hot expansion inflated per-element
work by `NUM_BINS=256`. Confirmed in the benchmark file.

**Lesson:** "privatization" only works if the inner accumulator is itself
cheap. Without a real shared-mem atomic primitive, this is a non-starter in
Triton.

**v1 (CUDA inline via `torch.utils.cpp_extension.load_inline`).** Per-block
private histogram in shared memory, `atomicAdd` to smem, then one `atomicAdd`
per `(c, bin)` cell to global at end. `BLOCK_C=32, THREADS=256, grid_y=16`.

Result: ✅ correctness pass, **mean 1.024 ms** — 8.7× over v0.

Wrinkle: the spawn worker in `eval.py` starts with `sys.stdout=None`
(because `PopcornOutput` makes fd 1 non-inheritable). `load_inline`'s ninja
subprocess fails with "NoneType has no attribute flush" until we re-bind
both streams to `/dev/null` at the top of `submission.py`. Documented inline
in the file.

JIT compile: ~20 s first time, cached afterwards under
`~/.cache/torch_extensions/` — well under the 30-s eval test timeout.

### Step 4 — v2 vectorized uint8 loads

Same shape as v1, but each thread loads `uint32_t` (4 bytes) via aligned
reinterpret-cast, then unrolls 4 smem `atomicAdd`. Required bumping
`BLOCK_C` to 64 so a warp's 32 threads × 4 bytes spans a full 128-byte
cache line; that pushed shared-mem usage to 64 KB and forced
`cudaFuncSetAttribute(MaxDynamicSharedMemorySize, ...)`.

Result: ✅ correctness pass, **mean 0.861 ms** — 1.19× over v1.

Swept `grid_y ∈ {8,16,32,64}`. Flat optimum at 8–16 (both 0.861 ms); above
that, the extra global-flush traffic grows faster than the SM-saturation
gain pays back. Settled on 16.

### Step 5 — Profile + decide

Final ncu profile for `hist_priv_kernel`:

| Metric | Value |
| --- | --- |
| Duration | 905 µs |
| DRAM_Throughput | 67.71 % |
| Compute_Throughput | 29.22 % |
| L1_Cache_Throughput | 46.73 % |
| L2_Cache_Throughput | 37.74 % |
| L2_Cache_Hit_Rate | 1.39 % (streaming, expected) |
| L2 → L1 traffic | 512 MB (one full input read) |
| L1 → L2 traffic | 8 MB (output flush) |

Decision: **stop here.**

Bandwidth ceiling check:
- Theoretical floor = 512 MB / 896 GB/s = 0.572 ms.
- Measured = 0.861 ms.
- 0.572 / 0.861 = 66.4 % of theoretical peak.
- ncu's DRAM_Throughput says 67.71 %.
- Numbers match — we are bandwidth-limited.

The remaining ~30 % gap is the realistic streaming-read overhead (memory
controllers don't hit theoretical 100 %). Closing it would mean multi-pass
designs or per-warp privatization, both of which restructure rather than
extend the current story — diminishing returns relative to what was
learned. See [Debrief](#debrief) for what we'd reach for next.

### Unexpected

- **v1a one-hot was *worse* than v0**, not just "not better." The
  privatization name was misleading — what makes the textbook version fast
  is *shared-memory atomics on the private histogram*, not the
  privatization in the abstract. Hard lesson in not copying the *shape* of
  an optimization without its *substrate*.
- **`sys.stdout=None` in spawn workers.** Cost ~10 minutes of confused
  debugging. Solved by re-binding to `/dev/null` at import.
- **Free hint from ncu's first run.** On the post-reboot verification
  probe, ncu flagged "the grid for this launch is configured to execute
  only 1 block, which is less than the 70 multiprocessors used" with an
  estimated 98% speedup. Not relevant to that probe, but a good reminder
  that ncu is willing to push optimization advice even on trivial kernels.

## Debrief

- **Outcome:** ✅ 0.861 ms (vs PyTorch reference 61.4 ms — **71.3× speedup**;
  vs theoretical 0.572 ms floor — 66 % of bandwidth ceiling, DRAM at 67.7 %).
  The kernel is now bandwidth-bound.

- **Optimization ladder:**

  | Step | Runtime | Speedup vs prior | Speedup vs PyTorch |
  | --- | --- | --- | --- |
  | PyTorch `torch.bincount` × 512 | 61.4 ms | — | 1× |
  | v0 Triton naive global atomics | 8.864 ms | 6.9× | 6.9× |
  | v1a Triton one-hot (failed) | 42.6 ms | 0.2× (regression) | — |
  | v1 CUDA shared-mem privatization | 1.024 ms | 8.7× over v0 | 60× |
  | v2 CUDA + vectorized `uint8` loads | **0.861 ms** | 1.19× over v1 | **71.3×** |

- **Pitfalls encountered:**
  - **The Triton privatization detour.** Burned a kernel iteration on
    register-tile one-hot accumulation that scaled compute by `NUM_BINS=256×`.
    Root cause: assumed "privatization" was a structural change when really
    it depends on a shared-mem atomic primitive. The right move when
    Triton lacks the primitive is to switch substrate, not approximate it.
  - **`sys.stdout=None` in spawn workers.** `eval.py`'s `PopcornOutput`
    closes fd 1 with `set_inheritable(False)`, leaving the spawn worker
    with no stdout — which `load_inline`'s subprocess machinery hits as
    `'NoneType' object has no attribute 'flush'`. Easy to miss because the
    Triton path didn't trigger it.
  - **Theoretical bandwidth ≠ achievable bandwidth.** The 0.572 ms floor
    assumed 100 % DRAM utilization; the realistic ceiling for streaming
    reads is ~70 %. Knowing this upfront would have framed v2 as
    "near-optimal" rather than "still ~50 % off."

- **Lessons learned:**
  - **Choose the substrate that has the primitive you need.** Triton is
    great for tiled compute but its sparse-scatter/shared-atomic story is
    weak. CUDA is the right tool for histograms.
  - **Profile before tuning.** v1 → v2 only made sense after ncu showed
    DRAM at 56 % and Compute at 38 % — both numbers pointed at "memory
    transactions too small, instructions too many per byte." The fix
    followed mechanically.
  - **`load_inline` needs a stdout/stderr guard inside `eval.py`'s
    spawn worker.** Captured inline at the top of `submission.py`. Should
    be the default pattern for any inline-CUDA submission in this repo.
  - **Lesson doc `bandwidth-vs-compute.md` paid off.** Having the ridge
    point, the cure matrix, and the DRAM-floor formula written out turned
    "profile says 56 %" into "transaction size too small" without an
    intermediate stare-at-the-numbers step.

- **Follow-ups:**
  - If we ever revisit, the realistic next 5–10 % would come from
    per-warp sub-histograms (eliminate intra-block smem-atomic conflicts)
    or splitting the kernel into a 2-pass design (no global atomics at all).
    Beyond ~80 % of theoretical, we'd be in PTX-tuning territory.
  - Update `docs/subsystems/histogram/README.md` status checklist:
    submission exists ✅, correctness ✅, benchmark ✅, profile interpreted ✅.

---

## Second Pass — 2026-05-28: was it really bandwidth-bound?

### Preparation

- **Re-read:** this doc's Step 5 profile + Debrief; `bandwidth-vs-compute.md`
  (the "latency-bound third case" row — *both* DRAM and compute low → stall).
- **Trigger:** v2's profile recorded DRAM 67.7 % and called it bandwidth-bound,
  but never captured **occupancy**. Well-tuned streaming kernels hit 80–90 %
  of peak DRAM; 67 % with compute at only 29 % is the classic *latency-bound*
  signature, not a bandwidth wall.
- **New measurement (ncu, v2 as shipped):**

  | Metric | Value | Reading |
  | --- | --- | --- |
  | `sm__warps_active` (achieved occupancy) | **16.75 %** | starved |
  | `launch__occupancy_limit_shared_mem` | **1 block** | smem is the cap |
  | `launch__registers_per_thread` | 32 | not the limiter |
  | `gpu__dram_throughput` | 67.5 % | held back by too few warps |
  | `sm__throughput` | 29.2 % | — |

  Device: `shared_memory_per_multiprocessor = 102400 B` (100 KB),
  `max_threads_per_mp = 1536`. v2's 64 KB/block ⇒ 1 resident block = 256
  threads = 256/1536 = **16.7 % occupancy ceiling**. Matches the achieved 16.75 %.

- **Root cause:** v2 was tuned for cache-line-sized transactions (`BLOCK_C=64`),
  which forced 64 KB smem, which throttled occupancy to 1 block/SM. The
  "bandwidth-bound" label was wrong — it's **latency-bound on low occupancy.**

- **Plan:**
  1. Exp A — `BLOCK_C=32, VEC=4`: 32 KB smem → 3 blocks/SM (~50 % occ ceiling).
  2. Exp B — `BLOCK_C=16, VEC=4`: 16 KB smem → 6 blocks/SM (~100 % occ ceiling),
     trades transaction size + extra global-flush traffic for occupancy.
  3. Re-profile the winner; keep only if it beats 0.861 ms.
  4. Update kernel + docs; correct the bandwidth-bound framing.

- **Risk:** smaller `BLOCK_C` shrinks each warp's contiguous load and grows
  global-atomic flush traffic (`grid_x` doubles). int16 smem is unsafe
  (per-block bin counts can exceed 32767). Measurement decides.

### Execution Log

**Exp A — `BLOCK_C=32, VEC=4`** (32 KB smem → 3 blocks/SM): **0.844 ms**, up from
0.861. Re-profiled: occupancy 16.75 % → **43.24 %**, DRAM 67.5 % → **74.0 %**.
Occupancy nearly tripled but runtime moved only 2 % — new limiter surfaced:
`waves_per_multiprocessor = 1.22`. With only 256 blocks and 3 resident/SM, the
SMs aren't kept full across waves (partial tail wave).

**Exp B — `BLOCK_C=16, VEC=4`** (16 KB smem → up to 6 blocks/SM): **1.015 ms** —
*worse*. Past `BLOCK_C=32`, the shrinking per-row transaction (16 B) and the
doubled global-flush traffic (grid_x=32) outweigh the occupancy gain.
`BLOCK_C=32` is the footprint sweet spot.

**grid_y sweep at `BLOCK_C=32`** (the Exp A finding said "need more blocks per
SM across more waves"). Only power-of-2 `grid_y` splits `L=2^20` evenly;
non-powers (24, 96) leave a heavy tail block and spike the time:

| grid_y | mean (ms) |
| --- | --- |
| 16  | 0.844 |
| 32  | 0.804 |
| 64  | 0.784 |
| 128 | 0.765 |
| **256** | **0.731** ← min |
| 512 | 0.744 |
| 1024 | 0.771 |
| 2048 | 0.975 |

Settled on **`grid_y=256`**. Final ncu: occupancy **49.4 %**, DRAM **84.5 %**,
`waves_per_mp = 19.5`, duration 723 µs.

### Result

| Config | mean (ms) | occupancy | DRAM % | note |
| --- | --- | --- | --- | --- |
| v2 (BLOCK_C=64, grid_y=16) | 0.861 | 16.75 % | 67.5 % | latency-bound, mislabeled "bandwidth-bound" |
| **v3 (BLOCK_C=32, grid_y=256)** | **0.731** | 49.4 % | **84.5 %** | genuinely bandwidth-bound |

**0.731 ms — 84× over the PyTorch reference (61.4 ms)**, up from 71.3×.
78 % of the 0.572 ms theoretical floor; DRAM at 84.5 % is the realistic
streaming ceiling. *Now* legitimately bandwidth-bound — stop here.

### Debrief

- **Outcome:** ✅ 0.861 ms → **0.731 ms** (a further **15 %**), by fixing an
  occupancy bug that the first pass missed. The kernel was never truly
  bandwidth-bound at v2 — it was *latency-bound at 16.75 % occupancy*.

- **Root cause of the original miss:** the v2 profile recorded DRAM 67.7 % +
  compute 29 % and concluded "bandwidth-bound." But *both* throughputs being
  middling is the textbook *latency-bound* signature (see
  [`bandwidth-vs-compute.md`](../../lessons/bandwidth-vs-compute.md), the
  "third case" row). The decisive metric — **achieved occupancy** — was never
  captured. v2's 64 KB smem/block (chosen for 128-byte cache-line transactions)
  pinned the kernel to **1 block/SM** = 256/1536 = 16.7 % occupancy ceiling.
  Too few warps in flight to hide DRAM latency, so the bus idled at 67 %.

- **The fix:** trade transaction size for occupancy. `BLOCK_C=32` → 32 KB →
  3 blocks/SM, and a high `grid_y` (256) to supply enough blocks to keep all
  70 SMs full across ~19 waves. DRAM rose 67.5 % → 84.5 %.

- **Pitfalls encountered:**
  - **"Bandwidth-bound" was asserted without the occupancy number.** A DRAM %
    in the 60s is *not* proof of a bandwidth wall — it's only proof if
    occupancy is already high. Always read achieved occupancy before declaring
    a memory-bound kernel "done."
  - **Two grid_y anomalies (24 → 0.942, 96 → 0.853)** broke the otherwise
    monotone sweep. Cause: `L = 2^20` doesn't divide evenly by 24 or 96, so one
    block per column gets a fat tail of extra rows and serializes the wave.
    Lesson: when row-splitting a power-of-two length, keep the split factor a
    power of two.
  - **The cache-line-transaction intuition (v2) was a local optimum.** Bigger
    `BLOCK_C` gives prettier transactions but costs occupancy; with 256 int32
    bins the smem footprint is the dominant constraint. Measuring occupancy,
    not transaction width, was the right lens.

- **Lessons learned:**
  - **Occupancy is the first thing to profile on a memory-bound kernel**, not
    the last. Reorder the `bandwidth-vs-compute` diagnosis checklist to read
    occupancy *before* concluding bandwidth-bound.
  - **A mid-range DRAM % with mid-range compute % = suspect latency-bound.**
    The cure is more warps in flight (occupancy, ILP, async copy), not more
    vectorization.
  - **Shared-memory footprint trades against occupancy.** For histograms the
    bin array sets the floor on smem; pick the *smallest* `BLOCK_C` that still
    keeps transactions ≥ a sensible width, then push `grid_y` for wave fill.

- **Follow-ups:**
  - DRAM 84.5 % is a genuine streaming ceiling; the last ~15 % to theoretical
    is memory-controller overhead. Further gains would need eliminating the
    output-flush traffic entirely (a 2-pass design) — sub-5 % territory, not
    worth it.
  - Corrected the "bandwidth-bound at 67.7 %" claim in `README.md` and the
    histogram worked example in `bandwidth-vs-compute.md`.
