---
name: bandwidth-vs-compute
description: Roofline model — how to tell whether a GPU kernel is bandwidth-bound or compute-bound, what to do about each, with concrete numbers for this RTX 5070 Ti.
---

# Bandwidth-bound vs Compute-bound

> **TL;DR:** Every kernel hits one of two ceilings first — math throughput
> or memory throughput. Which one is set by *arithmetic intensity*
> (FLOPs ÷ bytes). On this 5070 Ti the crossover is ~49 FLOPs/byte. Below
> that, the memory bus saturates first → bandwidth-bound. Above, the math
> units saturate first → compute-bound. The diagnosis dictates the cure;
> mismatched optimizations don't move the needle.

## The two ceilings

| Ceiling | Peak on this 5070 Ti | What you spend it on |
| --- | --- | --- |
| Math (FP32) | ~44 TFLOPS | every multiply, add, FMA |
| Math (tensor cores, FP16/BF16) | ~700 TFLOPS dense | matmul-shaped work |
| DRAM bandwidth | ~896 GB/s | every byte read/written to global memory |

Both ceilings exist simultaneously. Your kernel hits whichever is lower
for *its* arithmetic-to-memory mix.

## Arithmetic intensity & the ridge

```
arithmetic_intensity = FLOPs_performed / bytes_moved_to-or-from_DRAM
ridge_point          = peak_compute / peak_bandwidth
                     = 44 TFLOPS / 0.9 TB/s
                     ≈ 49 FLOPs/byte    (FP32 path)
```

- AI &lt; ridge → bandwidth-bound. Memory bus saturates before math does.
- AI &gt; ridge → compute-bound. Math units saturate before memory does.

The tensor-core path raises the ridge proportionally (~780 FLOPs/byte for
FP16 matmul); a kernel can be "compute-bound for FP32" but "bandwidth-bound
once you switch to tensor cores."

## Roofline (mental picture)

```
performance
(TFLOPS)
   ^
44 |- - - - - - - - - +-----------------  ← compute ceiling
   |                 /
   |                / ← bandwidth ceiling (slope = 896 GB/s)
   |               /
   +--------------+--------------------> arithmetic intensity (FLOPs/byte)
                  49
   bandwidth-       compute-
   bound region     bound region
```

A measured kernel plots as a point underneath the roof. The piece of roof
directly above the point is the bottleneck.

## Cure matrix

| Bottleneck | What helps | What doesn't |
| --- | --- | --- |
| Bandwidth-bound | coalesced + vectorized loads (`float4`, `uchar4`), shared-memory reuse, kernel fusion to drop intermediate writes, reducing total bytes touched | unrolling math, tensor cores, more FLOPs |
| Compute-bound | tensor cores, ILP/unrolling, better tile shapes, removing redundant FLOPs | bigger caches, smarter memory layout, prefetching |
| Latency-bound (third case) | raising occupancy, async copies, double-buffering, removing atomic contention | anything on the other two lists |

The third case is common: both DRAM and compute throughput sit low. That
usually means a stall — too few warps in flight, atomic serialization,
sync barriers, or launch overhead. `ncu` is the tool for diagnosing it.

> **Trap (learned the hard way on histogram):** a DRAM throughput in the
> 60–70 % range is *not* by itself proof of a bandwidth wall. If achieved
> occupancy is low, the bus is idling because too few warps are in flight to
> hide latency — that's the *latency-bound* third case wearing a
> bandwidth-bound costume. **Always read achieved occupancy
> (`sm__warps_active.avg.pct_of_peak_sustained_active`) before concluding
> "bandwidth-bound."** The histogram kernel sat at DRAM 67.7 % and was
> declared done; it was actually pinned to 16.75 % occupancy by a 64 KB
> shared-mem footprint (1 block/SM). Halving the footprint to raise occupancy
> to 49 % lifted DRAM to 84.5 % and the kernel got 15 % faster. See
> [`subsystems/histogram/optimize.md`](../subsystems/histogram/optimize.md)
> (Second Pass).

## How to diagnose with `ncu`

`problems/eval.py` extracts these via `parse_ncu_report`:

| Metric | Meaning | What it tells you |
| --- | --- | --- |
| `DRAM_Throughput` | % of 896 GB/s peak | near 100% → bandwidth-bound, done with memory work |
| `Compute_Throughput` | % of peak math | near 100% → compute-bound |
| `SM_Busy` | % of cycles SMs had work | low → occupancy or scheduling issue |
| `L1_/L2_Cache_Hit_Rate` | reuse ratios | high L2 hit rate hides DRAM latency; low → you're paying full DRAM cost |
| atomic-serialize signals (full `--set` only) | shared-mem atomic stalls | when contention serializes a block |

Run via `popcorn-cli profile` (remote) or, locally, the `eval.py profile`
mode after the reboot that activated `NVreg_RestrictProfilingToAdminUsers=0`.
See [`playbooks/local-dev-setup.md`](../playbooks/local-dev-setup.md).

## Worked examples in this repo

### Histogram (bandwidth-bound)

- Per input element: 1 byte loaded, ~1 op (decode + atomicAdd).
- AI ≈ 0.25 FLOPs/byte → 200× below the ridge.
- Input is 512 MB; floor = `512 MB / 896 GB/s ≈ 0.57 ms`.
- Optimization story: cut atomic serialization (shared-mem privatization),
  vectorize byte loads — then the subtle part: a 64 KB smem footprint capped
  occupancy at 16.75 % and DRAM stalled at 67.7 % (looked bandwidth-bound, was
  latency-bound). Shrinking smem to lift occupancy to 49 % pushed DRAM to
  84.5 % — *now* bandwidth-bound — then stop. Final 0.731 ms, 84× over ref.
  See [`docs/subsystems/histogram/`](../subsystems/histogram/README.md).

### SwiGLU (compute-bound)

- A `[B·S, in] × [in, hidden]` matmul does `2·B·S·in·hidden` FLOPs and
  touches `O(B·S·in + in·hidden + B·S·hidden)` bytes once tiled.
- For the test shape (`B·S=16384, in=2048, hidden=4096`): hundreds of
  GFLOPs vs ~MBs of unique data → AI in the thousands → well above the
  ridge.
- Optimization story: use tensor cores (TF32 / BF16 / FP16), match tile
  shapes to wgmma/wmma, fuse the two GEMMs + activation so each `x` tile
  is loaded once. See [`docs/subsystems/swiglu/`](../subsystems/swiglu/README.md).

### FlashAttention (compute-bound, measured)

- Two fp16 matmuls (QKᵀ then PV) dominate; tiling + online softmax keep the
  `S×S` scores on-chip so DRAM traffic is tiny relative to the FLOPs.
- Measured (`ncu`, small case): **Compute 75–82 %, DRAM 11 %, L2 hit 78–88 %** —
  a textbook compute-bound point. The cure was tensor cores (`tl.dot`) + the
  fusion, not memory work; the residual ~20 % is the softmax (`exp2`/max/sum)
  interleaved with the mma pipeline, which is inherent.
- **Re-tune per GPU.** The H100 Triton-tutorial config (BLOCK_M=128,
  BLOCK_N=64, num_stages=3–4) was *beaten* on this consumer Blackwell (sm_120)
  by BLOCK_N=32, num_stages=2 — smaller key tiles and shallow pipelining suit
  the smaller smem/occupancy budget. Autotune found it; the H100 defaults
  would have left ~30 % on the table. Same moral as the playbook: re-measure
  on this card. See [`docs/subsystems/flashattention/`](../subsystems/flashattention/README.md).

## When AI changes mid-kernel

A reduction starts memory-bound (load all the elements) but tail phases
become bandwidth-trivial (few bytes, few ops). Compute the AI of the
*dominant phase*, not the whole kernel — or split into separately
profiled kernels. `ncu` reports per-kernel, so this happens naturally if
you don't over-fuse.
