# Histogram Subsystem

> **TL;DR:** Multi-channel histogram: count value occurrences per channel
> for an `[length, num_channels]` integer tensor. Test shape is
> `[1048576, 512]` → output `[512, 256]` (256 bins). Optimized to
> **0.731 ms** (84× over PyTorch ref), bandwidth-bound at DRAM 84.5 %.
>
> **Last touched:** 2026-05-28

## What it computes

For each channel `c` and each value `b ∈ [0, num_bins)`:

```
histogram[c][b] = | { i : array[i][c] == b } |
```

- Input: `array` of shape `[length, num_channels]`, integer values in
  `[0, num_bins - 1]`.
- Output: `histogram` of shape `[num_channels, num_bins]`.

### Reference test case

| Parameter | Value |
| --- | --- |
| `length` | 1,048,576 |
| `num_channels` | 512 |
| `num_bins` | 256 |
| Input dtype | `torch.uint8` (1 byte) — confirmed at `reference.py:55` |
| Total bin updates | `length × num_channels` = ~537 M atomic ops if naïve |
| Output size | `512 × 256 × 4 B` = 512 KB |
| Input size | `1,048,576 × 512 × 1 B` = **512 MB** |

The output is small enough to live in shared memory **per block** for a
modest channel-subset — that's the key structural fact.

### Reference shape (PyTorch)

`reference.py` is a Python `for c in range(num_channels):` loop calling
`torch.bincount` 512 times — i.e. 512 sequential kernel launches reading
~1 MB each. Most of its runtime is launch overhead, not real work. Any
single fused kernel should beat it by a large margin.

## Where the code lives

| File | Role |
| --- | --- |
| `problems/histogram/reference.py` | PyTorch baseline + correctness checker |
| `problems/histogram/task.py` | TestSpec / shape config |
| `problems/histogram/test_cases/test.txt` | Shapes used by `eval.py` |
| `problems/histogram/templates/template.{py,cu}` | Submission skeletons |
| `problems/histogram/submission.{py,cu}` | (to be written) our implementation |

## Optimization sketch (not yet executed)

The classic histogram performance problem is **atomic contention** on
shared bins. To be validated by profiling, not chosen by intuition:

1. **Per-block shared-memory privatization.** Each block accumulates into
   a private histogram in shared memory, then merges into the global
   histogram with one atomic-add per bin per block. Reduces global-atomic
   pressure by a factor of (#elements / #blocks).
2. **Channel tiling.** A full `[512, 256]` histogram is 512 KB — too big
   for one block's shared memory. Tile over channel subsets so each block
   owns ~16–64 channels.
3. **Reduce per-thread atomic conflicts.** Within a block, threads hitting
   the same bin serialize on the shared-memory atomic. Sub-histograms per
   warp (or per thread, then warp-reduce) can help when the value
   distribution is concentrated.
4. **Bandwidth check.** Input is 512 MB (uint8); on this 5070 Ti
   (~896 GB/s peak), the floor is ~0.57 ms just to read the input once.
   Anything close to that floor means the kernel is bandwidth-bound and
   further atomic optimization is dead weight. See
   [`docs/lessons/bandwidth-vs-compute.md`](../../lessons/bandwidth-vs-compute.md)
   for the roofline model.

## Status

- [x] `submission.py` exists (inline CUDA via `torch.utils.cpp_extension.load_inline`)
- [x] Correctness pass via `eval.py test`
- [x] Benchmark recorded — see [`docs/benchmarks/histogram/2026-05.md`](../../benchmarks/histogram/2026-05.md)
- [x] Profile interpreted — bandwidth-bound at DRAM **84.5 %** (after an
  occupancy fix; v2's "67.7 % bandwidth-bound" was a misdiagnosed
  latency-bound state at 16.75 % occupancy)

Final: **0.731 ms** (84× over the PyTorch reference). See
[`optimize.md`](optimize.md) for the work log + debrief — including the
Second Pass that found the occupancy bug.
