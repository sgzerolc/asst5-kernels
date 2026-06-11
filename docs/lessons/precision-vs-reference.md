---
name: precision-vs-reference
description: When a checker compares your output to a PyTorch reference at moderate tolerance (1e-2), the matmul *backend* matters as much as the math. Triton TF32 ≠ cuBLAS TF32 bit-pattern-wise — at K~2000 the disagreement is large enough to bust 1e-2 even though both are "TF32."
---

# Precision vs the Reference

> **TL;DR:** `torch.allclose(rtol=1e-2, atol=1e-2)` is generous on
> magnitude but unforgiving on disagreement between *backends*. When the
> reference is a cuBLAS matmul, hand-written Triton matmuls — even with
> the same nominal TF32 input precision — produce bit patterns that
> disagree by more than 1e-2 on small-magnitude output cells. Match the
> reference's matmul backend, or pay tensor-core throughput to use a
> precision the reference also accepts.

## The setup

`reference.py` for swiglu computes `gate = x @ W + b`, etc., via
`torch.matmul`. The checker is:

```python
torch.allclose(got, expected, rtol=1e-2, atol=1e-2)
```

`x @ W` reduces over K = 2048. With `torch.backends.cuda.matmul.allow_tf32`
on, both sides use TF32 mma — same hardware, same nominal 10-bit mantissa.

## The trap

Two TF32 matmuls computing the same thing on the same GPU are **not**
bit-identical. They:

- Decompose the GEMM into different mma tile sizes.
- Iterate over K in different orders.
- Use different accumulator-update strategies.

Each TF32 mma rounds to 10-bit mantissa once. The accumulated rounding
*pattern* is therefore different — same expected magnitude of error
vs. true fp32, but uncorrelated between backends.

Empirically on K = 2048, N(0, 1) inputs:

| Pair | Max abs disagreement | % cells over 1e-2 abs |
| --- | --- | --- |
| cuBLAS TF32 vs cuBLAS TF32 (same call) | 0 | 0 % |
| cuBLAS TF32 vs cuBLAS fp32 | 11.26 | 2.6 % |
| **Triton TF32 vs cuBLAS fp32** | 49 | 52 % |
| Triton TF32 vs cuBLAS TF32 | not measured; fails 1e-2 check |

The last row is the killer. The atol = 1e-2 absolute term doesn't scale
with magnitude, so any output cell where the true value is near zero
fails the moment two backends disagree by a few `2^-10` units.

## The cure matrix

| If your reference is | And you want tensor-core speed | Then use |
| --- | --- | --- |
| `torch.matmul` (cuBLAS) | yes | `torch.matmul` (cuBLAS) in your submission — possibly inside `@torch.compile` so the epilogue still fuses |
| `torch.matmul` (cuBLAS) | no — you'd rather hand-write | `tl.dot(..., input_precision="ieee")` — fp32 cores, gives up TF32 throughput |
| `torch.matmul` (cuBLAS) | yes — and you'll hand-write | `tl.dot(..., input_precision="tf32x3")` — 3× the FLOPs, tensor cores, ~bf16² accuracy. Often slower than cuBLAS anyway on small-N tiles |
| fp16/bf16 reference (loose checker) | yes | hand-written Triton TF32 is usually fine |
| Custom-written reference (no cuBLAS dispatch) | yes | bit patterns can match by construction |

## How to spot this

`eval.py test` fails with mismatch despite the math being correct.
Quick diagnostic:

```python
diff = (got - expected).abs()
print(f"max abs err = {diff.max():.4e}")          # if > 1e-2 → trouble
print(f"max |expected| where err > 1e-2 = "       # if small → backend mismatch
      f"{expected.abs()[diff > 1e-2].max():.4e}")
```

If `max abs err` is in the single digits but `max |expected| where err > 1e-2`
is also small (the failures cluster at low-magnitude outputs), it's not a
math bug — it's a backend bit-pattern mismatch.

## Worked example in this repo

[`subsystems/swiglu/optimize.md`](../subsystems/swiglu/optimize.md) Step 2
walks through an attempted hand-written Triton dual-GEMM that failed for
exactly this reason. The winning submission uses `@torch.compile` so
cuBLAS handles the matmuls (matching the reference) and Inductor fuses the
epilogue. **12.307 ms / 1.69× over reference**, 95 % compute peak on the
GEMMs, 87 % DRAM peak on the epilogue.

## Generalization

The rule of thumb: **a tight tolerance against a fixed backend is a
backend-equality constraint, not just a numerical-accuracy constraint.**
Optimize within the reference's backend; only step outside if either the
tolerance is loose enough to absorb the bit-pattern noise or you can
afford to retire tensor-core throughput.
