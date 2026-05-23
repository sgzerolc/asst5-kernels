# SwiGLU Subsystem

> **TL;DR:** Fused activation `Swish(xW + b) ⊙ (xV + c)` mapping
> `[B, S, in] → [B, S, hidden]`. No optimized implementation written yet —
> only the reference PyTorch baseline exists in `problems/swiglu/reference.py`.
>
> **Last touched:** 2026-05

## What it computes

```
SwiGLU(x, W, V, b, c, beta) = Swish(xW + b) ⊙ (xV + c)
where Swish(x) = x * sigmoid(beta * x)
```

- `x`: `[B, S, in_features]`
- `W`, `V`: `[in_features, hidden_size]`
- `b`, `c`: `[hidden_size]`
- `beta`: scalar

Output: `[B, S, hidden_size]`.

It is structurally two GEMMs that share the same `x` input, followed by an
elementwise fused activation/gate.

## Where the code lives

| File | Role |
| --- | --- |
| `problems/swiglu/reference.py` | PyTorch baseline + correctness checker |
| `problems/swiglu/task.py` | TestSpec / shape config |
| `problems/swiglu/test_cases/test.txt` | Shapes used by `eval.py` |
| `problems/swiglu/templates/template.py` | Submission skeleton (Python/Triton/TileLang) |
| `problems/swiglu/templates/template.cu` | Submission skeleton (CUDA) |
| `problems/swiglu/submission.{py,cu}` | (to be written) our implementation |

## Optimization sketch (not yet executed)

Three obvious axes — to be validated by profiling, not chosen by intuition:

1. **Fuse the two GEMMs over the shared `x` operand.** Naïve PyTorch issues
   two `torch.matmul` calls + an elementwise pass. The two matmuls read `x`
   twice. A single kernel can load each `x` tile once.
2. **Fuse the activation/gate.** Avoid materializing intermediate
   `[B, S, hidden]` tensors for the two MLP outputs.
3. **Use tensor cores.** `hidden_size` and `in_features` are typically
   multiples of 16/64 — match the wgmma/wmma tile shapes for sm_120.

## Status

- [ ] `submission.py` exists
- [ ] First correctness pass via `eval.py test`
- [ ] First benchmark recorded under `docs/benchmarks/swiglu/`
- [ ] First profile interpreted (compute-bound vs bandwidth-bound)

Update this list and the TL;DR as work progresses.
