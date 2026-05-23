# Docs Bootstrap

> **TL;DR:** Initial `docs/` tree and uv project-mode env set up for
> this assignment. Records the decisions that shaped the layout so
> future-me doesn't re-debate them.
>
> **Last touched:** 2026-05

## What was created

- `docs/index.md` — one-line-per-entry navigation table.
- `docs/playbooks/local-dev-setup.md` — uv project mode + `eval.py` workflow.
- `docs/subsystems/{swiglu,histogram}/README.md` — stubs for the two
  kernels currently in scope. No stubs for flashattention / rk4 /
  1d-occupancy-decoder until they come into scope.
- `docs/lessons/docs-bootstrap.md` — this file.
- `pyproject.toml` + `uv.lock` at repo root — env source of truth.
- `.gitignore` extended with `.venv/`, `.python-version`.

## Decisions worth remembering

- **Target ≠ handout.** The assignment is written for H100 (sm_90, ~3 TB/s
  HBM3, 132 SMs); the local box is **RTX 5070 Ti (sm_120 Blackwell,
  70 SMs, 16.6 GB)**. Every perf-guidance doc must flag this — H100 tile
  sizes, occupancy targets, and shared-memory budgets won't transfer.
- **No popcorn-cli, no leaderboard.** The playbook lists "things we do
  NOT do" so the handout's setup steps don't creep back in.
- **uv project mode over classic venv.** `pyproject.toml` + `uv sync` +
  `uv run`. No manual activation. `uv.lock` is committed; `.venv/` is not.
- **`requirements.txt` left untouched.** It's an upstream popcorn-server
  pin (`triton==3.5.1` etc.) and conflicts with our sm_120 needs.
  `pyproject.toml` is the local source of truth; `requirements.txt`
  sits dormant in the repo to avoid divergence from upstream.
- **uv index pins are strict under `explicit = true`.** Pointing
  `tool.uv.sources.torch` at `whl/cu128` only ever serves cu128 wheels.
  Currently resolves to `torch 2.10.0+cu128 / triton 3.6.0`. Switch the
  URL to `whl/cu130` if a newer torch is wanted later.
- **Python 3.12, not system 3.14.** System Python is `3.14.4` — too new
  for the ML stack. `requires-python = ">=3.12,<3.13"` in
  `pyproject.toml`; uv fetches CPython 3.12.13 automatically on `uv sync`.

## Confirmed working

```
uv run python ../eval.py test       test_cases/test.txt  →  check: pass
uv run python ../eval.py benchmark  test_cases/test.txt  →  mean=20.815 ms
```

(run from `problems/swiglu/` with a temporary `submission.py` that
delegates to `ref_kernel`; shape `B=256, S=64, in=2048, hidden=4096, fp32`.
This is the unoptimized PyTorch ceiling — the number to beat.)

## Open follow-ups

- Install CUDA toolkit + Nsight Compute for `eval.py profile` mode.
- Tilelang import emits ~15 "duplicate field" warnings from tvm-ffi —
  cosmetic, silence if it gets annoying.
