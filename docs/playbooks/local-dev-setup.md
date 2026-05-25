# Local Dev Setup

> **TL;DR:** uv project mode — `pyproject.toml` is the source of truth.
> First-time setup is `uv sync`; per-session work is `uv run python …`
> with no manual venv activation. Torch 2.10+cu128 with sm_120 support
> runs on this RTX 5070 Ti (CC 12.0, 70 SMs, 16.6 GB).
>
> **Last touched:** 2026-05

## Hardware (as observed via torch)

```
device              : NVIDIA GeForce RTX 5070 Ti
compute capability  : (12, 0)         # sm_120, Blackwell consumer
sm_count            : 70
total_memory        : 16.61 GB
shared_mem/block    : 99 KB opt-in    # 101376 B
mem_clock           : 14 Gbps
driver              : 595.71.05  (in-driver CUDA 13.2)
```

**Why this matters for optimization decisions:** H100 has ~3 TB/s HBM3 and
132 SMs; this 5070 Ti has roughly a quarter of the memory bandwidth and
~half the SM count. Tile sizes, occupancy targets, and shared-memory
budgets that look right for H100 will often be wrong here. Always
re-measure on this card before trusting an H100-targeted recommendation.

## Toolchain status

| Tool | State | Notes |
| --- | --- | --- |
| NVIDIA driver | ✅ 595.71.05 installed | exposes CUDA 13.2 |
| `uv` | ✅ 0.11.16 | installed to `~/.local/bin/uv` |
| Python | ✅ 3.12.13 (uv-managed) | venv at `./.venv`, populated by `uv sync` |
| `torch` | ✅ 2.10.0+cu128 | resolved from `pytorch-cu128` index |
| `triton` | ✅ 3.6.0 | pulled in by torch |
| `tilelang` | ✅ 0.1.9 | imports cleanly (noisy tvm-ffi warnings) |
| `numpy` | ✅ 2.4.6 | required by torch |
| `ninja` | ✅ 1.13.0 | for inline CUDA builds |
| `nvcc` (system) | ✅ 13.1.115 | `/usr/local/cuda-13.1/bin`, on PATH via `/etc/profile.d/cuda.sh` |
| `ncu` (system) | ✅ 2025.4.1 | `/opt/nvidia/nsight-compute/2025.4.1/`; `ncu_report` Python at `<that>/extras/python` |

The handout's `requirements.txt` asks for `triton (3.5.1)` and
`tilelang (0.1.6.post2)`. Those were popcorn server pins; on this local
box we ride newer versions for sm_120 support. The handout's
`requirements.txt` is left in place but unused locally — `pyproject.toml`
is the source of truth.

## Project layout

```
pyproject.toml      ← deps + PyTorch index pin (source of truth)
uv.lock             ← exact resolved versions (committed)
.venv/              ← uv-managed venv (gitignored)
requirements.txt    ← upstream artifact, unused locally
```

`pyproject.toml` highlights:

```toml
[project]
requires-python = ">=3.12,<3.13"
dependencies = ["numpy", "torch", "ninja", "setuptools", "triton", "tilelang"]

[tool.uv]
package = false                    # we are not a publishable package

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true                    # only used for explicit sources

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
```

`explicit = true` means the PyTorch index is consulted only for packages
that explicitly point to it (just `torch` here). All other deps go to
PyPI as normal.

## One-time install

### 1. Install uv

```
curl -LsSf https://astral.sh/uv/install.sh | sh
# binary lands at ~/.local/bin/uv (already on PATH for this user)
```

### 2. Sync the env

```
uv sync
```

That single command:
- creates `.venv` with Python 3.12.13 if absent,
- resolves the full dep graph,
- writes `uv.lock`,
- installs everything.

### 3. Verify

```
uv run python - <<'PY'
import torch
assert torch.cuda.is_available()
p = torch.cuda.get_device_properties(0)
print(p.name, torch.cuda.get_device_capability(0), p.multi_processor_count, "SMs")
PY
```

Expected output:
```
NVIDIA GeForce RTX 5070 Ti (12, 0) 70 SMs
```

### 4. CUDA toolkit + Nsight Compute (already installed)

Installed via apt from the NVIDIA repo that's already on this box:

```
sudo apt-get install -y nsight-compute-2025.4.1 cuda-toolkit-13-1
```

This dropped:
- `/usr/local/cuda-13.1/` (with `cuda` and `cuda-13` symlinks) — `nvcc`, `cuobjdump`, etc.
- `/opt/nvidia/nsight-compute/2025.4.1/` — `ncu`, `ncu-ui`, `extras/python/ncu_report.py`
- `/etc/ld.so.conf.d/{000_cuda,987_cuda-13}.conf` — runtime libs on the linker path.

We added:
- `/etc/profile.d/cuda.sh` → `export PATH="/usr/local/cuda/bin:$PATH"` (system-wide,
  picks up at login shell creation).
- `/etc/modprobe.d/ncu-permission.conf` → `options nvidia NVreg_RestrictProfilingToAdminUsers=0`
  so `ncu` works as a non-root user. **Requires a reboot to take effect.** Live
  module reload is blocked by gdm holding `nvidia_drm`.

For `eval.py profile`'s `ncu_report` Python import (per-session, not in PATH):
```
export PYTHONPATH="/opt/nvidia/nsight-compute/2025.4.1/extras/python:$PYTHONPATH"
```

Verify post-reboot (no `sudo` needed):
```
ncu --version
ncu --target-processes all --section LaunchStats $(which uv) run python -c \
  "import torch; torch.randn(1024, device='cuda').mul_(2); torch.cuda.synchronize()"
```
Last command should print a `LaunchStats` block, not `ERR_NVGPUCTRPERM`.

## Per-session workflow

No activation step. Always prefix Python invocations with `uv run` from
the repo root (or any subdirectory — uv finds `pyproject.toml` upward):

```
cd /home/dogolc/Desktop/infra/cs149/asst5-kernels
export PYTHONPATH="$PWD/problems:$PYTHONPATH"

cd problems/<kernel>
uv run python ../eval.py test       test_cases/test.txt
uv run python ../eval.py benchmark  test_cases/test.txt
uv run python ../eval.py profile    test_cases/test.txt   # needs ncu
```

`eval.py` imports `submission.custom_kernel` from
`problems/<kernel>/submission.py`. For CUDA submissions, write
`submission.cu` and wrap before running:

```
uv run python wrap_cuda_submission.py <any-id>
```

### Confirmed baseline (reference impl, no optimization)

```
problems/swiglu (B=256, S=64, in=2048, hidden=4096, fp32):
  benchmark: mean=20.815 ms, std=0.012 ms, best=20.801 ms
```

This is the `ref_kernel` PyTorch baseline running through the eval
harness — the ceiling we need to beat.

## Adding or upgrading deps

```
uv add <package>            # adds to pyproject + installs + relocks
uv remove <package>         # opposite
uv lock --upgrade           # bump all pins within compatible ranges
uv lock --upgrade-package torch   # bump just one
```

Commit `pyproject.toml` *and* `uv.lock` together after any of these.

### Common error: GLIBCXX

If inline CUDA blows up with `GLIBCXX_3.4.20 not found`:
```
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
```

## Things we explicitly do NOT do

- **No popcorn-cli submissions** — we are not targeting the H100 leaderboard.
  The `binary/` and `target/` artifacts in this repo are ignored.
- **No `setup.sh` from the Ed post** — server connection is not needed.
- **No `popcorn-cli register`** — `~/.popcorn.yaml` is not created.
- **No manual `source .venv/bin/activate`** — `uv run` handles it.

## Open items

- [ ] Tilelang's "duplicate field" import warnings are cosmetic — silence
      via env var if they prove annoying.
- [ ] Decide whether to chase torch 2.12+cu130 (newer) by switching the
      index URL to `https://download.pytorch.org/whl/cu130`. Currently
      pinned to 2.10+cu128 because that's what cu128-explicit resolves to.
