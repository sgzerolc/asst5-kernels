---
description: Coding conventions to follow during project-doc execution when the task involves writing or modifying code. Load on-demand from /project-doc; not a standalone skill.
---

# Coding Conventions

Hold to these rules throughout all phases of /project-doc. They shape the
Plan in Phase 1 and the actual edits in Phase 2.

## Think Before Coding

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## Simplicity First

Minimum code that solves the problem:
- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.

## Surgical Changes

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## Goal-Driven Execution

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it
work") require constant clarification.

## Commits

When splitting a change, order commits: doc → helper → feature/fix → test.

### Semantic commit messages

Format: `<type>(<scope>): <subject>`

`<scope>` is optional. `<subject>` is present tense, lowercase, no trailing period.

```
feat: add hat wobble
^--^  ^------------^
|     |
|     +-> Summary in present tense.
|
+-------> Type: chore, docs, feat, fix, refactor, style, or test.
```

Types:

- `feat` — new feature for the user (not a new feature for the build script)
- `fix` — bug fix for the user (not a fix to a build script)
- `docs` — changes to the documentation
- `style` — formatting, missing semicolons, etc; no production code change
- `refactor` — refactoring production code, e.g. renaming a variable
- `test` — adding missing tests or refactoring tests; no production code change
- `chore` — updating build tasks, package manifests, etc; no production code change

### Small commits

Keep each commit small — usually under ~1000 lines of diff. If a change is
larger, split it along the doc → helper → feature/fix → test ordering above,
or by independent logical units that each compile/test on their own.

Do not bundle a stack of commits into a single push. Push (or hand back for
review) in small batches so each commit can be reviewed, reverted, or
bisected on its own. When in doubt, push less.

---

# Project-Specific: GPU Kernel Optimization

These are conventions this repo earned the hard way. They override the
generic rules above where they conflict.

## Measure before you optimize

- **Compute the bandwidth floor first.** Before touching a kernel, work out
  the single-pass DRAM read/write cost (`bytes / peak_bw`). On this 5070 Ti
  peak is ~896 GB/s. If a kernel already runs near that floor it is
  bandwidth-bound — atomic/compute tuning is dead weight. See
  [`../lessons/bandwidth-vs-compute.md`](../lessons/bandwidth-vs-compute.md).
- **Profile, don't guess.** Use `eval.py profile` (ncu) to confirm which
  ceiling you hit before choosing a cure. The histogram pivot from Triton
  to CUDA was driven by a profile, not intuition.
- **Know when to stop.** ~70% of peak bandwidth is a realistic ceiling for
  streaming reads, not 100%. Declare bandwidth-bound and stop rather than
  chasing the last few percent into PTX-tuning territory.

## Verify every submission through the harness

- Correctness and timing only count through `eval.py`:
  ```
  cd problems/<kernel>
  uv run python ../eval.py test       test_cases/test.txt
  uv run python ../eval.py benchmark  test_cases/test.txt
  ```
- Always `uv run` — never activate the venv manually. `pyproject.toml` is
  the source of truth. See
  [`../playbooks/local-dev-setup.md`](../playbooks/local-dev-setup.md).
- Report real numbers (mean/best ms, speedup vs reference), not "looks fast".

## Inline-CUDA submissions

- `eval.py`'s `PopcornOutput` makes fd 1 non-inheritable, so the spawn
  worker starts with `sys.stdout = None` and `load_inline`'s ninja
  subprocess crashes. Any `load_inline` submission **must** re-bind
  stdout/stderr to `os.devnull` when `None`, at the top of the file before
  importing torch. (See the guard in `problems/histogram/submission.py`.)
- Shared memory above 48 KB/block requires opting in via
  `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.
- Match the reference's exact output shape and dtype — the checker uses
  `rtol/atol=1e-3` and will fail on a transposed or mistyped result.

## Document the failures, not just the win

- Log dead ends in the kernel's `optimize.md` execution log (e.g. the
  Triton one-hot privatization that was 5× *slower* than naive). A
  recorded failure is what stops the next person re-running it.
