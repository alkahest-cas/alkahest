* If any significant changes are made to code run CI and tests
* Before pushing Rust code, run `cargo fmt` to ensure formatting passes CI
* Run `scripts/precheck.sh` before pushing Rust or Python changes.
* Follow instructions in [`CONTRIBUTING.md`](CONTRIBUTING.md)
* If asked to fix CI: check CI status using `gh` CLI if available, otherwise check https://github.com/alkahest-cas/alkahest/
* If asked to generate a report: write it to `temp-alkahest/testing/` or `temp-alkahest/planning/` depending on what label describes the report better, include at the top — the date, the agent and model writing it (e.g. "Claude Code claude-sonnet-4-6"), and the full git commit hash being reviewed
* A `LOCAL-AGENTS.md` file may exist at the repo root — it is untracked by git and contains device-specific instructions (paths, local tooling, machine-specific overrides). If present, follow its instructions in addition to this file.
* Do not edit `RELEASE_NOTES.md` in a feature PR. Put a `## Release note` section (1–3 user-facing bullets, or `None`) in the PR body; the release PR condenses those into `RELEASE_NOTES.md` (CONTRIBUTING.md § "Release notes"). There is no `CHANGELOG.md` any more.
* If asked to write a report do not include time estimates for how long implementation will take like "~1 week" etc

## Keeping a branch current

**Rebase a pull request onto `origin/main` rather than merging `main` into it,
and re-run CI after you do.** Merging leaves a branch whose checks were green
against a `main` that has since moved; rebasing makes the checks mean what they
appear to mean.

This is not hypothetical. In the 3.11 cycle several pull requests merged on
their own green checks while `main` had moved underneath them, and one of them
merged with **no conflict at all and could not have compiled**: the branch had
widened a function's signature and the other side still called it at the old
arity. Git reported `MERGEABLE` for that happily, because a textual merge cannot
see an arity. Three rules follow:

* A clean merge is not a compiling merge. Rebuild.
* A compiling merge is not a passing one. **Run** the suites — `cargo test
  --workspace` and `pytest tests/` — rather than `cargo check`.
* Resolve conflicts at **item** granularity: whole functions, whole `Case(...)`
  entries, whole release-note bullets. A both-sides-appended conflict usually
  splits mid-item, with the closing brace below the `>>>>>>>` marker and shared
  by both sides; keeping both halves without restoring it produces a file that
  can still parse, still format and still lint while being wrong. Before
  committing, `grep -rn '^<<<<<<<\|^>>>>>>>\|^=======$'` over the tree, and
  stage resolved files **by name** — never `git add -A`.

When several pull requests are in flight over the same files, land them one at a
time, rebasing each onto the new `main` before it merges.

**With the merge queue** (CONTRIBUTING.md § "Merge queue"), that last
step is the queue's job: put a PR in the queue ("Merge when ready") instead of
rebasing it by hand before merging. The queue tests each PR as `main` plus the
PRs ahead of it and merges only what passed in that exact combination — which
is the arity failure above, caught mechanically. The rules still apply to
conflicts you resolve yourself, and a PR the queue ejects for a conflict or a
failure is rebased onto `origin/main` and re-queued, not merged around.

## Demo playground

[`demo-playground/`](demo-playground/) contains an interactive web app for demoing and recording Alkahest. It has a Math tab (plain-language maths input, computed by a restricted `/math` server endpoint), a Python notebook, and a CLI for recording demos as video.

Quick start (requires Node ≥ 18 with pnpm, and Python ≥ 3.10):
```bash
cd demo-playground
cp .env.example web/.env.local
pnpm install
pnpm start                        # starts web (port 3000) + Python server (port 8000)
```

See [`demo-playground/README.md`](demo-playground/README.md) for full documentation.

## Build

```bash
# Build and install the Python extension (required before running Python tests or examples)
pip install maturin
maturin develop --release

# With optional features (groebner required for solve/diophantine/homotopy)
maturin develop --release --features "parallel egraph cranelift groebner"

# `jit` (the LLVM backend) is deliberately NOT in the line above. It needs LLVM 21
# dev headers and FLINT's prefix on the environment, and `cranelift` already
# provides a JIT with no system dependencies — so putting `jit` in the headline
# build made a fresh contributor's first command fail on an LLVM error.
# To build it, install LLVM 21 (`apt install llvm-21-dev` / `brew install llvm@21`)
# and set the prefix explicitly:
#   LLVM_SYS_211_PREFIX=/usr/lib/llvm-21 \
#   maturin develop --release --features "parallel egraph cranelift jit groebner"
# If FLINT is not on the default search path, `FLINT_LIB_DIR` / `FLINT_INCLUDE_DIR`
# must be set too — the build script names them, but only after it has failed.
```

## Testing

```bash
# Rust unit + proptest + doctest
cargo test --workspace

# Python suite (default excludes @pytest.mark.slow — the long sparse_interp roadmap test)
pytest tests/

# Sparse roadmap stress test (Tier 1b style; needs groebner build — see TESTING.md)
# pytest -m slow tests/test_sparse_interp.py --timeout=0 -v --override-ini="addopts=-v"
#
# Full Python run *including* slow markers (unset pytest.ini filter):
# pytest tests/ --override-ini="addopts=-v"

# Run both
cargo test --workspace && pytest tests/
```

Skipped tests are feature-gated (e.g. `--features groebner`) or oracle tests requiring SymPy/Mathematica. Do not unskip them unless the relevant feature is enabled.

## Architecture

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for crates, directory layout, stable vs experimental API surfaces, and key files.

## Adding a new mathematical primitive

See CONTRIBUTING.md for the 6-step registration process. The short version: implement in `alkahest-core/src/primitive/`, register in `PRIMITIVE_REGISTRY`, add PyO3 binding in `alkahest-py/src/lib.rs`, export in `python/alkahest/__init__.py`, add to `__all__`, write tests.

## Error codes

Every error type has a stable `E-SUBSYSTEM-NNN` code. When adding a new error, follow the existing pattern in the relevant `mod.rs` file and add the code to `docs/` if user-facing.
