# LlamaPSP

Demonstration project: running a small language model on a Sony PSP.
Target hardware: a late PSP (64 MB RAM) with custom firmware.

## Git conventions

- Use [Conventional Commits](https://www.conventionalcommits.org/) for every
  commit message, e.g. `feat: add int8 matmul`, `fix: align weight buffers`.
- Name branches `<type>/<short-description>`, in kebab-case, e.g.
  `feature/inference-engine`, `fix/kv-cache-overflow`, `docs/build-guide`.
- Changes reach `main` through pull requests. The owner has given Claude
  permission to open, approve and merge its own pull requests in this
  repository (and only this one) once the tests pass.

## Releases

- Every push to `main` publishes a release once CI passes. Don't tag by hand.
- `tools/next_version.py` derives the version from the commit messages, so the
  title of a squash-merged pull request decides it: `feat` for a minor version,
  `!` or `BREAKING CHANGE:` for a breaking one, anything else for a patch.

## Testing

- New behaviour comes with tests, and GitHub Actions must run them.
- `make test` builds the engine for the host and runs the test suite.
- `make psp` builds the console version; `tools/selftest.sh` tests it in PPSSPP.
- Model weights are never committed; `tools/fetch_model.sh` downloads them.

## Layout

- `src/engine/`: portable C99 engine, no PSP dependencies. Every hot loop goes
  through `kernels.h`, so a platform can replace it.
- `src/psp/`: the PSP app, VFPU kernels and the self-test CI runs in PPSSPP.
  `mind.c` runs the model on its own thread and publishes what it is thinking;
  `main.c` only draws that. Everything on screen is real model data: keep it so.
- `src/host/`: command-line runner for development machines.
- `tools/`: model download and conversion to the `.lpsp` format.
- `tests/`: pytest suite that drives the engine through a shared library.

## Working style

This is a just-for-fun project, and the owner tests it personally on a real
PSP. Keep verification proportionate: one solid pass, not repeated re-checking.
