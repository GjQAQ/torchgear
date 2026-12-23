# AGENTS.md

Guidance for coding agents working in **torchgear**.

## Project

- Small PyTorch utility library: tensor/math helpers, `nn.Module` mixins, interpolation.
- Python **3.12+**, PyTorch **2.0+**, MIT license.

## Layout

| Path | Role |
|------|------|
| `src/torchgear/` | Library source |
| `test/` | Pytest suite (mirrors modules: `test_math.py`, …) |
| `docs/` | Sphinx docs; API pages under `docs/api/` |
| `benchmarks/` | Optional microbenchmarks |
| `.github/workflows/docs.yml` | Docs build/deploy on `master` |

## Commands

Run from the repo root. Prefer [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group test          # install (incl. pytest)
uv sync --group doc           # install (incl. sphinx, furo)
pytest                        # or: uv run pytest
uv run pytest test/test_module.py -q
uv run sphinx-build -b html docs docs/_build/html
```

Without uv: `pip install -e .` then `pytest` / `sphinx-build` as above.

Before calling a feature done: run the relevant tests; if you changed public API or docstrings, rebuild docs or at least update the matching `docs/` / `docs/api/` pages.

## Code style

Match existing modules.

- Prefer `import` over `from ... import`; `from <pkg> import <module>` is fine. Common exceptions (`from pathlib import Path`, name clashes) are OK. Declare module-level `__all__`. Package `__init__.py` generally should not add `__all__`.
- Prefer public names for functions, classes, methods, constants, etc.; use a leading underscore only for symbols that are deliberately internal and not intended for external access.
- String literals: single quotes.
- Docstrings: Sphinx field lists (`:param:`, `:return:`, `:rtype:`), reST, and `.. math::` / doctest blocks where useful.
- Prefer small, focused helpers. Do not add dependencies without asking.

### Class method order

When writing or editing classes, order members by visibility → binding → kind (earlier rules win; keep relative order within a tier):

1. public, then protected (`_`), then private (`__` not dunder).
2. instance methods, then `@classmethod`, then `@staticmethod`.
3. special methods (`__init__`, …), then ordinary methods, then `@property` (getter/setter/deleter stay together).

## Tests

- Pytest under `test/`; name files `test_<module>.py`.
- Use `torch.testing.assert_close` for tensors; `pytest.raises(..., match=...)` for errors.
- Cover happy path, edge cases, and error paths for new public APIs.

## Documentation

- Package version is declared only in `pyproject.toml`. `__version__` and Sphinx `release` / `version` read it via `importlib.metadata`; do not hardcode the version elsewhere.
- Online docs deploy from `master` only.
- Prefer Sphinx reST doctest examples (`.. doctest::`) on public APIs; simple functions should usually include a short example.
- In examples, import the package as `import torchgear as tg` and call `tg.<name>` (prefer `import` over `from ... import`).

## Git / branches

- Run notebooks before committing them and include their saved outputs, including plots, in the commit.
- Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `chore:`, `docs:`, `release:`, …).
- Keep [CHANGELOG.md](CHANGELOG.md) in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format: notable user-facing changes under `[Unreleased]`, then move them into a dated version section on release; bump compare links at the bottom.
- Day-to-day work tends to land on `dev`; releases and GitHub Pages ship from `master`. After a release on `master`, merge `master` back into `dev` so version bumps are not missing on `dev`.
- Do not commit unless the user asks. Do not force-push `main`/`master`.

## Boundaries

- Do not edit generated or local-only paths: `.venv/`, `docs/_build/`, `dist/`, `__pycache__/`.
- Do not change `LICENSE`, CI secrets, or publish/release credentials unless explicitly asked.
- Ask before adding runtime dependencies or changing the public API surface in a breaking way.
