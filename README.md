# Huquqim AI

Python code for Huquqim AI: it prepares Uzbek legislation from lex.uz, retrieves relevant articles, and checks that generated answers quote the official text exactly.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make install   # create .venv with runtime, Parquet and dev dependencies
make check     # lint, format check, type check, tests
```

## Layout

| Path | Contents |
| --- | --- |
| `src/huquqim_ml/` | Python package |
| `tests/` | Tests |

## Data

The legal source is the lex.uz crawl in the sibling `lex_uz_data` repository. Prepared corpora and other data artifacts are kept outside this repository and are never committed.
