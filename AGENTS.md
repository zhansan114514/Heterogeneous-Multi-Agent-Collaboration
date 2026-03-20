# Repository Guidelines

## Project Structure & Module Organization
`src/` contains the Python package. Keep core model wrappers in `src/agents/`, anchor construction in `src/basis/`, communication methods in `src/methods/`, injection logic in `src/inject/`, dataset loaders in `src/tasks/`, CLI evaluation in `src/eval/`, and shared helpers in `src/utils/`. Protocol and selection primitives live in `src/protocols/` and `src/selection/`. Demo data is stored in `data/` as JSONL. Runtime outputs such as anchor caches, downloaded datasets, and run summaries are written under `artifacts/` when commands are executed.

## Build, Test, and Development Commands
Use Python `3.10` to `3.13`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m src.eval.run_pairwise_anchor --list-datasets
python -m src.eval.run_pairwise_anchor --sender-model Qwen/Qwen2.5-0.5B-Instruct --receiver-model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --dataset privileged_qa_demo --output-dir artifacts/runs/smoke --basis-cache-dir artifacts/anchors --max-samples 3 --skip-text-comm --skip-oracle
```

Use `huggingface-cli login` before the first run if a model requires authentication.

## Coding Style & Naming Conventions
Follow the existing Python style: 4-space indentation, type hints on public functions, and concise docless modules unless extra context is necessary. Use `snake_case` for files, functions, and variables; use `PascalCase` for classes and dataclasses such as `PrivilegedQASample`. Prefer `pathlib.Path` for filesystem paths and keep imports grouped as standard library, third-party, and local modules. No formatter or linter is configured yet, so match the surrounding file closely.

## Testing Guidelines
There is no dedicated `tests/` suite yet. Validate changes with a small CLI smoke test against `privileged_qa_demo` and keep `--max-samples` low for quick checks. When adding a new dataset loader or method, include a reproducible command and verify that `basis_report.json`, `records.jsonl`, and `summary.json` are produced.

## Commit & Pull Request Guidelines
Recent history uses short, direct commit subjects such as `add dataset` and `Initialize repository`. Keep commits focused and imperative. In pull requests, describe the affected module, the exact evaluation command used, any model or dataset requirements, and whether the change modifies output artifacts or Hugging Face download behavior. Do not commit `__pycache__/`, model weights, or generated `artifacts/` output.
