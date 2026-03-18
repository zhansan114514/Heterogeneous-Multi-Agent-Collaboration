from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.io import ensure_dir, write_jsonl


def _require_datasets() -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Downloading datasets requires the `datasets` package. "
            "Install project dependencies from `pyproject.toml`."
        ) from exc
    return load_dataset


@dataclass(frozen=True, slots=True)
class DownloadableDatasetSpec:
    name: str
    dataset_type: str
    hf_dataset: str
    hf_config: str | None
    default_split: str
    description: str


def list_downloadable_datasets() -> list[DownloadableDatasetSpec]:
    return [
        DownloadableDatasetSpec(
            name="gsm8k",
            dataset_type="gsm8k_small",
            hf_dataset="gsm8k",
            hf_config="main",
            default_split="test",
            description="Downloads GSM8K and converts it into privileged scaffold format.",
        ),
    ]


def resolve_downloadable_dataset(name: str) -> DownloadableDatasetSpec:
    registry = {item.name: item for item in list_downloadable_datasets()}
    try:
        return registry[name]
    except KeyError as exc:
        known = ", ".join(sorted(registry))
        raise ValueError(f"Unknown downloadable dataset '{name}'. Available datasets: {known}") from exc


def _extract_gsm8k_fields(answer_text: str) -> tuple[str, str]:
    parts = re.split(r"\s*####\s*", answer_text, maxsplit=1)
    if len(parts) == 2:
        scaffold, answer = parts
        return scaffold.strip(), answer.strip()
    return answer_text.strip(), answer_text.strip()


def _convert_gsm8k_records(raw_dataset: Any, split: str, config: str | None) -> list[dict[str, Any]]:
    converted = []
    for index, row in enumerate(raw_dataset):
        private_scaffold, answer = _extract_gsm8k_fields(row["answer"])
        converted.append(
            {
                "sample_id": f"gsm8k-{split}-{index}",
                "question": row["question"],
                "private_scaffold": private_scaffold,
                "answer": answer,
                "metadata": {
                    "source_dataset": "gsm8k",
                    "source_split": split,
                    "source_config": config,
                },
            }
        )
    return converted


def download_dataset_to_jsonl(
    dataset_name: str,
    *,
    output_dir: str | Path,
    split: str | None = None,
    config: str | None = None,
) -> tuple[str, Path]:
    spec = resolve_downloadable_dataset(dataset_name)
    target_split = split or spec.default_split
    target_config = config if config is not None else spec.hf_config
    output_root = ensure_dir(output_dir)

    safe_config = target_config or "default"
    output_path = output_root / f"{spec.name}__{safe_config}__{target_split}.jsonl"
    if output_path.exists():
        return spec.dataset_type, output_path

    load_dataset = _require_datasets()
    raw_dataset = load_dataset(spec.hf_dataset, name=target_config, split=target_split)

    if spec.name == "gsm8k":
        converted_records = _convert_gsm8k_records(raw_dataset, split=target_split, config=target_config)
    else:
        raise ValueError(f"No conversion adapter implemented for dataset '{spec.name}'.")

    write_jsonl(output_path, converted_records)
    return spec.dataset_type, output_path
