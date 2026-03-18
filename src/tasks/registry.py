from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    name: str
    dataset_type: str
    relative_path: str
    description: str

    def resolve_path(self, repo_root: str | Path) -> Path:
        return Path(repo_root) / self.relative_path


def get_builtin_datasets() -> dict[str, DatasetSpec]:
    return {
        "privileged_qa_demo": DatasetSpec(
            name="privileged_qa_demo",
            dataset_type="privileged_qa",
            relative_path="data/privileged_qa_demo.jsonl",
            description="Small built-in privileged QA smoke-test dataset.",
        ),
    }


def list_builtin_datasets() -> list[DatasetSpec]:
    return list(get_builtin_datasets().values())


def resolve_dataset_spec(name: str) -> DatasetSpec:
    registry = get_builtin_datasets()
    try:
        return registry[name]
    except KeyError as exc:
        known = ", ".join(sorted(registry))
        raise ValueError(f"Unknown dataset '{name}'. Available datasets: {known}") from exc
