from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.utils.io import read_jsonl


@dataclass(slots=True)
class GSM8KPrivilegedSample:
    sample_id: str
    question: str
    private_scaffold: str
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def sender_prompt(self) -> str:
        return (
            "You are the sender agent for a math reasoning task. "
            "Use the scaffold privately and prepare a latent message.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Private scaffold:\n{self.private_scaffold}\n"
        )

    def receiver_prompt(self) -> str:
        return (
            "You are the receiver agent for a math reasoning task. "
            "Answer the question. Return only the final answer.\n\n"
            f"Question:\n{self.question}\n"
        )

    def oracle_prompt(self) -> str:
        return (
            "You are the receiver agent for a math reasoning task. "
            "Use the question and the scaffold. Return only the final answer.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Private scaffold:\n{self.private_scaffold}\n"
        )

    def sender_text_hint_prompt(self, token_budget: int) -> str:
        return (
            f"Provide at most {token_budget} tokens of short mathematical hint. "
            "Do not reveal chain-of-thought.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Private scaffold:\n{self.private_scaffold}\n"
        )

    def receiver_prompt_with_hint(self, hint: str) -> str:
        return (
            "Use the question and the hint to answer. Return only the final answer.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Hint:\n{hint.strip()}\n"
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GSM8KPrivilegedSample":
        return cls(
            sample_id=payload["sample_id"],
            question=payload["question"],
            private_scaffold=payload["private_scaffold"],
            answer=payload["answer"],
            metadata=payload.get("metadata", {}),
        )


def load_gsm8k_small(path: str, max_samples: int | None = None) -> list[GSM8KPrivilegedSample]:
    records = [GSM8KPrivilegedSample.from_dict(item) for item in read_jsonl(path)]
    if max_samples is not None:
        records = records[:max_samples]
    return records
