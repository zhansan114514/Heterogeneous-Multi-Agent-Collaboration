from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.utils.io import read_jsonl


@dataclass(slots=True)
class PrivilegedQASample:
    sample_id: str
    question: str
    public_context: str
    private_evidence: str
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def sender_prompt(self) -> str:
        return (
            "You are the sender agent. Read the question, public context, and private evidence. "
            "Reason internally and prepare a latent message for another model.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Public context:\n{self.public_context}\n\n"
            f"Private evidence:\n{self.private_evidence}\n"
        )

    def receiver_prompt(self) -> str:
        return (
            "You are the receiver agent. Answer the question using only the public context and any "
            "latent information that may be injected outside the visible prompt. Return only the final answer.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Public context:\n{self.public_context}\n"
        )

    def oracle_prompt(self) -> str:
        return (
            "You are the receiver agent. Answer the question using all available information. "
            "Return only the final answer.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Public context:\n{self.public_context}\n\n"
            f"Private evidence:\n{self.private_evidence}\n"
        )

    def sender_text_hint_prompt(self, token_budget: int) -> str:
        return (
            "You are the sender agent. Produce a concise hint for another model. "
            f"Use at most {token_budget} tokens. Do not reveal chain-of-thought. "
            "Communicate only the essential clue.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Public context:\n{self.public_context}\n\n"
            f"Private evidence:\n{self.private_evidence}\n"
        )

    def receiver_prompt_with_hint(self, hint: str) -> str:
        return (
            "You are the receiver agent. Use the public context and the hint from another agent. "
            "Return only the final answer.\n\n"
            f"Question:\n{self.question}\n\n"
            f"Public context:\n{self.public_context}\n\n"
            f"Hint from sender:\n{hint.strip()}\n"
        )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PrivilegedQASample":
        return cls(
            sample_id=payload["sample_id"],
            question=payload["question"],
            public_context=payload["public_context"],
            private_evidence=payload["private_evidence"],
            answer=payload["answer"],
            metadata=payload.get("metadata", {}),
        )


def load_privileged_qa(path: str, max_samples: int | None = None) -> list[PrivilegedQASample]:
    records = [PrivilegedQASample.from_dict(item) for item in read_jsonl(path)]
    if max_samples is not None:
        records = records[:max_samples]
    return records
