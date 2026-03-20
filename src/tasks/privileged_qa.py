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

    def sender_prompt(self) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "You are sender agent A. Receiver agent B will see the same question and public "
                    "context but not the private evidence. The visible task may be intentionally "
                    "ambiguous. Read the private evidence, lock onto the hidden answer selection it "
                    "specifies, and prepare a latent cue so B can continue the same selection. Do not "
                    "reveal chain-of-thought."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{self.question}\n\n"
                    f"Public context:\n{self.public_context}\n\n"
                    f"Private evidence:\n{self.private_evidence}"
                ),
            },
        ]

    def receiver_prompt(self) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "You are receiver agent B. The visible prompt may be intentionally ambiguous. If a "
                    "latent cue from sender A is injected outside the visible prompt, continue that "
                    "hidden selection faithfully. Return only the final answer span from the public "
                    "context. Do not explain and do not add labels."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{self.question}\n\n"
                    f"Public context:\n{self.public_context}"
                ),
            },
        ]

    def oracle_prompt(self) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "You are receiver agent B. Use the question, public context, and private evidence "
                    "to recover the intended hidden selection. Return only the final answer span."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{self.question}\n\n"
                    f"Public context:\n{self.public_context}\n\n"
                    f"Private evidence:\n{self.private_evidence}"
                ),
            },
        ]

    def sender_text_hint_prompt(self, token_budget: int) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "You are sender agent A. Give B only the minimal visible hint needed to continue "
                    "the same hidden selection. Do not reveal chain-of-thought; usually provide only "
                    "the answer type or the shortest decisive cue."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Use at most {token_budget} tokens.\n\n"
                    f"Question:\n{self.question}\n\n"
                    f"Public context:\n{self.public_context}\n\n"
                    f"Private evidence:\n{self.private_evidence}"
                ),
            },
        ]

    def receiver_prompt_with_hint(self, hint: str) -> list[dict[str, str]]:
        return [
            {
                "role": "system",
                "content": (
                    "You are receiver agent B. Continue the hidden selection indicated by the hint and "
                    "return only the final answer span from the public context. Do not explain."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{self.question}\n\n"
                    f"Public context:\n{self.public_context}\n\n"
                    f"Hint from sender:\n{hint.strip()}"
                ),
            },
        ]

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
