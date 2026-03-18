from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class PacketHeader:
    src_agent: str
    dst_agent: str
    src_model: str
    dst_model: str
    bridge_type: str
    payload_type: str
    basis_name: str
    slot_count: int
    confidence: float
    namespace: str = "default"
    ttl_steps: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SparseAnchorSlot:
    slot_id: int
    token_start: int
    token_end: int
    center_index: int
    score: float
    anchor_indices: list[int]
    anchor_values: list[float]
    slot_norm: float
    reconstruction_error: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SparseAnchorPayload:
    slots: list[SparseAnchorSlot]
    normalized: bool
    topk: int
    l1_lambda: float | None = None
    temperature: float | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slots": [slot.to_dict() for slot in self.slots],
            "normalized": self.normalized,
            "topk": self.topk,
            "l1_lambda": self.l1_lambda,
            "temperature": self.temperature,
            "stats": self.stats,
        }


@dataclass(slots=True)
class SemanticPacket:
    header: PacketHeader
    payload: SparseAnchorPayload
    aux: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "header": self.header.to_dict(),
            "payload": self.payload.to_dict(),
            "aux": self.aux,
        }
