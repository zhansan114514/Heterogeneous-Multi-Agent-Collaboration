from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from src.basis.anchor_bank import AnchorBank
from src.utils.io import ensure_dir


def _require_torch() -> Any:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError("Anchor basis building requires `torch`.") from exc
    return torch, F


@dataclass(slots=True)
class AnchorBasis:
    model_name: str
    basis_name: str
    anchor_names: list[str]
    layers: tuple[int, ...]
    vectors: Any
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate_compatible(self, other: "AnchorBasis") -> None:
        if self.basis_name != other.basis_name:
            raise ValueError(f"Basis mismatch: {self.basis_name} != {other.basis_name}")
        if self.anchor_names != other.anchor_names:
            raise ValueError("Anchor ordering mismatch between basis objects.")

    def index_of(self, anchor_name: str) -> int:
        return self.anchor_names.index(anchor_name)

    def save(self, path: str | Path) -> None:
        torch, _ = _require_torch()
        path_obj = Path(path)
        ensure_dir(path_obj.parent)
        torch.save(
            {
                "model_name": self.model_name,
                "basis_name": self.basis_name,
                "anchor_names": self.anchor_names,
                "layers": self.layers,
                "vectors": self.vectors.cpu(),
                "metadata": self.metadata,
            },
            path_obj,
        )

    @classmethod
    def load(cls, path: str | Path) -> "AnchorBasis":
        torch, _ = _require_torch()
        payload = torch.load(Path(path), map_location="cpu")
        return cls(
            model_name=payload["model_name"],
            basis_name=payload["basis_name"],
            anchor_names=list(payload["anchor_names"]),
            layers=tuple(payload["layers"]),
            vectors=payload["vectors"],
            metadata=payload.get("metadata", {}),
        )


def _pool_template_hidden(agent: Any, text: str, layers: Sequence[int]) -> Any:
    torch, F = _require_torch()
    forward_result = agent.forward_hidden(text)
    pooled_layers = []
    for layer_idx in layers:
        layer_hidden = forward_result.hidden_states[layer_idx][0]
        pooled_layers.append(layer_hidden.mean(dim=0))
    pooled = torch.stack(pooled_layers, dim=0).mean(dim=0)
    return F.normalize(pooled, dim=0)


def build_anchor_basis(
    agent: Any,
    anchor_bank: AnchorBank,
    *,
    layers: Sequence[int] = (-1, -4, -8),
) -> AnchorBasis:
    torch, F = _require_torch()
    vectors = []
    per_anchor_similarity: dict[str, float] = {}
    for anchor in anchor_bank.anchors:
        template_vectors = [_pool_template_hidden(agent, template, layers) for template in anchor.templates]
        stacked = torch.stack(template_vectors, dim=0)
        mean_vector = F.normalize(stacked.mean(dim=0), dim=0)
        vectors.append(mean_vector)
        if len(template_vectors) > 1:
            cosine_matrix = torch.matmul(stacked, stacked.T)
            per_anchor_similarity[anchor.name] = float(cosine_matrix.mean().item())
    basis_tensor = torch.stack(vectors, dim=0).cpu()
    return AnchorBasis(
        model_name=agent.model_name,
        basis_name=anchor_bank.version,
        anchor_names=anchor_bank.anchor_names,
        layers=tuple(layers),
        vectors=basis_tensor,
        metadata={"template_self_similarity": per_anchor_similarity},
    )


def load_or_build_anchor_basis(
    agent: Any,
    anchor_bank: AnchorBank,
    cache_path: str | Path,
    *,
    layers: Sequence[int] = (-1, -4, -8),
    rebuild: bool = False,
) -> AnchorBasis:
    path_obj = Path(cache_path)
    if path_obj.exists() and not rebuild:
        return AnchorBasis.load(path_obj)
    basis = build_anchor_basis(agent, anchor_bank, layers=layers)
    basis.save(path_obj)
    return basis


def sanity_check_anchor_basis(basis: AnchorBasis) -> dict[str, Any]:
    torch, _ = _require_torch()
    vectors = basis.vectors
    cosine = torch.matmul(vectors, vectors.T)
    identity = torch.eye(cosine.shape[0], device=cosine.device)
    off_diag = cosine.masked_fill(identity.bool(), 0.0)
    return {
        "anchor_count": int(vectors.shape[0]),
        "hidden_dim": int(vectors.shape[1]),
        "mean_off_diag_cosine": float(off_diag.sum().item() / max(vectors.shape[0] * (vectors.shape[0] - 1), 1)),
        "max_off_diag_cosine": float(off_diag.max().item()),
    }
