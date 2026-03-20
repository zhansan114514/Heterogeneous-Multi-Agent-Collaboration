from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


def _require_torch() -> Any:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError("Slot selection requires `torch`.") from exc
    return torch, F


@dataclass(slots=True)
class SelectedSlot:
    slot_id: int
    center_index: int
    token_start: int
    token_end: int
    score: float
    hidden_norm: float
    anchor_match: float
    layer_agreement: float
    vector: Any


@dataclass(slots=True)
class SlotSelectionResult:
    slots: list[SelectedSlot]
    scores: list[float]


def _layer_agreement(layer_stack: Any) -> Any:
    torch, F = _require_torch()
    normalized = F.normalize(layer_stack, dim=-1)
    pair_scores = []
    for i in range(normalized.shape[0]):
        for j in range(i + 1, normalized.shape[0]):
            pair_scores.append((normalized[i] * normalized[j]).sum(dim=-1))
    if not pair_scores:
        return torch.zeros(normalized.shape[1], device=normalized.device)
    return torch.stack(pair_scores, dim=0).mean(dim=0)


def _greedy_pick(scores: Any, valid_mask: Any, slot_count: int, min_gap: int) -> list[int]:
    torch, _ = _require_torch()
    remaining_scores = scores.clone()
    selected: list[int] = []
    invalid_value = torch.tensor(float("-inf"), device=remaining_scores.device)
    for _ in range(slot_count):
        masked_scores = torch.where(valid_mask, remaining_scores, invalid_value)
        index = int(masked_scores.argmax().item())
        if not valid_mask[index] or not torch.isfinite(masked_scores[index]):
            break
        selected.append(index)
        left = max(0, index - min_gap)
        right = min(valid_mask.shape[0], index + min_gap + 1)
        valid_mask[left:right] = False
    return selected


def select_slots(
    hidden_states: Sequence[Any],
    anchor_basis: Any,
    *,
    slot_count: int = 4,
    span_size: int = 3,
    layers: Sequence[int] = (-1, -4, -8),
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.25,
    min_gap: int = 2,
    attention_mask: Any | None = None,
) -> SlotSelectionResult:
    torch, F = _require_torch()
    chosen_layers = torch.stack([hidden_states[layer_idx][0] for layer_idx in layers], dim=0)
    aggregated = chosen_layers.mean(dim=0)
    hidden_norm = aggregated.norm(dim=-1)
    layer_agreement = _layer_agreement(chosen_layers)

    basis_vectors = F.normalize(anchor_basis.vectors.to(aggregated.device), dim=-1)
    anchor_match = torch.matmul(F.normalize(aggregated, dim=-1), basis_vectors.T).max(dim=-1).values
    scores = alpha * hidden_norm + beta * anchor_match + gamma * layer_agreement

    valid_mask = torch.ones_like(scores, dtype=torch.bool)
    if attention_mask is not None:
        valid_mask &= attention_mask[0].bool().to(valid_mask.device)
    if valid_mask.shape[0] > 0:
        valid_mask[0] = False
    if valid_mask.shape[0] > 1:
        valid_mask[-1] = False

    selected_indices = _greedy_pick(scores, valid_mask, slot_count, min_gap)
    radius = max(span_size // 2, 0)

    slots: list[SelectedSlot] = []
    for slot_id, center_idx in enumerate(selected_indices):
        start = max(0, center_idx - radius)
        end = min(aggregated.shape[0], center_idx + radius + 1)
        slot_vector = aggregated[start:end].mean(dim=0)
        slots.append(
            SelectedSlot(
                slot_id=slot_id,
                center_index=center_idx,
                token_start=start,
                token_end=end,
                score=float(scores[center_idx].item()),
                hidden_norm=float(hidden_norm[center_idx].item()),
                anchor_match=float(anchor_match[center_idx].item()),
                layer_agreement=float(layer_agreement[center_idx].item()),
                vector=slot_vector,
            )
        )
    return SlotSelectionResult(slots=slots, scores=[float(value) for value in scores.tolist()])


def select_random_slots(
    hidden_states: Sequence[Any],
    *,
    slot_count: int = 4,
    span_size: int = 3,
    layers: Sequence[int] = (-1, -4, -8),
    attention_mask: Any | None = None,
    seed: int = 7,
) -> SlotSelectionResult:
    torch, _ = _require_torch()
    chosen_layers = torch.stack([hidden_states[layer_idx][0] for layer_idx in layers], dim=0)
    aggregated = chosen_layers.mean(dim=0)

    valid_indices = list(range(aggregated.shape[0]))
    if attention_mask is not None:
        valid_indices = [idx for idx in valid_indices if bool(attention_mask[0, idx].item())]
    if valid_indices:
        valid_indices = valid_indices[1:-1]

    generator = torch.Generator(device=aggregated.device)
    generator.manual_seed(seed)
    perm = torch.randperm(len(valid_indices), generator=generator, device=aggregated.device).tolist()
    chosen = [valid_indices[idx] for idx in perm[:slot_count]]
    radius = max(span_size // 2, 0)

    slots: list[SelectedSlot] = []
    for slot_id, center_idx in enumerate(chosen):
        start = max(0, center_idx - radius)
        end = min(aggregated.shape[0], center_idx + radius + 1)
        slot_vector = aggregated[start:end].mean(dim=0)
        slots.append(
            SelectedSlot(
                slot_id=slot_id,
                center_index=center_idx,
                token_start=start,
                token_end=end,
                score=0.0,
                hidden_norm=float(slot_vector.norm().item()),
                anchor_match=0.0,
                layer_agreement=0.0,
                vector=slot_vector,
            )
        )
    return SlotSelectionResult(slots=slots, scores=[])
