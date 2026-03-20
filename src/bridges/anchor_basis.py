from __future__ import annotations

import random
from typing import Any

from src.protocols.packet import PacketHeader, SemanticPacket, SparseAnchorPayload, SparseAnchorSlot


def _require_torch() -> Any:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError("Anchor bridge requires `torch`.") from exc
    return torch, F


def compatible(sender_basis: Any, receiver_basis: Any) -> bool:
    return (
        sender_basis.basis_name == receiver_basis.basis_name
        and sender_basis.anchor_names == receiver_basis.anchor_names
    )


def _projected_nnls(
    target: Any,
    basis_subset: Any,
    *,
    steps: int = 40,
    lr: float = 0.15,
    l1_lambda: float = 0.01,
) -> Any:
    torch, _ = _require_torch()
    work_target = target.float()
    work_basis = basis_subset.float()
    coeffs = torch.zeros(
        work_basis.shape[0],
        device=work_target.device,
        dtype=work_target.dtype,
        requires_grad=True,
    )
    for _ in range(steps):
        reconstruction = coeffs @ work_basis
        loss = ((reconstruction - work_target) ** 2).mean() + l1_lambda * coeffs.sum()
        (grad,) = torch.autograd.grad(loss, coeffs)
        coeffs = (coeffs - lr * grad).clamp_min(0.0).detach().requires_grad_(True)
    return coeffs.detach()


def encode_anchor_packet(
    *,
    slots: list[Any],
    sender_basis: Any,
    dst_model: str,
    topk: int = 8,
    l1_lambda: float = 0.01,
    refinement_steps: int = 40,
    refinement_lr: float = 0.15,
) -> SemanticPacket:
    torch, F = _require_torch()
    if not slots:
        raise ValueError("At least one selected slot is required to build a semantic packet.")

    basis_vectors = F.normalize(sender_basis.vectors.to(slots[0].vector.device), dim=-1).float()
    packet_slots: list[SparseAnchorSlot] = []
    reconstruction_errors: list[float] = []

    for slot in slots:
        target = F.normalize(slot.vector, dim=0).float()
        similarities = torch.matmul(basis_vectors, target)
        candidate_count = min(topk, similarities.shape[0])
        preselected = torch.topk(similarities, k=candidate_count).indices
        subset = basis_vectors[preselected]

        coeffs = _projected_nnls(
            target=target,
            basis_subset=subset,
            steps=refinement_steps,
            lr=refinement_lr,
            l1_lambda=l1_lambda,
        )
        if float(coeffs.sum().item()) == 0.0:
            coeffs = similarities[preselected].clamp_min(0.0)
        coeffs = coeffs / coeffs.sum().clamp_min(1e-8)

        reconstruction = coeffs @ subset
        error = float(((reconstruction - target) ** 2).mean().item())
        reconstruction_errors.append(error)

        packet_slots.append(
            SparseAnchorSlot(
                slot_id=slot.slot_id,
                token_start=slot.token_start,
                token_end=slot.token_end,
                center_index=slot.center_index,
                score=float(slot.score),
                anchor_indices=[int(index) for index in preselected.tolist()],
                anchor_values=[float(value) for value in coeffs.tolist()],
                slot_norm=float(slot.vector.norm().item()),
                reconstruction_error=error,
            )
        )

    header = PacketHeader(
        src_agent="sender",
        dst_agent="receiver",
        src_model=sender_basis.model_name,
        dst_model=dst_model,
        bridge_type="anchor_basis",
        payload_type="sparse_anchor",
        basis_name=sender_basis.basis_name,
        slot_count=len(packet_slots),
        confidence=sum(slot.score for slot in packet_slots) / max(len(packet_slots), 1),
    )
    payload = SparseAnchorPayload(
        slots=packet_slots,
        normalized=True,
        topk=topk,
        l1_lambda=l1_lambda,
        stats={"mean_reconstruction_error": sum(reconstruction_errors) / max(len(reconstruction_errors), 1)},
    )
    return SemanticPacket(header=header, payload=payload, aux={})


def shuffle_anchor_ids(packet: SemanticPacket, seed: int = 7) -> SemanticPacket:
    rng = random.Random(seed)
    shuffled_slots: list[SparseAnchorSlot] = []
    for slot in packet.payload.slots:
        indices = list(slot.anchor_indices)
        rng.shuffle(indices)
        shuffled_slots.append(
            SparseAnchorSlot(
                slot_id=slot.slot_id,
                token_start=slot.token_start,
                token_end=slot.token_end,
                center_index=slot.center_index,
                score=slot.score,
                anchor_indices=indices,
                anchor_values=list(slot.anchor_values),
                slot_norm=slot.slot_norm,
                reconstruction_error=slot.reconstruction_error,
            )
        )
    return SemanticPacket(
        header=packet.header,
        payload=SparseAnchorPayload(
            slots=shuffled_slots,
            normalized=packet.payload.normalized,
            topk=packet.payload.topk,
            l1_lambda=packet.payload.l1_lambda,
            temperature=packet.payload.temperature,
            stats=dict(packet.payload.stats),
        ),
        aux=dict(packet.aux),
    )


def build_random_basis(receiver_basis: Any, seed: int = 7) -> Any:
    torch, F = _require_torch()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    random_vectors = torch.randn(receiver_basis.vectors.shape, generator=generator)
    random_vectors = F.normalize(random_vectors, dim=-1)
    return type(receiver_basis)(
        model_name=receiver_basis.model_name,
        basis_name=receiver_basis.basis_name,
        anchor_names=list(receiver_basis.anchor_names),
        layers=receiver_basis.layers,
        vectors=random_vectors,
        metadata={"random_basis": True},
    )


def decode_anchor_packet(
    *,
    packet: SemanticPacket,
    receiver_basis: Any,
    prefix_scale: float = 0.5,
    embedding_norm_stats: dict[str, float] | None = None,
    zero_prefix: bool = False,
) -> Any:
    torch, F = _require_torch()
    if packet.header.basis_name != receiver_basis.basis_name:
        raise ValueError("Packet and receiver basis use different anchor banks.")

    target_norm = prefix_scale
    if embedding_norm_stats is not None:
        target_norm = embedding_norm_stats["mean"] * prefix_scale

    slot_vectors = []
    basis_vectors = receiver_basis.vectors
    for slot in packet.payload.slots:
        if zero_prefix:
            vector = torch.zeros(basis_vectors.shape[1], dtype=basis_vectors.dtype)
        else:
            indices = torch.tensor(slot.anchor_indices, dtype=torch.long)
            values = torch.tensor(slot.anchor_values, dtype=basis_vectors.dtype)
            vector = (values.unsqueeze(-1) * basis_vectors[indices]).sum(dim=0)
            if float(vector.norm().item()) > 0.0:
                vector = F.normalize(vector, dim=0) * target_norm
        slot_vectors.append(vector)
    return torch.stack(slot_vectors, dim=0)
