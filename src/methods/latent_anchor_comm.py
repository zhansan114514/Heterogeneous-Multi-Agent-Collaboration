from __future__ import annotations

from typing import Any

from src.bridges.anchor_basis import (
    build_random_basis,
    decode_anchor_packet,
    encode_anchor_packet,
    shuffle_anchor_ids,
)
from src.inject.probe_gate import probe_gate
from src.inject.soft_prefix import build_soft_prefix_batch
from src.selection.slot_selector import select_random_slots, select_slots


def run_latent_anchor_comm(
    sender: Any,
    receiver: Any,
    sample: Any,
    *,
    sender_basis: Any,
    receiver_basis: Any,
    slot_count: int = 4,
    slot_span: int = 3,
    topk_anchor: int = 8,
    l1_lambda: float = 0.01,
    prefix_scale: float = 0.5,
    probe_tau: float = 0.0,
    max_new_tokens: int = 32,
    negative_control: str = "none",
) -> dict[str, Any]:
    sender_state = sender.forward_hidden(sample.sender_prompt())
    if negative_control == "random_slot":
        selection = select_random_slots(
            sender_state.hidden_states,
            slot_count=slot_count,
            span_size=slot_span,
            attention_mask=sender_state.attention_mask,
        )
    else:
        selection = select_slots(
            sender_state.hidden_states,
            sender_basis,
            slot_count=slot_count,
            span_size=slot_span,
            attention_mask=sender_state.attention_mask,
        )

    packet = encode_anchor_packet(
        slots=selection.slots,
        sender_basis=sender_basis,
        dst_model=receiver.model_name,
        topk=topk_anchor,
        l1_lambda=l1_lambda,
    )

    decode_basis = receiver_basis
    zero_prefix = False
    method_name = "LatentComm"
    if negative_control == "anchor_shuffle":
        packet = shuffle_anchor_ids(packet)
        method_name = "LatentComm-anchor_shuffle"
    elif negative_control == "random_basis":
        decode_basis = build_random_basis(receiver_basis)
        method_name = "LatentComm-random_basis"
    elif negative_control == "zero_packet":
        zero_prefix = True
        method_name = "LatentComm-zero_packet"
    elif negative_control == "random_slot":
        method_name = "LatentComm-random_slot"

    embedding_stats = receiver.get_token_embedding_norm_stats()
    communication_embeddings = decode_anchor_packet(
        packet=packet,
        receiver_basis=decode_basis,
        prefix_scale=prefix_scale,
        embedding_norm_stats=embedding_stats,
        zero_prefix=zero_prefix,
    ).to(receiver.device)

    gate_decision = probe_gate(
        receiver,
        sample.receiver_prompt(),
        communication_embeddings,
        tau=probe_tau,
    )

    if gate_decision.accepted:
        prefix_batch = build_soft_prefix_batch(
            receiver=receiver,
            prompt=sample.receiver_prompt(),
            communication_embeddings=communication_embeddings,
        )
        prediction = receiver.generate_from_inputs_embeds(
            input_ids=prefix_batch.input_ids,
            inputs_embeds=prefix_batch.inputs_embeds,
            attention_mask=prefix_batch.attention_mask,
            prompt_length=prefix_batch.prompt_length,
            max_new_tokens=max_new_tokens,
        )
    else:
        prediction = receiver.generate(
            sample.receiver_prompt(),
            max_new_tokens=max_new_tokens,
        )

    return {
        "method": method_name,
        "prediction": prediction,
        "aux": {
            "probe_gate": gate_decision.to_dict(),
            "packet": packet.to_dict(),
            "slot_count": len(selection.slots),
        },
    }
