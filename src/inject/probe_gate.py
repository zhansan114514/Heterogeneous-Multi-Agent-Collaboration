from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.inject.soft_prefix import build_soft_prefix_batch


@dataclass(slots=True)
class ProbeGateDecision:
    accepted: bool
    delta: float
    base_max_logprob: float
    injected_max_logprob: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_gate(
    receiver: Any,
    prompt: str,
    communication_embeddings: Any,
    *,
    tau: float = 0.0,
) -> ProbeGateDecision:
    base_forward = receiver.forward_hidden(prompt)
    injected_batch = build_soft_prefix_batch(receiver, prompt, communication_embeddings)
    injected_forward = receiver.forward_from_inputs_embeds(
        injected_batch.inputs_embeds,
        injected_batch.attention_mask,
    )

    log_softmax = receiver.torch.nn.functional.log_softmax
    base_scores = log_softmax(base_forward.logits[:, -1, :], dim=-1)
    injected_scores = log_softmax(injected_forward.logits[:, -1, :], dim=-1)

    base_max = float(base_scores.max(dim=-1).values.item())
    injected_max = float(injected_scores.max(dim=-1).values.item())
    delta = injected_max - base_max

    base_token = int(base_scores.argmax(dim=-1).item())
    injected_token = int(injected_scores.argmax(dim=-1).item())
    eos_id = receiver.tokenizer.eos_token_id

    if eos_id is not None and injected_token == eos_id and base_token != eos_id:
        return ProbeGateDecision(
            accepted=False,
            delta=delta,
            base_max_logprob=base_max,
            injected_max_logprob=injected_max,
            reason="rejected_due_to_early_eos",
        )

    return ProbeGateDecision(
        accepted=delta > tau,
        delta=delta,
        base_max_logprob=base_max,
        injected_max_logprob=injected_max,
        reason="accepted" if delta > tau else "rejected_by_threshold",
    )
