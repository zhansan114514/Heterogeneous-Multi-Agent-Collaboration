from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SoftPrefixBatch:
    input_ids: Any
    inputs_embeds: Any
    attention_mask: Any
    prefix_length: int
    prompt_length: int


def build_soft_prefix_batch(
    receiver: Any,
    prompt: str,
    communication_embeddings: Any,
) -> SoftPrefixBatch:
    encoded = receiver.encode_prompt(prompt)
    prompt_embeds = receiver.embed_tokens(encoded["input_ids"])
    prefix = communication_embeddings.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype).unsqueeze(0)
    inputs_embeds = receiver.torch.cat([prefix, prompt_embeds], dim=1)

    prefix_mask = receiver.torch.ones(
        (encoded["attention_mask"].shape[0], prefix.shape[1]),
        dtype=encoded["attention_mask"].dtype,
        device=encoded["attention_mask"].device,
    )
    attention_mask = receiver.torch.cat([prefix_mask, encoded["attention_mask"]], dim=1)

    prefix_ids = receiver.torch.full(
        (encoded["input_ids"].shape[0], prefix.shape[1]),
        fill_value=receiver.tokenizer.pad_token_id,
        dtype=encoded["input_ids"].dtype,
        device=encoded["input_ids"].device,
    )
    input_ids = receiver.torch.cat([prefix_ids, encoded["input_ids"]], dim=1)
    return SoftPrefixBatch(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        prefix_length=int(prefix.shape[1]),
        prompt_length=int(input_ids.shape[1]),
    )
