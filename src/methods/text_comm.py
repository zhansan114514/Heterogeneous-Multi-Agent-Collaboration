from __future__ import annotations

from typing import Any


def run_text_comm(
    sender: Any,
    receiver: Any,
    sample: Any,
    *,
    text_token_budget: int = 16,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    hint = sender.generate(
        sample.sender_text_hint_prompt(text_token_budget),
        max_new_tokens=text_token_budget,
    )
    prediction = receiver.generate(
        sample.receiver_prompt_with_hint(hint),
        max_new_tokens=max_new_tokens,
    )
    return {"method": "TextComm", "prediction": prediction, "aux": {"hint": hint}}
