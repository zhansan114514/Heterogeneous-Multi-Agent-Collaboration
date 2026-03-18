from __future__ import annotations

from typing import Any


def run_no_comm(
    receiver: Any,
    sample: Any,
    *,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    prediction = receiver.generate(sample.receiver_prompt(), max_new_tokens=max_new_tokens)
    return {"method": "NoComm", "prediction": prediction, "aux": {}}
