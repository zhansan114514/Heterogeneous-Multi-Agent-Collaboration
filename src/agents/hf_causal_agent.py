from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


def _require_hf_dependencies() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "This project requires `torch` and `transformers` to run model code. "
            "Install the dependencies from `pyproject.toml` in a Python 3.10-3.13 environment."
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer


@dataclass(slots=True)
class HiddenForwardResult:
    input_ids: Any
    attention_mask: Any
    hidden_states: Sequence[Any]
    logits: Any
    prompt_text: str
    attentions: Any | None = None


class HFCausalAgent:
    def __init__(
        self,
        model_name_or_path: str,
        *,
        device_map: str = "auto",
        torch_dtype: str | None = "auto",
        trust_remote_code: bool = True,
        load_now: bool = True,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.trust_remote_code = trust_remote_code
        self.tokenizer = None
        self.model = None
        self.torch = None
        if load_now:
            self.load()

    def load(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return

        torch, AutoModelForCausalLM, AutoTokenizer = _require_hf_dependencies()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=self.trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = getattr(torch, self.torch_dtype) if self.torch_dtype not in (None, "auto") else self.torch_dtype
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            device_map=self.device_map,
            torch_dtype=dtype,
            trust_remote_code=self.trust_remote_code,
        )
        self.model.eval()

    @property
    def model_name(self) -> str:
        return self.model_name_or_path

    @property
    def device(self) -> Any:
        self.load()
        return next(self.model.parameters()).device

    def _render_prompt(self, prompt: str | list[dict[str, str]]) -> str:
        self.load()
        if isinstance(prompt, str):
            return prompt
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n".join(f"{item['role']}: {item['content']}" for item in prompt)

    def encode_prompt(self, prompt: str | list[dict[str, str]]) -> dict[str, Any]:
        prompt_text = self._render_prompt(prompt)
        encoded = self.tokenizer(prompt_text, return_tensors="pt")
        return {
            "input_ids": encoded["input_ids"].to(self.device),
            "attention_mask": encoded["attention_mask"].to(self.device),
            "prompt_text": prompt_text,
        }

    def embed_tokens(self, input_ids: Any) -> Any:
        self.load()
        return self.model.get_input_embeddings()(input_ids.to(self.device))

    def forward_hidden(
        self,
        prompt: str | list[dict[str, str]],
        *,
        output_attentions: bool = False,
    ) -> HiddenForwardResult:
        encoded = self.encode_prompt(prompt)
        with self.torch.no_grad():
            outputs = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                output_hidden_states=True,
                output_attentions=output_attentions,
                use_cache=False,
            )
        return HiddenForwardResult(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            hidden_states=outputs.hidden_states,
            logits=outputs.logits,
            prompt_text=encoded["prompt_text"],
            attentions=outputs.attentions if output_attentions else None,
        )

    def forward_from_inputs_embeds(
        self,
        inputs_embeds: Any,
        attention_mask: Any,
        *,
        output_hidden_states: bool = False,
    ) -> Any:
        self.load()
        embed_dtype = self.model.get_input_embeddings().weight.dtype
        with self.torch.no_grad():
            return self.model(
                inputs_embeds=inputs_embeds.to(self.device, dtype=embed_dtype),
                attention_mask=attention_mask.to(self.device),
                output_hidden_states=output_hidden_states,
                use_cache=False,
            )

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        *,
        max_new_tokens: int = 32,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> str:
        encoded = self.encode_prompt(prompt)
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
        if generation_kwargs:
            kwargs.update(generation_kwargs)
        with self.torch.no_grad():
            output_ids = self.model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs,
            )
        generated_ids = output_ids[:, encoded["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

    def generate_from_inputs_embeds(
        self,
        *,
        input_ids: Any,
        inputs_embeds: Any,
        attention_mask: Any,
        prompt_length: int,
        max_new_tokens: int = 32,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> str:
        self.load()
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
        if generation_kwargs:
            kwargs.update(generation_kwargs)
        embed_dtype = self.model.get_input_embeddings().weight.dtype
        with self.torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_ids.to(self.device),
                inputs_embeds=inputs_embeds.to(self.device, dtype=embed_dtype),
                attention_mask=attention_mask.to(self.device),
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs,
            )
        generated_ids = output_ids[:, prompt_length:]
        return self.tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()

    def get_input_embeddings_weight(self) -> Any:
        self.load()
        return self.model.get_input_embeddings().weight.detach()

    def get_lm_head_weight(self) -> Any:
        self.load()
        lm_head = getattr(self.model, "lm_head", None)
        return None if lm_head is None else lm_head.weight.detach()

    def get_token_embedding_norm_stats(self) -> dict[str, float]:
        weights = self.get_input_embeddings_weight().float()
        norms = weights.norm(dim=-1)
        return {
            "mean": float(norms.mean().item()),
            "std": float(norms.std().item()),
            "p25": float(self.torch.quantile(norms, 0.25).item()),
            "p50": float(self.torch.quantile(norms, 0.50).item()),
            "p75": float(self.torch.quantile(norms, 0.75).item()),
        }
