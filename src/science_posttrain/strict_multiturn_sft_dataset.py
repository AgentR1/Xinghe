"""Multi-turn SFT dataset adapter for strict Qwen chat templates.

veRL's default dataset tokenizes every message in isolation. Qwen3.5 rejects an
isolated system or assistant message, so this adapter tokenizes conversation
prefixes and takes their exact suffix instead.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from verl.utils.dataset.multiturn_sft_dataset import (
    MultiTurnSFTDataset,
    apply_chat_template,
)


def changed_token_span(current: list[int], blank: list[int]) -> tuple[int, int]:
    """Locate message content by comparing it with the same empty message."""
    start = 0
    while start < min(len(current), len(blank)) and current[start] == blank[start]:
        start += 1
    suffix = 0
    while (
        suffix < len(current) - start
        and suffix < len(blank) - start
        and current[len(current) - 1 - suffix] == blank[len(blank) - 1 - suffix]
    ):
        suffix += 1
    return start, len(current) - suffix


class StrictTemplateMultiTurnSFTDataset(MultiTurnSFTDataset):
    def _tokenize_messages(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        enable_thinking: Optional[bool],
    ) -> dict[str, torch.Tensor]:
        processor = self.processor if self.processor is not None else self.tokenizer
        kwargs = {**self.apply_chat_template_kwargs}
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        values = apply_chat_template(
            processor,
            messages=messages,
            tools=tools,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **kwargs,
        )
        values = dict(values)
        # Qwen3.5 inserts an empty <think> block only when an assistant turn is
        # last. It disappears as soon as the next user turn is appended, which
        # breaks prefix tokenization. Remove that transient block consistently.
        if messages and messages[-1]["role"] == "assistant":
            pattern = self.tokenizer.encode(
                "<think>\n\n</think>\n\n", add_special_tokens=False
            )
            ids = values["input_ids"][0].tolist()
            start = -1
            for offset in range(len(ids) - len(pattern), -1, -1):
                if ids[offset : offset + len(pattern)] == pattern:
                    start = offset
                    break
            if start >= 0:
                keep = list(range(start)) + list(range(start + len(pattern), len(ids)))
                values["input_ids"] = values["input_ids"][:, keep]
                values["attention_mask"] = values["attention_mask"][:, keep]
        return values

    def _process_single_message(
        self,
        index: int,
        message: dict[str, Any],
        full_message: list,
        tools: Optional[list[dict[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
    ) -> tuple[list[int], list[int], list[int], dict[str, torch.Tensor]]:
        # A standalone system message is invalid for Qwen3.5. It is included with
        # the first user turn below, so returning an empty segment is intentional.
        if index == 0 and message["role"] == "system":
            empty = torch.empty(0, dtype=torch.long)
            return empty, empty, empty, {}

        current = self._tokenize_messages(
            full_message[: index + 1], tools, enable_thinking
        )
        current_ids = current["input_ids"][0]
        current_attention = current["attention_mask"][0]

        prefix_messages = full_message[:index]
        prefix_has_user = any(item["role"] == "user" for item in prefix_messages)
        if prefix_has_user:
            prefix = self._tokenize_messages(prefix_messages, tools, enable_thinking)
            prefix_ids = prefix["input_ids"][0]
            prefix_length = len(prefix_ids)
            if not torch.equal(current_ids[:prefix_length], prefix_ids):
                raise ValueError(
                    "Chat-template prefix changed while appending a message"
                )
        else:
            prefix_length = 0

        input_ids = current_ids[prefix_length:]
        attention_mask = current_attention[prefix_length:]
        if message["role"] == "assistant":
            # Do not infer the assistant-header length from generation_prompt.
            # Qwen3.5's generation prompt contains a transient empty <think>
            # block which _tokenize_messages removes.  Using that stale length
            # masks the first (and often every) action token.  Comparing against
            # an otherwise-identical empty assistant turn isolates the content
            # tokens regardless of template-specific headers and terminators.
            blank_messages = [dict(item) for item in full_message[: index + 1]]
            blank_messages[-1]["content"] = ""
            blank = self._tokenize_messages(blank_messages, tools, enable_thinking)
            content_start, content_end = changed_token_span(
                current_ids.tolist(), blank["input_ids"][0].tolist()
            )
            relative_start = max(0, content_start - prefix_length)
            relative_end = max(relative_start, content_end - prefix_length)
            loss_mask = torch.zeros_like(attention_mask)
            loss_mask[relative_start:relative_end] = 1
            if not loss_mask.any():
                raise ValueError("Assistant content produced no trainable tokens")
        else:
            loss_mask = torch.zeros_like(attention_mask)
        return input_ids, loss_mask, attention_mask, {}
