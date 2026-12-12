"""A deterministic CPU contract backend for examples and integration tests.

This is not a language model. Its output depends on prefill operation boundaries
as well as token history, making incorrect restoration visible without weights,
accelerators, external services, or third-party dependencies.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .types import Generation, GenerationCancelled


class DeterministicBackend:
    """Operation-sensitive integer-token backend with JSON checkpoint payloads.

    ``state_bytes`` reports a logical token/block size, not Python process memory.
    A fresh instance always has the same versioned identity. Its token IDs are
    synthetic integers and its optional diagnostic logprobs are not probabilities.
    """

    chunk_size = 4
    max_context_tokens = 10000

    @property
    def identity(self) -> dict:
        return {"backend": "contextloft-deterministic-v1", "chunk_size": self.chunk_size,
                "max_context_tokens": self.max_context_tokens, "policy": "integer-oracle"}

    def new_state(self) -> dict:
        return {"tokens": [], "blocks": []}

    def clone_state(self, state: dict) -> dict:
        return copy.deepcopy(state)

    def offset(self, state: dict) -> int:
        return len(state["tokens"])

    def state_bytes(self, state: dict) -> int:
        return 8 * (len(state["tokens"]) + len(state["blocks"]))

    def prefill(self, state: dict, token_ids: list[int]) -> None:
        if not token_ids or len(token_ids) > self.chunk_size:
            raise ValueError("prefill requires one nonempty block no larger than chunk_size")
        if any(type(token) is not int or token < 0 for token in token_ids):
            raise ValueError("Token IDs must be nonnegative integers")
        if self.offset(state) + len(token_ids) > self.max_context_tokens:
            raise ValueError("Context capacity exceeded")
        state["tokens"].extend(token_ids)
        state["blocks"].append(len(token_ids))

    def generate(self, state, token_ids, max_tokens, capture_logprobs=False, *,
                 on_token=None, cancel=None) -> Generation:
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")

        def check():
            if cancel is not None and cancel():
                raise GenerationCancelled("Deterministic generation cancelled")

        check()
        remaining = list(token_ids)
        if not remaining:
            raise ValueError("At least one unprocessed input token is required")
        if self.offset(state) + len(remaining) + max_tokens > self.max_context_tokens:
            raise ValueError("Context capacity exceeded")
        while len(remaining) > 1:
            check()
            size = min(self.chunk_size, len(remaining) - 1)
            self.prefill(state, remaining[:size])
            remaining = remaining[size:]
        self.prefill(state, remaining)
        output, diagnostics = [], []
        for _ in range(max_tokens):
            check()
            token = (sum(state["tokens"]) + sum(
                (index + 1) * size for index, size in enumerate(state["blocks"])
            )) % 101
            output.append(token)
            diagnostic = (token, tuple(state["blocks"]))
            diagnostics.append(diagnostic)
            self.prefill(state, [token])
            if on_token is not None:
                on_token(token, diagnostic if capture_logprobs else None)
            check()
        return Generation(output, diagnostics if capture_logprobs else None)

    def save_state(self, state, path: Path, metadata: dict) -> None:
        path.write_text(json.dumps({"state": state, "metadata": metadata}), encoding="utf-8")

    def load_state(self, path: Path, metadata: dict) -> dict:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["metadata"] != metadata:
            raise ValueError("Embedded checkpoint metadata differs")
        state = payload["state"]
        if type(state) is not dict or set(state) != {"tokens", "blocks"}:
            raise ValueError("Invalid deterministic state")
        if (type(state["tokens"]) is not list or type(state["blocks"]) is not list
                or any(type(t) is not int or t < 0 for t in state["tokens"])
                or any(type(n) is not int or not 1 <= n <= self.chunk_size for n in state["blocks"])
                or sum(state["blocks"]) != len(state["tokens"])
                or len(state["tokens"]) > self.max_context_tokens):
            raise ValueError("Invalid deterministic state layout")
        return state

    def synchronize(self) -> None:
        pass

    def release_memory(self) -> None:
        pass
