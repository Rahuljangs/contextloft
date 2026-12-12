"""Run ``python -m contextloft.demo`` for an offline persistence demonstration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from . import CompletedEvent, StateBridge, StreamingService, TokenEvent
from .testing import DeterministicBackend


def run_demo(directory: str | Path) -> dict:
    """Demonstrate real disk restore and streaming with synthetic integer tokens."""
    root = Path(directory)
    prompt = list(range(9))
    backend = DeterministicBackend()
    expected = backend.generate(backend.new_state(), prompt, 3)
    with StateBridge(backend, root / "prefix", disk_budget_bytes=1_000_000) as bridge:
        first = bridge.generate(prompt, max_tokens=3)
    # Reopen with a fresh backend: reuse cannot be attributed to retained RAM.
    with StateBridge(DeterministicBackend(), root / "prefix", 1_000_000) as bridge:
        restored = bridge.generate(prompt, max_tokens=3)
    if restored.token_ids != expected.token_ids or restored.reused_tokens != 8:
        raise RuntimeError("Restored execution did not match the independent native request")

    def factory():
        return StateBridge(DeterministicBackend(), root / "stream", 1_000_000)

    delivered = []
    with StreamingService(factory, queue_size=2) as service:
        with service.stream(prompt, max_tokens=3) as request:
            for event in request:
                if isinstance(event, TokenEvent):
                    delivered.append(event.token_id)
                elif isinstance(event, CompletedEvent):
                    completed = event.result
    if delivered != expected.token_ids or completed.token_ids != expected.token_ids:
        raise RuntimeError("Streaming output differs from buffered execution")
    return {"backend": "deterministic CPU contract example (not a language model)",
            "first_cache_source": first.cache_source,
            "reopened_cache_source": restored.cache_source,
            "reused_tokens": restored.reused_tokens, "token_ids": restored.token_ids,
            "native_parity": True, "streaming_parity": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store-dir", type=Path, help="Keep demo checkpoints here; default is temporary")
    arguments = parser.parse_args()
    if arguments.store_dir is None:
        with tempfile.TemporaryDirectory(prefix="contextloft-demo-") as directory:
            result = run_demo(directory)
    else:
        result = run_demo(arguments.store_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
