# ContextLoft

**Save a language model’s KV cache to disk and reuse it when the next prompt starts with the same tokens.**

![ContextLoft saves the KV cache, checks the model, runtime and token prefix, then restores eight of nine input tokens in a synthetic CPU demo.](https://raw.githubusercontent.com/Rahuljangs/contextloft/main/docs/diagrams/overview.svg)

ContextLoft is a small Python library for persisting exact token-prefix and
incremental-session state from a compatible inference backend. It combines a
checksummed disk store, optional retained-state RAM cache, and serial token
streaming with explicit cancellation and commit semantics.

Use it when you control the inference runtime and repeatedly process identical
token prefixes or resume saved conversations. The core has **no third-party
runtime dependencies**. A deterministic CPU example runs offline; an optional
adapter supports a restricted set of local MLX models on Apple Silicon.

This is an alpha library extracted from ContextLoft research. It does not learn
new weights, retrieve semantically related text, replace RAG, or make active
model state fit within a fixed total-memory limit. No model weights or datasets
are included, and the core makes no network requests.

## Install and try it

Python 3.10+ on **Linux or macOS**. Windows is unsupported because the store
uses POSIX advisory locking. Checkpoints belong on a local filesystem.

```sh
python -m pip install contextloft
python -m contextloft.demo
```

The demo computes synthetic tokens, closes the store, reopens it with a fresh
backend, and verifies disk reuse and streaming against native execution.
Expect `reopened_cache_source: "disk_prefix"`, `reused_tokens: 8`, and both
parity checks to be `true`. It is a contract example, not a language model.
Use `contextloft-demo --store-dir .contextloft/demo` to keep its checkpoints.

For a source checkout before the first release:

```sh
python -m pip install .
python -m contextloft.demo
```

## Reuse an exact prefix

```python
from tempfile import TemporaryDirectory

from contextloft import StateBridge
from contextloft.testing import DeterministicBackend

with TemporaryDirectory() as directory:
    with StateBridge(DeterministicBackend(), directory,
                     disk_budget_bytes=1_000_000) as bridge:
        first = bridge.generate(list(range(9)), max_tokens=3)

    # A fresh bridge and backend restore the shared eight-token prefix.
    with StateBridge(DeterministicBackend(), directory,
                     disk_budget_bytes=1_000_000) as bridge:
        second = bridge.generate(list(range(8)) + [99], max_tokens=3)
        print(second.cache_source, second.reused_tokens)  # disk_prefix 8
```

The default `ram_budget_bytes=0` retains no inactive backend states in RAM.
Set a positive budget to retain a small pool, or call `bridge.set_growth(False)`
to read existing prefixes without admitting new ones.

Prefix reuse requires an **identical token prefix and complete numerical
identity**, a native prefill boundary, and at least one unprocessed input token.
Similar text, matching suffixes, and an entire cached prompt are insufficient.
Short prompts may have no reusable boundary.

## Resume an incremental session

```python
# Inside a live StateBridge context:
initial_ids = list(range(9))
first = bridge.generate(initial_ids, max_tokens=3, session_id="chat-1")
history = initial_ids + first.token_ids
second = bridge.generate(history + [77, 78], max_tokens=3, session_id="chat-1")
assert second.session_committed
```

Always supply the **complete previous input and emitted output IDs plus new
input**. Do not decode and re-encode old tokens to reconstruct this history.
For language models, applying a chat template is the caller's responsibility.

Stateless requests preserve the backend's full-prompt execution. Sessions
preserve its incremental execution; those two numerical references can differ.
Divergent history raises `SessionHistoryMismatch`. Lost or corrupt session
state raises `SessionStateUnavailable` instead of silently recomputing it.
`reset_session()` explicitly forgets that reference. Sessions require admission
enabled and a large enough disk budget to commit their updated state.

## Stream with bounded token delivery

```python
from tempfile import TemporaryDirectory
from contextloft import CompletedEvent, StateBridge, StreamingService, TokenEvent
from contextloft.testing import DeterministicBackend

with TemporaryDirectory() as directory:
    def factory():
        # Construct the backend and bridge on their owner thread.
        return StateBridge(DeterministicBackend(), directory, 1_000_000)

    with StreamingService(factory, queue_size=8) as service:
        with service.stream(list(range(9)), max_tokens=3) as request:
            for event in request:
                if isinstance(event, TokenEvent):
                    print(event.token_id)
                elif isinstance(event, CompletedEvent):
                    print(event.result.cache_source)
```

Tokens are provisional until completion. Exiting an unfinished request cancels
and waits for cleanup. Cancellation before session commit preserves the prior
session; once commit begins, it may finish despite cancellation. Receipt and
error handling are documented in [the API guide](docs/API.md).

Only the delivery queue is bounded. Slow consumers apply backpressure; pending
requests, complete output IDs, and optional logprob arrays can still accumulate.
Always consume or close a stream before waiting on another operation.

## Optional MLX adapter

On macOS with Apple Silicon:

```sh
python -m pip install 'contextloft[mlx]'
```

```python
from contextloft import StateBridge
from contextloft.mlx_backend import MLXBackend

backend = MLXBackend("/path/to/already-downloaded-model", chunk_size=512)
ids = backend.encode("Explain exact prefix reuse.")
with StateBridge(backend, ".contextloft/model", disk_budget_bytes=1024**3) as bridge:
    result = bridge.generate(ids, max_tokens=32)
    print(backend.decode(result.token_ids))
```

The adapter uses native greedy generation, a single sequence, complete context,
and ordinary **unquantized `KVCache`** layers. Sliding-window, recurrent,
quantized-KV, sampled, and distributed execution need different contracts.
Model weights may be quantized by the underlying runtime; KV quantization is
not supported. Supply a model you are authorized to use. Construction loads
local files and hashes the model/runtime; it never selects or downloads a model
for you. It rejects custom remote model code.

The optional extra pins the original adapter's MLX/MLX LM versions. Core checks
do not establish model compatibility. See [backend requirements and native
verification](docs/BACKENDS.md) before treating an MLX model as supported in
your application.

## Persistence and limits

- `PrefixStore` uses SQLite, atomic checkpoint replacement, SHA-256 integrity
  checks, and LRU eviction. Full identity and tokens authorize reuse; hashes
  only narrow candidates. One instance/process owns a directory at a time.
- RAM budgets cover **retained inactive state allocations**. Model weights,
  active requests, temporary clones, runtime caches, and Python/OS overhead
  are additional. Disk budgets cover committed payloads plus entry metadata;
  SQLite, session tombstones, filesystem overhead, and temporary writes are extra.
- Checkpoints contain tokens and inference state. They are not encrypted.
  Store them in a private directory. Checksums catch accidental corruption;
  the store and adapter callbacks are trusted, not a hostile-writer sandbox.
- Exactness depends on the backend preserving all execution state and operation
  boundaries. Changing model/runtime identity prevents reuse. No universal
  speedup, memory reduction, cross-version checkpoint portability, or broad
  model support is claimed by this package.

## Development

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[dev]'
python -m unittest discover -s tests -v
python -m build
python -m twine check --strict dist/*
```

Tests exercise persistence, identity collisions, corruption, eviction, session
history, cancellation/commit races, owner-thread behavior, and process locking.
MLX integration tests are opt-in and skipped by the ordinary core suite.
See [verification](docs/VERIFICATION.md), [the backend protocol](docs/BACKENDS.md),
[source provenance](docs/PROVENANCE.md), and [contributing](CONTRIBUTING.md).

Released under the [MIT license](LICENSE). MLX dependencies and user-supplied
models retain their own licenses; see [NOTICE](NOTICE).
