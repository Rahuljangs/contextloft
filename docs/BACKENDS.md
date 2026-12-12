# Backend compatibility

The core accepts implementations of `contextloft.Backend`. It does not adapt an
arbitrary model automatically. Only two implementations ship in this package:
the synthetic `contextloft.testing.DeterministicBackend`, and the optional
`contextloft.mlx_backend.MLXBackend` for a restricted native MLX execution path.
There is no PyTorch, Transformers, llama.cpp, CUDA, vLLM, or hosted API adapter.

## Implementing a backend

A backend declares `identity: dict`, `chunk_size: int`, and
`max_context_tokens: int`, then implements the methods in
[`types.py`](../src/contextloft/types.py):

- `new_state`, `clone_state`, `offset`, and `state_bytes` create, fork, inspect,
  and account for state. A clone must isolate subsequent mutation while
  preserving the original allocation/layout behavior.
- `prefill(state, token_ids)` performs exactly one native prefill block.
- `generate(state, token_ids, max_tokens, capture_logprobs=False, *,
  on_token=None, cancel=None)` performs native greedy generation from the
  unprocessed input. It returns `Generation` and materializes every emitted
  token, including EOS, in state. Callback and cancellation support are needed
  for the streaming service. Emit each returned token exactly once.
- `save_state` and `load_state` preserve all observable state and validate the
  embedded metadata. The store supplies a temporary path and owns fsync,
  replacement, integrity hashing, and index transactions.
- `synchronize` completes outstanding backend work. `release_memory` releases
  unused allocations without changing live states.

State must include everything affecting the next operation: KV arrays, offsets,
positions, buffer capacities/layout, and any model-specific execution state.
Returning matching text alone is not sufficient validation. Compare complete
generated token IDs and native logprob arrays across cold, warm, restarted,
session, and cancelled execution paths.

Identity must be a canonical JSON-compatible dictionary: string keys, finite
numbers, lists, dictionaries, booleans, strings, and null. Include model and
tokenizer content, runtime and adapter implementation, dtype, operation
partitioning, sampler/EOS policy, and relevant device/numerical settings. Hashes
accelerate lookup but never replace complete equality checks. Treat model and
tokenizer objects as immutable while the bridge is open.

The numerical contract is conditional: restoring sufficient state followed by
the same deterministic operations preserves the same continuation. A different
prefill partition or runtime can change numerical results even with the same
text. Sampling, distributed work, or specialized cache types need additional
state and independent validation, not just a new identity label.

## Optional MLX adapter

The extra pins `mlx==0.32.4` and `mlx-lm==0.32.2`, the versions retained in the
source research environment. It is installed only on macOS/ARM64 and the adapter
rejects other platforms. Compatible Python/macOS versions must also satisfy
those upstream packages. The core's wider Python/POSIX support does not imply
that every interpreter can install the MLX extra.

The adapter supports single-sequence, full-context native greedy generation
with ordinary unquantized `mlx_lm.models.cache.KVCache` layers. It rejects cache
subclasses, recurrent or sliding-window cache layouts, quantized KV, and
unsupported geometry. It hashes local model/tokenizer files, runtime sources,
its own source, device details and numerical settings. It probes one token to
discover the actual model cache geometry. Startup can therefore be substantial.
Model paths must already exist; `trust_remote_code=False` is passed to MLX LM.

Original research documentation reported native checks on SmolLM2-135M-Instruct
(BF16 and FP32), TinyLlama 1.1B Chat (BF16), and SmolLM3 3B (BF16). These are
**historical source-project observations**, not fresh package-release results
or a promise for arbitrary revisions of those models. No old benchmark result
is presented as a measurement of this distribution. The extraction modifies
the adapter file, so its self-hash intentionally gives a new numerical identity;
an old research checkpoint is not promised to hit in this package.

Core import and the offline demo never load MLX. To run the included opt-in
checks with your already downloaded model on an appropriate Mac:

```sh
python -m pip install '.[mlx]'
CONTEXTLOFT_MLX_TESTS=1 \
CONTEXTLOFT_MODEL=/absolute/path/to/local/model \
python -m unittest discover -s tests -p 'test_mlx_*.py' -v
```

Set `CONTEXTLOFT_DTYPE=float32` to check that policy separately. Tests refuse to
select a model implicitly. They check lossless save/restore, layout and identity
rejection, native token/logprob parity, EOS alignment, cloning, and cooperative
cancellation. They allocate real model state and require Metal access. Passing
on one model/runtime does not qualify another. Model and dependency licenses
remain separate from ContextLoft's MIT license.

## Platform and storage scope

The core uses `fcntl.flock`, SQLite, fsync, and same-directory atomic rename.
Linux and macOS local filesystems are supported targets. Windows and shared
network filesystems are outside this release's support scope. A store rejects
another owner with `BlockingIOError`; it is not a multi-process serving cache.
Filesystem and hardware failure can still prevent durable storage.
