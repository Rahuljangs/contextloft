# API and execution contracts

The supported public namespace is `contextloft`. MLX is loaded explicitly from
`contextloft.mlx_backend`; the deterministic example backend lives in
`contextloft.testing`. Underscore-prefixed implementation details are private.
This is version 0.1.0: future API changes will be recorded in the changelog.

## StateBridge

`StateBridge(backend, store_dir, disk_budget_bytes, ram_budget_bytes=0, grow=True)`
owns one backend identity and one store. Use it as a context manager, or call
`close()` explicitly. Calls are serialized. Sharing a backend between multiple
bridges additionally requires caller-managed serialization; create a separate
backend per independent worker.

`generate(token_ids, max_tokens=32, session_id=None, capture_logprobs=False, *,
on_token=None, cancel=None, request_id=None)` returns `BridgeResult`.

- `token_ids` must be a nonempty sequence of nonnegative Python integers.
- `max_tokens` is a nonnegative integer; input length plus this maximum must
  fit the backend's configured context. Zero produces no backend work or
  persistence, even when a session ID is supplied.
- Stateless calls admit at most one longest aligned prefix per request.
  Prefix persistence is optional: a failed optional write may be reported in
  `events` while generation succeeds. Prefix corruption can fall back to native
  full-prompt execution. Resource errors are not treated as corruption.
- Session calls persist the entire input and emitted output history and must
  commit before success. The session ID is scoped by numerical identity.
- `on_token(token_id, logprobs)` runs synchronously on the backend owner thread.
  Do not reenter or mutate the bridge in this callback. Use `cancel` as a
  callable returning a boolean; cancellation is cooperative.
- `capture_logprobs=True` retains backend-native per-token diagnostics. Real
  language-model probability vectors can be large. The deterministic example
  returns operation diagnostics, not actual probabilities.

`BridgeResult` includes generated `token_ids`, optional `logprobs`,
`stopped_on_eos`, `cache_source`, `reused_tokens`, `admitted_prefix_tokens`,
`seconds`, `events`, `stats`, `timings`, `request_id`, and `session_committed`.
Cache sources are `none`, `disk_prefix`, `ram_prefix`, `disk_session`, and
`ram_session`. Returned token IDs include EOS when the backend emits it.

Other methods:

- `set_growth(bool)`: freeze/unfreeze admission; frozen mode permits stateless
  prefix reads but refuses session updates.
- `clear_ram()`: release retained inactive states without deleting disk entries.
- `stats()`: counters plus RAM and disk accounting. Counters are per instance;
  the underlying entries and LRU survive reopening.
- `reset_session(session_id)`: remove its payload and known-session tombstone.
  A subsequent request starts a fresh full-prompt reference.
- `session_receipt(session_id)`: latest committed metadata or `None`.

Changing a backend identity, chunk size, or context configuration while a bridge
is open is rejected. Backend model/tokenizer objects must not be mutated.

## Commit and cancellation handling

`GenerationCancelled` means execution stopped at a safe point before the
session commit boundary. The prior session remains available; an optional
prefix created earlier in the request may remain. Cancellation cannot interrupt
an executing GPU kernel or undo a commit that has already started.

`SessionHistoryMismatch` rejects anything other than the exact saved history
followed by at least one new token. `SessionStateUnavailable` identifies a known
session whose exact state was lost or damaged. `SessionCapacityError` means the
new session state did not fit the committed disk budget.

`SessionCommittedError` means persistence succeeded but cleanup, retention, or
reporting later failed. It carries `request_id`, `receipt`, and
`session_committed=True`. `SessionCommitUnknown` carries the uncertain
`request_id`; inspect the latest session receipt before considering a retry.
A receipt contains `request_id`, `input_token_count`, `output_token_ids`, and
`stopped_on_eos`.

Receipts are **latest-entry metadata**, not an idempotency ledger. They can be
superseded or evicted. Receipt lookup validates index metadata, not the payload;
normal session restoration performs payload verification. No returned result
does not, by itself, prove rollback. Arbitrary process or disk failure is outside
the cooperative-cancellation guarantee.

## StreamingService

`StreamingService(factory, queue_size=8)` constructs the bridge on one owner
thread. `factory` must return a new bridge whose backend is also constructed on
that thread. Use the service and every `service.stream(...)` as context managers.
The stream takes the same token, count, session, logprob and request-ID arguments
as buffered generation, without callbacks.

`TokenEvent(index, token_id, logprobs, seconds)` is provisional.
`CompletedEvent(result)` confirms successful completion. `request.result`
retains a successful result even if delivery was abandoned after commit.
`request.cancel()` requests cancellation; `request.close()` also discards
unread tokens and waits for settlement. Expected cancellation is suppressed by
close; other worker errors propagate. Consume with one consumer per stream.

`service.generate(...)` is a buffered convenience method using the same path.
`service.session_receipt(session_id)` serializes a receipt read on the owner
thread. Close or consume outstanding streams before making this blocking call.
A slow consumer can block the producer and later requests. Applications must
bound submission volume; only each token queue is bounded by this API.

## PrefixStore

`PrefixStore(root, max_bytes, enforce_budget=True)` exposes the lower-level
checkpoint store. Use its context manager and serialize calls yourself.
`put(kind, identity, tokens, write, session_id=None, extra=None)` accepts a trusted
`write(path, metadata)` callback and returns an `Entry`, or `None` if oversized.
`find_prefix(identity, tokens, chunk_size)` selects the longest proper aligned
prefix. `find_session`, `known_session`, and `reset_session` handle sessions.
`load(entry, read)` verifies metadata and file integrity before invoking the
trusted `read(path, metadata)` callback. A stale handle raises `CacheMiss`;
invalid state raises its subclass `CacheCorrupt` and removes the bad entry.

The core treats payload bytes as opaque, even though historical filenames end
in `.safetensors`. The MLX adapter writes safetensors; the deterministic example
writes JSON. `Entry` contains `key`, `metadata`, `path`, `size_bytes`, and a
copy-returning `tokens` property. `remove(entry)` removes a payload but preserves
known-session history; only `reset_session` explicitly forgets that history.

## Timing interpretation

Engine wall-clock phases (`initial_sync`, `lookup`, `restore`, `prefill`,
`prefix_save`, `generation`, `session_save`, `retention`, `cleanup`, `stats`,
`other`) sum to `result.seconds`. `generation` can include prompt-tail prefill.
`first_token`, `last_token`, and `callback` are overlapping diagnostics.

The service adds queue wait, token-delivery/backpressure wait, producer
first-token time, and total time through cleanup and persistence. They overlap
engine phases and must not be added to them. Producer first-token time does not
include the consumer's scheduling delay. Streaming exposes tokens earlier; it
does not itself reduce decoding work.
