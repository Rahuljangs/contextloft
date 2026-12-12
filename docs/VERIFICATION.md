# Verification scope

The 0.1.0 extraction was checked locally on **macOS ARM64, Python 3.12.15** on
2026-12-12. The installed-wheel suite ran **94 discovered tests: 80 passed and
14 optional MLX integration tests skipped**. The CPU suite needs no model,
accelerator, network service, or third-party runtime package.

Verified behaviors include:

- Checkpoint payload/metadata round trips, persistent LRU and restart recovery.
- Full identity/token checks despite synthetic hash collisions; mutation
  isolation; same-size payload corruption and unsafe payload-file rejection.
- Atomic failed writes, retained session tombstones, explicit reset, and lost
  session refusal.
- Operation-sensitive cold/warm/restarted token parity, RAM clone isolation,
  exact session continuation, and budget handling.
- Cancellation before work, during prefill/token delivery, and at the commit
  boundary; post-commit failures and durable completion receipts.
- Serial backend thread ownership, bounded delivery backpressure, queued
  cancellation, consumer failure, and orderly shutdown.
- A lock held against a separate Python process and released on close.
- Public API/version metadata, core import without MLX/NumPy/PyTorch, and the
  offline demo from outside the checkout.

Release packaging checks build both wheel and sdist, validate their metadata
with `twine check --strict`, install into fresh environments, run the focused
suite against the installed package, and run the standalone offline demo.
The default `python -m build` also builds its wheel from the freshly produced
sdist, rather than relying only on source-tree imports. Release artifacts and
their hashes are recorded by the release process; they are not runtime assets.

The test workflow configures Linux Python 3.10–3.14 and macOS Python 3.12/3.14.
That matrix is configured coverage, not a claim that remote CI has already run.
The local result above verifies one host/interpreter.

**Not executed for this package extraction:** native MLX/model/Metal integration
checks, a new model benchmark, measured speedups or memory savings, Windows,
network-filesystem durability, hostile-writer security testing, hardware
power-loss testing, or multi-process serving. Existing source-project model
observations are labeled historical in [BACKENDS.md](BACKENDS.md).

Reproduce core tests after installing the distribution:

```sh
python -m unittest discover -s tests -v
python -m contextloft.demo
python -m pip check
```

To qualify a local MLX model separately, follow the opt-in recipe in
[BACKENDS.md](BACKENDS.md). Skipped native tests never count as native parity.
