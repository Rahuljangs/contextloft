# Changelog

## 0.1.0 — 2026-12-12

Initial standalone package extracted from the ContextLoft state-bridge research.

- Exact token-prefix reuse and durable incremental sessions through a backend
  protocol and public `StateBridge` API.
- Checksummed SQLite-indexed persistence, atomic checkpoint writes, LRU budgets,
  full identity validation, and single-owner POSIX locking.
- Serial owner-thread streaming, bounded token queues, cooperative cancellation,
  and explicit durable session receipts.
- Dependency-free deterministic CPU example; optional pinned local MLX adapter.
- Focused regression tests, wheel/sdist builds, and a manual Trusted Publishing
  workflow. Linux/macOS core support; macOS/Apple Silicon MLX scope.

This release does not bundle models, datasets, cloud services, or performance
claims from the broader research project.
