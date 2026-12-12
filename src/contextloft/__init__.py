"""Exact prefix and session persistence; importing the core never imports MLX."""

from .engine import (
    SessionCapacityError,
    SessionCommittedError,
    SessionCommitUnknown,
    SessionHistoryMismatch,
    SessionStateUnavailable,
    StateBridge,
)
from .store import CacheCorrupt, CacheMiss, Entry, PrefixStore
from .streaming import CompletedEvent, GenerationStream, StreamingService, TokenEvent
from .types import Backend, BridgeResult, Generation, GenerationCancelled

__version__ = "0.1.0"

__all__ = [
    "Backend", "BridgeResult", "CacheCorrupt", "CacheMiss", "CompletedEvent",
    "Entry", "Generation", "GenerationCancelled", "GenerationStream", "PrefixStore",
    "SessionCapacityError", "SessionCommittedError", "SessionCommitUnknown",
    "SessionHistoryMismatch", "SessionStateUnavailable", "StateBridge",
    "StreamingService", "TokenEvent",
]
