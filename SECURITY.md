# Security and privacy

Checkpoints contain exact token history, backend identity metadata, and model
execution state. They are not encrypted. Use a directory readable only by the
appropriate local account, and apply your application's retention policy.
The library never uploads checkpoint contents.

The index, filesystem directory, and backend callbacks must be trusted.
SHA-256 checks address accidental corruption; an attacker able to replace both
payloads and index checksums is outside this integrity boundary. Do not load
untrusted downloaded stores or expose the store directory to untrusted writers.
Custom adapters must choose safe serializers rather than executing payload code.

The core has no network client. Installing optional dependencies or obtaining
model weights is a separate user action. Use models and runtime dependencies
from sources you trust, under their own licenses.

Report suspected vulnerabilities through the repository's private security
advisory channel when available. Do not put credentials or real user checkpoint
contents in a public issue. For ordinary bugs, use synthetic reproductions.
