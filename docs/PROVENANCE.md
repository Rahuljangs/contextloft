# Scope and provenance

ContextLoft 0.1.0 is an author-approved MIT extraction of the original
ContextLoft native-memory research project's `storage_bridge` component.
It is a standalone library, not a repackaging of the whole research workspace.

Included original components are `engine.py`, `store.py`, `types.py`,
`streaming.py`, `mlx_backend.py`, and six focused storage/engine/streaming/MLX
test modules. [source-manifest.json](source-manifest.json) records original
relative names and SHA-256 hashes at extraction. No private absolute paths
are included in that manifest.

Packaging changes introduce the `contextloft` import namespace and public
exports, dependency metadata, a documented deterministic CPU backend/demo,
release workflows, process-lock and package tests, and these documents.
The core algorithms and checkpoint schema strings retain the original
implementation. Platform/dependency import errors are made explicit, and
the streaming worker thread uses the package name. Optional native tests use
an explicit model environment variable instead of a workspace model record;
the EOS test is independent of a particular chat template.

The original files contained no separate copyright, third-party license, or
attribution notices. The author authorized this scoped source and new package
material under MIT. No third-party implementation was copied or vendored.
The optional adapter imports MLX and MLX LM; those dependencies retain their own
terms. Model weights and tokenizers are supplied separately by the caller.

Excluded material includes hosted service code and deployment configurations,
cloud credentials, private documents, YC materials, research datasets, model
weights, tokenizer assets, generated checkpoints, captured outputs, benchmark
environments, and the distinct experience/decision-memory experiments. Their
claims and historical performance results are not package guarantees.

For compatibility, historical payload/index schema strings still contain
`storage-bridge` and MLX payload metadata still uses `storage_bridge`.
These identifiers describe the storage format, not an extra Python import.
Preserving a schema identifier does not guarantee reuse across changed
backend source hashes or numerical identities.
