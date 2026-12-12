# Contributing

Use Python 3.10+ on Linux or macOS. Create a virtual environment, then run:

```sh
python -m pip install '.[dev]'
python -m unittest discover -s tests -v
python -m build
python -m twine check --strict dist/*
```

Keep the core dependency-free. New backends should first establish their native
operation/state contract and add cold/warm/restart/session/cancellation parity
tests. Token-level and, where available, full native logprob comparisons matter;
text similarity does not establish an exact restore. See
[BACKENDS.md](docs/BACKENDS.md) for the optional native test recipe.

Use synthetic, minimal fixtures. Do not submit credentials, private prompts,
model weights, generated checkpoint files, personal machine paths, or private
datasets. Describe what was tested and where evidence stops. Avoid presenting
results from one model as support for another.

For changes to durable state or cancellation, test both pre-commit failures and
failures after the index transaction has committed. Preserve the prior session
when cancellation happens before commit. Changes to serialized format or
numerical identity require an explicit compatibility decision and changelog.

The release process is described in [RELEASING.md](docs/RELEASING.md). A local
build does not upload anything.
