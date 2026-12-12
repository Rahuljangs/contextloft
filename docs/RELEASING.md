# Release procedure

The package uses the Python packaging standards for
[project and license metadata](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)
and [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
No PyPI token belongs in this repository.

1. Review source, tests, changelog, version metadata and distribution contents.
   Keep `pyproject.toml` and `contextloft.__version__` synchronized.
2. Run `python -m build` and `python -m twine check --strict dist/*`. In a fresh
   environment install the actual wheel, run the tests and offline demo from
   outside the checkout, and verify the sdist can rebuild the wheel.
3. Configure the PyPI project or pending publisher for GitHub owner
   `Rahuljangs`, repository `contextloft`, workflow `release.yml`, environment
   `pypi`. Configure the matching GitHub environment with release protections.
4. After review, create the corresponding version tag such as `v0.1.0`.
   Manually dispatch **Publish to PyPI** on that tag. A branch dispatch is
   intentionally skipped; the tag must match the package version.
5. The build job creates and validates both archives, installs the wheel,
   runs the CPU suite and offline smoke test, and uploads a workflow artifact.
   A separate `pypi` environment job downloads only that artifact and publishes
   using the job-scoped `id-token: write` permission.
6. Verify the published version and install it into a clean environment before
   announcing availability. Record the actual uploaded archive hashes.

Native MLX tests are optional and require appropriate hardware plus an explicit
local model. Report them separately from the core CPU suite. Do not label skipped
native checks as a native-model pass. Do not rebuild archives between their
final verification and publication.
