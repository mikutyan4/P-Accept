# Packaging and release checks

The GitHub source, a local Codex installation and the standalone archives share the same engine. Release artifacts are built from an explicit file list. Keep the private development marketplace in `build/` and local job directories out of source control.

## Build

Use a clean checkout and [uv](https://docs.astral.sh/uv/). Run the tests before creating the archives. Paths below are relative to the repository root.

```sh
uv build --wheel --no-config --no-sources --out-dir dist
uv pip compile pyproject.toml --no-config --no-sources --python-version 3.12 --universal --no-annotate --no-header --generate-hashes --only-binary :all: --output-file build/release-lock.txt
python scripts/bundle_review_app.py
```

To build the Windows x64 edition, prepare an isolated copy of the Windows uv wheel. The build script includes its executable, version and both license files. Check the upstream version before updating the pin.

```powershell
python -m pip install --target build/uvhost --only-binary :all: uv==0.13.15
python scripts/bundle_review_app.py --windows-uv build/uvhost
```

The archives and their SHA-256 files appear in `dist/`. Review the wheels, license inventory, example, and all package entries before redistribution. Never add a user's local marketplace, absolute interpreter paths, manuscript files, logs, raw checkpoints or login state. The catalog contains metadata. The sample report contains only the project's published example. For disconnected setup, on a machine matching the target OS, architecture and Python 3.12, run the following from an extracted archive and transfer the resulting wheel directory to the same location on the target machine. Provide Python 3.12 separately if needed.

```sh
python -m pip download --require-hashes --only-binary :all: --no-deps -r packages/requirements.txt --dest packages/wheels
```

## Check the distribution

- Run `python -m pytest -q` in the project environment. The 26-paper architecture audit is optional and needs a private corpus.
- Extract into a clean, writable directory with spaces in its path. Run the installer with `--stage-only`. Confirm `p_accept.RESOURCE_ROOT` resolves to packaged resources and all 33 catalogs parse. Check `review.py example` using the staged interpreter. Confirm the adjusted estimate is 56.4% and the second score is 88.9/100.
- Launch the standalone interface. Test both languages, the example, a missing PDF, interruption, history and comparison. Only start a live review with a permitted manuscript and an authorized account. For QA, use a separate OS account or a temporary library and a cache-only evaluator.
- Run `python scripts/check_codex_plugin.py` after installing in Codex. In a new conversation open the native thread tab. Check the version and visible surface. Repeat separately for the global app. A successful resource read alone cannot demonstrate a visible tab.
- Confirm an ordinary reject has no second score. If no verified oral set is available, the forecast must equal the first estimate. Check an eligible paper against the saved JSON and inspect every page of the report.

## Update the GitHub installation source

Keep `pyproject.toml`, `p_accept.__version__` and the plugin manifest at the same version. Commit the engine first. Pin the Git requirement in `codex_plugin/.mcp.json` to that exact commit, then commit the marketplace configuration. Test the source with an isolated Codex home, uv and Git. A release after a squash merge should pin a reachable commit in the owner’s release history. Use a pull request and leave the merge to the owner.

## Public directory

The desktop app launches a local stdio server. The repository marketplace and web archives are development distribution options. An official submission requires an eligible submitting organization, verification and local MCP approval. Review the [desktop-only submission requirements](https://developers.openai.com/plugins/deploy/desktop-only) and [packaging guide](https://developers.openai.com/plugins/build/plugins) with the owner.

Before submission, package the runtime dependencies in the desktop plugin using the current portable manifest format. Review update integrity, privacy disclosures for scholarly lookup and model processing, the policy for local manuscript retention, support and privacy URLs, and platform-specific signing requirements. Take screenshots with the bundled public example. Test installation without the development checkout. Obtain owner approval before any submission. The repo marketplace downloads dependencies on first use and is unsuitable as a portal upload.
