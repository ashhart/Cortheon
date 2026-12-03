# Publishing Cortheon to PyPI (OIDC Trusted Publisher)

Cortheon's `.github/workflows/release.yml` is already wired for zero-token OIDC PyPI publishing via `pypa/gh-action-pypi-publish@release/v1`.

## One-Time Setup (~30 seconds)

1. **Register a Pending Trusted Publisher on PyPI** at https://pypi.org/manage/account/publishing/:
   - **PyPI Project Name:** `cortheon`
   - **Owner:** `ashhart`
   - **Repository name:** `Cortheon`
   - **Workflow name:** `release.yml`
   - **Environment name:** `pypi`
2. **Create the GitHub `pypi` environment** (optional protection rules) under `Settings -> Environments -> New environment -> pypi`.
3. **Enable the repo variable** once Trusted Publishing is registered:
   ```sh
   gh variable set PUBLISH_TO_PYPI --body true
   ```
4. Every subsequent tag push (`git tag vX.Y.Z && git push origin vX.Y.Z`) runs the full Python 3.11/3.12/3.13 offline test gate, builds & checks sdist/wheel via `twine check`, publishes the GitHub Release, and uploads `cortheon` directly to PyPI so users can install via:
   ```sh
   pip install cortheon
   # or zero-install:
   uvx cortheon doctor --url http://127.0.0.1:8080/v1
   ```
