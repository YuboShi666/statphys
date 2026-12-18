# Maintaining StatPhys releases

Keep code and teaching materials in the same reviewed snapshot. Record the
Git tag, exact commit and toolchain used to generate each distribution.
Keep sample outputs small, inspect third-party permissions and review
the reachable Git history before changing visibility. Removing a file
from the latest tree leaves older revisions in Git.

## Preflight in a clean checkout

Use Python 3.12, a C++17 compiler and Git. Update the version in
`pyproject.toml`, `CITATION.cff`, the introduction PDF, both landing
pages, the guide, changelog and release notes. Keep existing tags immutable.
For maintenance commits, use UTC for both author and committer timestamps
(e.g. `TZ=UTC git commit` on Linux). Check them with
`git show -s --format="%ai %ci" HEAD`.

```sh
python -m pip install ".[plot,jit]" -r docs/requirements.txt build twine
python -m pip check
python tools/check_install.py
python -m unittest discover -s tests -v
python tools/check_readme.py
python -m sphinx -E -W --keep-going -b html -d build/trees docs build/html
python tools/check_docs.py build/html
python tools/check_examples.py build/html
python -m build --outdir dist
python tools/check_source.py dist
python -m twine check --strict dist/*
```

Start with an empty distribution directory. Install the wheel outside
the checkout and run the installation check again. Verify that the
release tag matches the intended commit and that a fresh installation
using the README command succeeds. Record any skipped tests. See
[benchmarks](../benchmarks/README.md) and [data sources](DATA.md).

## Repository settings

Run from the latest `main` with Python 3.12 and an authenticated GitHub CLI.
Review the proposed changes before applying them. A second preview should
show no outstanding writes. Only the repository owner or a token with the
necessary repository administration and environment permissions can apply them.

```sh
python tools/configure_github.py
python tools/configure_github.py --apply
python tools/configure_github.py
```

The helper is restricted to `YuboShi666/statphys`. It fills empty About
fields, merges topics, blocks deletion and force pushes on `main`, protects
`v*` tags from updates and deletion, and prepares a `pypi` environment
limited to version tags. Existing settings that conflict with the proposed
rules require manual review. If a request fails, other settings can still
succeed. Check the reported items and repeat the preview. GitHub may limit
rulesets and environments for private repositories depending on the plan.

The helper leaves visibility, Pages, secrets and releases unchanged.
Keep `PUBLISH_PAGES` unset or false during preparation. A private push
skips the build and deploy jobs. Verify the release locally while private.

## Draft a GitHub release

The [0.1.1 notes](releases/v0.1.1.md) describe the initial source release.
The tag and the root commit of this repository must resolve to the same
snapshot. Check for an existing draft first.
If it exists, review it instead of creating another one.

```sh
gh release list --repo YuboShi666/statphys
git rev-parse 'v0.1.1^{commit}'
git rev-list --max-parents=0 main
```

Compare both hashes in a full clone before preparing 0.1.1. For subsequent
versions compare the tag with the reviewed release commit. Build artifacts
from a clean checkout of the verified tag and use its notes file.
Only if the draft is missing, create it with

```sh
gh release create v0.1.1 --repo YuboShi666/statphys --verify-tag --draft --title "StatPhys 0.1.1" --notes-file docs/releases/v0.1.1.md
```

Confirm `isDraft` and the tag before attaching files. Verify the SHA-256
hashes against the uploaded assets. A local build for one platform is a
testing subset of the full distribution matrix.

```sh
gh release view v0.1.1 --repo YuboShi666/statphys --json isDraft,tagName,publishedAt,assets
```

## After an owner-approved public launch

After the visibility change, run **Tests** and **Documentation** on
`main` once. Require their checks before merging, block force pushes
and deletion of the default branch, protect release tags and enable
private vulnerability reporting. See [SECURITY.md](../SECURITY.md).
Review [GitHub's spending controls](https://docs.github.com/en/billing)
before enabling workflows. These jobs use standard GitHub-hosted runners.

### Documentation

For public hosting, select **Settings → Pages → GitHub Actions**.
Only when ready to publish, set the repository Actions variable
`PUBLISH_PAGES` to `true` and run **Documentation** on `main`.
Future pushes to `main` rebuild and deploy the verified English and Chinese
guides. Pull requests only build and test. Once the project URL works,
use `https://yuboshi666.github.io/statphys/` as the repository homepage.
Publishing a package and publishing documentation are separate actions.

### Wheels and PyPI

1. Run **Wheels** manually to test the native builds. Expect 25 binaries
   for CPython 3.10–3.14 on Linux x86-64 and ARM64, Intel and Apple Silicon
   macOS, and Windows x64. Every target runs the installation check and
   unit tests. The verification job checks the sdist, platform tags,
   extension, license files and distribution metadata. Inspect the
   `verified-distributions` artifact and any skipped tests.
2. Verify ownership or availability of the distribution name on PyPI.
   Configure a [Trusted Publisher](https://docs.pypi.org/trusted-publishers/)
   with project `statphys`, owner `YuboShi666`, repository `statphys`,
   workflow `release.yml`, environment `pypi`. Restrict the GitHub environment
   to protected release tags and require review where available.
3. For a dry run select the matching tag in **Publish to PyPI**, enter the
   exact version without the leading `v`, and leave **Upload to PyPI**
   unchecked. The workflow builds and checks the distributions. Inspect
   them before deciding to publish. For example, once the repository
   is public the following command selects the existing tag and disables
   the upload step.

   ```sh
   gh workflow run release.yml --repo YuboShi666/statphys --ref v0.1.1 -f version=0.1.1 -f publish=false
   ```
4. Only after release approval, repeat for the same protected tag with upload
   enabled. The workflow builds from the selected tag and grants OIDC access
   only to the publish job. It requires no long-lived API token. Verify the
   published hashes and test `python -m pip install statphys` in a new
   environment before advertising that command.

### Archiving

Use the tagged [CITATION.cff](../CITATION.cff) as the software metadata.
Validate it against the [CFF 1.2.0 schema](https://github.com/citation-file-format/citation-file-format/blob/1.2.0/schema.json).
Keep the title, authors, repository, version and license consistent with the
package. The research data DOI in [DATA.md](DATA.md) identifies the authors’
XY data and must never be used as the software identifier.

For a software DOI, connect the public repository to
[Zenodo](https://zenodo.org/account/settings/github/) before publishing the
GitHub release. Check authorship, license and `CITATION.cff`. Publish the
release from the verified tag. Add the assigned DOI to the next documentation
revision after resolving it and checking the archived files.

## Optional offline Linux download

To prepare an access-controlled test guide, place the reviewed
`statphys-0.1.1-linux-x86_64.zip` under the ignored `docs/_build/`
directory. Pack five glibc 2.39 x86-64 wheels (standard CPython 3.10–3.14),
the tagged source distribution and `SHA256SUMS` at the archive root.
Verify every checksum before deployment. Use a separate empty output
directory for the download edition.

```sh
python -m sphinx -E -W -t linux_bundle -b html -d build/download-trees docs build/download-guide
python tools/check_docs.py build/download-guide
python tools/check_examples.py build/download-guide
```

The tag selects the download link in both installation guides. Access
control is enforced by the host. Keep this output separate from the Pages
build. The default build omits the download, and the package source manifest
excludes the local archive.
