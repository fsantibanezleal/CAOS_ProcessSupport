# Validated package releases

Every release starts with a named issue and a task branch. The numerical tests,
Ruff, a real wheel build and an isolated installed-wheel oracle must pass.
Review the implementation into develop, require CI on its exact commit, then
promote develop into main and require its exact CI. Preserve the MIT license,
source links, public API and documented typed refusals.

The display version in VERSION and CHANGELOG maps to the distribution semver
in pyproject.toml (0.01.000 corresponds to 0.1.0). Tag the accepted main commit
with the display version and create its GitHub release. The release workflow
builds the tagged source, reruns the numerical tests and publishes through the
PyPI trusted publisher for this repository's publish-pypi.yml workflow and pypi
environment. No claim of publication is made until the real PyPI metadata and
downloaded wheel have been verified. Publisher configuration is an external
owner prerequisite; a failed publishing workflow does not count as a release.

Consumer products pin the published distribution exactly and run their own
scientific and integration gates. A successful package release establishes
the stated numerical behavior, not plant performance or safe process control.
