# Contributing

Read the [numerical design](docs/design/SDD.md) and [public API](docs/api.md) before changing a scientific contract. Add an independent failing oracle before modifying an algorithm, then run the complete local suite. Preserve source row identities, dimensions, declared support and availability. A replacement engine must satisfy the same numerical and refusal contract.

Tests use authored small fixtures. Keep data archives, checkpoints, caches and build output outside the repository. Never fit a transform on held-out observations or regenerate a benchmark during a build. New numerical tolerances must state their scale and units. A solver error is not a negative scientific result.

Use English technical prose. Keep version metadata and the changelog coherent. Public release and package publishing require the repository owner's reviewed release workflow; a local wheel is not a published release.
