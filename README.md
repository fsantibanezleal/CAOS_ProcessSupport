# ProcessSupport

Physical-support operators and constrained transport-response estimation for reproducible process data analysis. The independent Python distribution is `processsupport`; the repository contains the reusable numerical library, its tests and documentation. Display version 0.01.001 corresponds to distribution version 0.1.1.

The library preserves what an observation represents, when it was available and which physical quantities a model predicts. It supplies support-weighted composites, release-aware alignment, quality profiles, metric IDW and real PyKrige adapters, dimensional process references, constrained reconciliation, a Joseph-form linear observer, robust healthy-reference scores, finite-rank intervals and joint transport-response estimation.

## Install and calculate

Install the exact version with an isolated environment's Python. The optional `spatial` extra includes PyKrige 1.7.3. NumPy and SciPy are required; no neural training stack is imported.

```powershell
python -m pip install "processsupport==0.1.1"
# Optional spatial interpolation engine:
python -m pip install "processsupport[spatial]==0.1.1"
```

```python
from processsupport.support import composite
from processsupport.reconciliation import reconcile

grade = composite([1, 3], [1, 3], unit="%", basis="dry-solids",
                  weight_basis="mass", row_ids=["interval-a", "interval-b"])
assert grade.value == 2.5
flows = reconcile([10, 4, 5], [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                  [[1, -1, -1]], [0])
print(flows.value)  # [9.66666667, 4.33333333, 5.33333333]
```

These are authored numerical examples, not measurements from a mine. `NumericalResult` retains NumPy arrays and diagnostics; `to_dict()` is JSON-safe. `ScientificRefusal` names an unsupported calculation instead of manufacturing a substitute answer. An unbounded interval uses an explicit state and null bounds. Unknown release time never becomes zero delay.

## Transport-response estimation

`processsupport.transport.SupportTransportRegressor` jointly fits a nonnegative normalized lag kernel and a linear response against known observation supports and optionally available physical balances. It uses eight starts, augmented least squares and analytic-gradient constrained SLSQP blocks. It retains convergence, physical output violations, identification rank, block-bootstrap and mean-lag profile evidence separately.

A predictive fit does not establish recovered residence time. Required bootstrap/profile diagnostics must finish before physical interpretation is admitted; weak excitation, unknown support, unseen regimes and numerical nonconvergence remain explicit refusals. There is no global-optimum, plant accuracy, novelty or superiority claim.

## Repository areas

- `src/processsupport/`: numerical core and serializable results.
- `tests/`: hand-calculated and independently manufactured numerical oracles, unit transformations and negative controls.
- `docs/`: [API](https://github.com/fsantibanezleal/CAOS_ProcessSupport/blob/main/docs/api.md), [operator theory](https://github.com/fsantibanezleal/CAOS_ProcessSupport/blob/main/docs/operators/operators.md), [design](https://github.com/fsantibanezleal/CAOS_ProcessSupport/blob/main/docs/design/SDD.md), [frameworks](https://github.com/fsantibanezleal/CAOS_ProcessSupport/blob/main/docs/frameworks/frameworks.md) and [own-data guide](https://github.com/fsantibanezleal/CAOS_ProcessSupport/blob/main/docs/guides/guides.md).
- `scripts/`: matching PowerShell and shell local test entry points.
- `requirements-test.txt`: exact versions used for local scientific validation.
- `pyproject.toml`, `VERSION`, `CHANGELOG.md`: package metadata and coherent release version.

The library includes no dataset archive, pretrained model, frontend, API service or deployment. Consumer applications own data admission, leakage-safe evaluation, browser exports and scientific publications. Code is MIT licensed; external datasets and artifacts retain their own rights.

## Validate locally

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests -q -p no:cacheprovider
python -m compileall -q src
```

The numerical tests establish implementation behavior on their stated fixtures. They do not establish generalization across ore bodies, plants or operating regimes. See the [complete documentation](https://github.com/fsantibanezleal/CAOS_ProcessSupport/blob/main/docs/README.md) before applying a reference model to physical data.
