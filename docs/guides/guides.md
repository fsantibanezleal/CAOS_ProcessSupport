# Use ProcessSupport on your own data

Begin with the question and its decision boundary. State whether the target is a laboratory sample, an interval composite, a completed cycle, a shift total or a currently available process observation. Record the source version, source row IDs, material basis and the actual physical unit. A reusable numerical interface cannot establish these meanings from a spreadsheet header.

## Admit observations before fitting

Keep raw source bytes immutable and record their digest and license. Derived rows retain their parents and transformation parameters. Do not join separate authentic datasets into an invented measured process history. If a source omits interval endpoints, timezone, metric coordinates or laboratory release time, preserve the missing state and narrow the task. Unknown release data may support an offline association question while remaining unavailable for an online claim.

For composites, declare positive mass, length or duration weights and confirm the values share a basis. For spatial estimates, declare the common metre frame and which geometry was observed. For a kinetic model, provide a genuine time course with sufficient distinct observations. A locked-cycle scalar or final recovery is not that time course. For reconciliation, document each coefficient's unit meaning and the covariance source; a fitted covariance from test residuals would invalidate the evaluation.

## Fit and freeze a task

Separate source dependency groups before transformations. Training, validation, calibration and test have different responsibilities. Fit imputation, feature masks, scaling and hyperparameters using training folds only. Validation chooses the predeclared configuration; calibration sets intervals or alert thresholds. Test is consumed once after these choices are frozen. Repeated supports, assay holds, samples from the same hole and derivatives of the same operating episode must follow their source group.

The transport estimator accepts X with grid rows, lag bins and feature columns, H with one documented support row per target, and Y with physical output quantities. Supply positive uncertainty scales in the same physical units. Available regimes must come from upstream information, not hidden simulator kernels. Balance rows may enter only when the physical relation and its uncertainty are genuinely available. Unknown H refuses rather than being learned from held-out outcomes.

Pass ordered names and units with the fit and with each consumer query. Supply original observation IDs separately from global source IDs. A default numeric index is explicitly only an index, never an authentic identifier. Training grid rows are exactly those touched by training support. Any overlap with held-out supports refuses. A changed training-constant feature is a new condition requiring a declared model policy rather than an arbitrary scale of one.

## Inspect the answer before using it

Read the result's diagnostics, source IDs and status. For numerical fits, inspect residuals, rank, conditioning and solver success. For a physical model, inspect domain bounds and assumptions. Reconciled closure can be small while the raw discrepancy remains large. An anomaly score can be large because the regime changed. A transport fit can predict accurately while its kernel remains ambiguous. None of these states should be hidden behind an unqualified recommendation.

Run the complete predeclared transport diagnostics after selecting hyperparameters: 200 source-support or episode-block refits and a 13-point constrained mean-lag profile. They use training data only. The bootstrap is a diagnostic, not a universal coverage theorem. Profile values are objective increases, not likelihood confidence intervals. Keep failed refits and weak-identification refusals visible. A single-lag model has no free residence kernel and cannot establish recovered transport.

## Save and reproduce

Use `NumericalResult.to_dict()` for JSON-safe numerical output and `SupportTransportRegressor.to_dict()` for fitted state. Preserve the distribution version, environment versions, ordered features/units, source and split digests, original row IDs, support identity, hyperparameters and diagnostic state beside your study results. Restore with `from_dict` and compare predictions numerically before admitting a new consumer.

The core writes no files and chooses no cache directory. Configure external data, models and temporary roots in the consuming application. Install the local wheel into an isolated Python environment, then run the documented local tests and a calculation from outside the source checkout. A wheel installation proves installability; only an actual independent scientific evaluation can support a generalization claim.
