# ProcessSupport API 0.1.0

This is the frozen integration interface for the independent numerical library. Numerical arrays use NumPy float64. No function reads a model, source or split from a global directory. Units, source-row identities, physical support and information availability are caller-declared, validated and retained. Empty, nonfinite, incompatible, singular, unidentifiable and unsupported inputs never become a fabricated solution.

## Results and failures

Successful functions return `NumericalResult(value, diagnostics, source_ids, status, unit, basis)`. Python `value` retains numerical arrays; `predictions` is an alias for numerical prediction arrays. `to_dict()` recursively converts arrays and scalars to JSON-safe objects. Nonfinite bounds are represented with explicit interval states and null bounds, never JSON NaN or Infinity. The estimator's `fit` returns the fitted estimator, with `fit_result_` and its diagnostics; `predict` returns a `NumericalResult`.

Invalid scientific semantics raise `ScientificRefusal(code, message, field=None, details=None, reference=None)`. Its `to_dict()` is JSON-safe. A refusal may carry an explicitly named unconstrained or predictive reference; it is not an accepted constrained estimate. An absent optional engine raises `DependencyUnavailable`, a subtype of `ScientificRefusal`. Invalid Python types and shapes are also reported as typed refusals. Callers must not silently replace them with synthetic data.

## Support and availability

```python
support.composite(values, weights, *, unit, basis, weight_basis,
                  missing_policy="reject", row_ids=None, source_ids=(),
                  value_bases=None, censoring=None)
alignment.asof(observation_times, release_times, values, decision_times, *,
               max_age_s, timebase, row_ids=None, source_ids=(),
               availability_status=None, retrospective=False)
quality.profile(values, time_s, *, train_indices=None, reference=None,
                window=10, drift_z=3.0, missing_policy="preserve",
                max_fill_gap=0, row_ids=None, source_ids=())
```

`asof` accepts numeric verified UTC or relative seconds. A bounded release is supplied as its documented upper bound with status `bounded-upper`; an unknown release is excluded. Local/DST-ambiguous and unknown timebases refuse. The selected row is the latest observed row already released at that decision; ties with conflicting values refuse. Age is measured from observation end. Retrospective mode remains explicitly offline and still excludes unknown release records. The quality reference is fitted only on explicit training indices or supplied as the frozen returned reference.

## Spatial and physical reference operators

```python
spatial.idw(coordinates, values, queries, *, frame, power=2.0, neighbors=16,
            support_weights=None, row_ids=None, source_ids=(),
            replicate_policy="matching-only")
spatial.kriging(coordinates, values, queries, *, frame, dimension=2,
                variogram_model="spherical", variogram_parameters=None,
                nlags=6, row_ids=None, source_ids=())
blasting.kuznetsov(rock_factor, rock_volume_m3, explosive_kg,
                  relative_strength_pct, *, size_unit="cm", source_ids=())
energy.bond(f80, p80, work_index, *, size_unit="um",
            work_index_unit="kWh/t", source_ids=())
particles.fit_rosin_rammler(sizes, cumulative_fraction, *, size_unit="um",
                           max_nfev=2000, source_ids=())
kinetics.fit_flotation(times, recovery, *, family="first-order",
                       time_unit="min", max_nfev=2000,
                       bootstrap_samples=200, seed=11, source_ids=())
kinetics.fit_leach(times, conversion, *, family="reaction-control",
                   time_unit="min", max_nfev=2000, source_ids=())
settling.fit(times, heights, *, initial_height_m, solids_fraction,
             family="constant-velocity", regime="hindered", area_m2=1.0,
             max_nfev=2000, source_ids=())
```

The spatial frame follows the declared frame object: kind, id, axis_units, trajectory_assumption and source_ids. Coordinates must share metre axes and an explicit two- or three-dimensional geometry. `kriging` calls actual PyKrige OrdinaryKriging or OrdinaryKriging3D, never discards depth and never adds an undocumented nugget. Conflicting coincident samples refuse without a declared replicate/noise policy. Reference fits return curve arrays as `value`, parameters and numerical diagnostics under `diagnostics`.

`settling.fit` takes `solids_fraction` as the initial solids volume fraction. A mass fraction cannot be substituted without both solid and liquid densities and a separate explicit conversion. Returned diagnostics name the volume basis.

## Reconciliation, observer and baseline

```python
reconciliation.reconcile(measured, covariance, A, b, *, nonnegative=False,
                         tolerance=1e-8, units=None, constraint_units=None,
                         source_ids=())
observer.kalman(F, H, Q, R, observations, initial_state, initial_covariance, *,
                nonnegative=False, dt_s=1.0, source_ids=())
baselines.persistence(observation_times, release_times, values, decision_times,
                      *, max_age_s, timebase, row_ids=None, source_ids=())
baselines.fit_healthy_reference(train_features, *, feature_names=None,
                               feature_units=None, source_ids=())
baselines.healthy_distance(reference, query_features, *, clip=5.0,
                           source_ids=())
```

Reconciliation returns an affine feasible vector and retains standardized residuals, raw closure and a gross-error flag. Covariance must be symmetric positive definite and the independent constraint rows full rank. The observer uses the Joseph update and refuses a materially negative posterior when nonnegativity is requested. It retains the unconstrained reference without clipping its state. The healthy reference records medians, IQR/1.349, nonconstant mask and ordered features/units; no remaining feature is a typed refusal. Anomaly threshold selection stays with the caller's separate calibration split.

## Intervals

```python
uncertainty.split_conformal(calibration_residuals, predictions, *, alpha=0.10,
                            source_ids=())
uncertainty.aci(predictions, calibration_residuals, released_targets, *,
                decision_times_s, target_release_times_s, availability_status,
                forecast_ids, timebase, alpha=0.10, gamma=0.01,
                zero_latency=False, source_ids=())
```

ACI is deterministic replay from the supplied initial calibration. It stores each original interval, predicts before consuming same-instant feedback by default, and updates each released outcome exactly once in release order. Alpha is never clipped. `alpha <= 0` is unbounded and `alpha >= 1` is empty. Split-conformal rank above the calibration count is unbounded. JSON bounds are null for these states. Unknown online timebase refuses; unknown releases never update.

## Transport-response estimator

```python
SupportTransportRegressor(ridge=0.1, balance_weight=1.0, smoothness=0.01,
                          seed=11, max_iter=100, kernel_max_iter=200,
                          ablation="none")
estimator.fit(X, Y, *, support, observation_sigma, regime_ids,
              train_indices, validation_indices=(), balance_matrix=None,
              balance_target=None, balance_sigma=None, source_ids=None,
              feature_names=None, feature_units=None, output_names=None,
              output_units=None, availability=None, dependency_groups=None,
              observation_ids=None)
estimator.predict(X, *, support, regime_ids, availability=None,
                  feature_names=None, feature_units=None,
                  source_ids=(), require_identified=False, observation_ids=None)
estimator.bootstrap(X, Y, *, groups, n_bootstrap=200, seed=11, **fit_kwargs)
estimator.profile_mean_lag(X, Y, *, regime, grid=None, **fit_kwargs)
estimator.to_dict()
SupportTransportRegressor.from_dict(state)
```

`X[n,L,p]`, `Y[m,q]`, known `support[m,n]`, `observation_sigma[m,q]`, regime IDs of length n, optional `balance_matrix[k,q]`, `balance_target[n,k]` and `balance_sigma[n,k]` preserve their physical meanings. Train and validation indices refer to observation rows of H/Y. Scaling and balance rows use only grid rows covered by TRAIN supports. Overlapping train/held-out supports refuse. Validation values never optimize a start; candidate selection remains outside this estimator.

The augmented response matrix is checked before allocation and refuses a projected size above 128 MiB. This bound covers the matrix itself, not total process memory. Input-unit re-expression is handled by the training-fitted feature scale. Output coefficients remain physical, so converting every output by a common factor c requires ridge divided by c squared, alongside coherent conversion of targets, uncertainty and balances. An unchanged numeric ridge is not an output-unit-invariance claim.

Known ordered `feature_units` and `output_units` are required despite their null defaults in the signature: omission is a typed `missing-units` refusal. A default never supplies an invented physical unit. Reconciliation without unit metadata is explicitly abstract affine algebra; its diagnostic says `abstract-unspecified`. Physical consumers must declare units and validate material bases before calling it.

`availability` is either null, explicitly recording an offline-only fit, or a mapping containing history release times and grid decision times in verified seconds. An online call must supply known releases no later than the corresponding decision. Unknown support refuses. Missing balance information is refused when balance_weight is positive; balance_weight zero allows the explicitly named no-balance fit.

Fit diagnostics separate convergence, prediction and identification. A positive local rank diagnostic is provisional until the complete bootstrap and profile are available. `require_identified=True` requires all three diagnostics; weak rank, ambiguity or an unfinished diagnostic refuses the physical interpretation. A single lag has no free transport parameter and never establishes recovered residence time. Unseen regimes and changed training-constant features refuse. Negative flow predictions are retained and flagged as physical output refusals, never clipped. Bootstrap and profile are explicit calls so orchestration can run their predeclared full budgets independently of fit. Their outputs never imply universal coverage or plant validity. Serialization records version, ordered names/units, scaling/masks, original observation IDs, source/training identities, kernels, parameters, objective traces, constraints and identification diagnostics.


Post-fit bootstrap and profile calls verify the original TRAIN observation IDs, support, numerical training values, regimes, available balances and unit order against the fitted state's hashes. Expanding a diagnostic into held-out rows or changing the physical problem is a typed refusal. Two to199bootstrap refits are explicit exploratory partial results; only200successful refits complete that diagnostic. Each regime requires its distinct fixed13-point mean-lag profile. Completing one regime never certifies an unprofiled regime. Restored states retain the same known-unit and unique-name checks as fitting. Generic2Dmetric geometry does not assert observed collar lineage; the consumer supplies that evidence.
