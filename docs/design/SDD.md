# ProcessSupport numerical design

Version 1.0.0. The numerical component is independently installable as processsupport 0.1.1. Its boundary accepts explicitly declared observations, histories, support weights, physical units and available information. It returns numerical results with diagnostics or a typed refusal. It neither retrieves hidden simulator truth nor invokes a product pipeline. The 0.1.1 patch changes metadata only and retains the existing transport serialized-state 0.1.0 compatibility marker; it does not rewrite historical model provenance or change the numerical implementation.

## Ownership and non-goals

The core owns weighted support, causal alignment, quality profiles, metric interpolation, physical reference models, constrained reconciliation, a linear inventory observer, healthy-reference distances, conformal intervals and transport-response estimation. Learned tree, Gaussian-process, convolutional and autoencoder pipelines remain external consumers. A spatial drawing with assumed depth is never a surveyed trajectory. A successful fit is never evidence of plant control safety or recovered physical transport.

## Contracts

The public signatures and typed failure/result contract are in [api.md](../api.md). Observation, aligned-case and model-io version 1.0.0 meanings are retained: original source IDs, ordered features/units, explicit availability status and support identity. Unknown availability remains offline-only. A result's `to_dict` contains JSON-safe values; unbounded and empty intervals have explicit states and null endpoints.

## Numerical requirements and verification

| ID | Requirement | Gate |
|---|---|---|
| PS-01 | THE composite SHALL use positive declared compatible support and retain row contributions. | tests/test_operators.py::test_support_hand_calculation_and_lineage |
| PS-02 | WHEN a decision occurs, THE aligner SHALL exclude future, unknown and stale releases. | tests/test_operators.py::test_asof_release_boundary_unknown_stale |
| PS-03 | THE reconciliation SHALL solve the declared covariance-weighted affine problem without hiding raw discrepancies. | tests/test_operators.py::test_affine_reconciliation_independent_solution |
| PS-04 | IF covariance or physical state is invalid, THEN THE core SHALL refuse rather than silently clip. | tests/test_operators.py::test_reconcile_infeasible_and_singular_refuse; tests/test_operators.py::test_joseph_observer_analytic_update_and_negative_refusal |
| PS-05 | THE physical reference fits SHALL recover independently manufactured particle, kinetic and dimensional examples. | tests/test_operators.py::test_particle_quantile_manufactured_oracle; test_flotation_actual_fit_and_bootstrap; test_leach_independent_inverse_oracle; test_bond_units_and_exact_reference |
| PS-06 | THE settling fit SHALL preserve the explicit solids and water inventory. | tests/test_operators.py::test_settling_conservation_and_compression_refusal |
| PS-07 | THE anomaly reference SHALL fit only supplied training data and retain zero-information masks. | tests/test_operators.py::test_healthy_distance_unit_equivariance_constant_mask |
| PS-08 | THE interval core SHALL preserve exact finite ranks, original intervals and once-only delayed updates. | tests/test_operators.py::test_conformal_exact_rank_and_unsupported_rank; test_delayed_aci_uses_original_interval_once |
| PS-09 | THE transport solver SHALL use the reviewed constrained alternating objective and independently verified analytic derivatives. | tests/test_transport.py::test_gradient_matches_finite_difference; test_simplex_and_monotone_blocks |
| PS-10 | IF transport is unsupported, weakly identified or unconverged, THEN THE estimator SHALL refuse the affected interpretation. | tests/test_transport.py::test_unknown_support_refuses; test_weak_identification_refuses; test_nonconvergence_not_hidden |
| PS-11 | THE fitted state SHALL preserve names, units, split identities and numerical predictions across serialization. | tests/test_transport.py::test_serialization_and_test_truth_never_enters_fit |

## Algorithm and oracle

The complete [support-transport design](support-transport.md) governs the objective, eight starts, least-squares response block, SLSQP simplex blocks, nonincreasing objective, convergence criteria, unregularized identification Jacobian, block bootstrap and mean-lag profile. Independent tests use direct hand calculations and manufactured functions, rather than using the estimator to generate its own expected outputs. The generator recipe is separately authored and is never an estimator helper.

All output flows remain physical. Feature scaling is fitted only on grid rows covered by TRAIN support. Validation labels do not select starts. Training and held-out supports may not overlap. Optional balances must actually be available, with declared positive uncertainty. Regularization and smoothness rows never count as data identification. Prediction and physical identification are separate result fields.

## Boundaries and acceptance

Each numerical function validates finite arrays, shapes, domains, declared units and its applicable support/availability semantics. Numerical tolerance constants are dimensionless or explicitly relative to a declared scale. The library makes no filesystem choice, network call or model-provider substitution. Optional PyKrige absence is an explicit dependency refusal. The local wheel must be installed into a consumer environment and the full numerical suite must pass before integration acceptance. Publication, complete product comparisons and operational validation are separate evidence.
