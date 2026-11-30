# Support-aware transport regression

Design version 1.0.0. This specifies an algorithm and a falsifiable study, not a demonstrated novel or superior method. Delay-aware reconciliation is established prior art: https://www.sciencedirect.com/science/article/pii/S0301751696000257 and https://doi.org/10.1016/j.arcontrol.2012.09.005. Ordinary support-aware Ridge, tuned boosting and GP comparisons are mandatory.

## Data and physical quantities

The canonical synthetic task has a five-minute time grid, 13 lag bins covering the current and preceding hour, and four causally available inputs: ore-hardness index, feed setpoint in dry tonnes/hour, water setpoint in cubic metres/hour, and pump-speed fraction. Input history X has shape[n, L, p], with L<=13, p=4. Three output quantities are dry-mass flows: feed, concentrate and tailings, in tonnes/hour. No latent world-model or controller is introduced.

Known support H has shape[m, n], nonnegative entries and row sums 1. Each row averages grid flows over its documented sampling interval with duration weights. Unknown support is refused rather than inferred from held-out outcomes. Target Y has shape[m, 3]. Declared measurement scales sigmaY[m, 3] are strictly positive. The physical balance row is B=[1, -1, -1], balance_target[n, 1]=0, with declared positive balance uncertainty sigmaB[n, 1]. Conservation is a prior physical law; zero imbalance does not reveal a held-out flow label.

Regime labels are declared available upstream ore categories derived from input hardness, not the true transport kernel or output. True kernels, noiseless states and unreleased outcomes belong only to evaluation. Every comparator gets the same histories, supports, balances, scales and regime metadata. An unseen regime refuses identified transport and may show a separately named pooled reference; it never receives an oracle regime inferred from test targets.

## Predictor and objective

For regime r, the kernel w_r is nonnegative and sums to 1. Transported inputs are u_t=sum_l w_{r(t), l}X[t, l, :]. The response is z_t=[1, u_t]Theta, with Theta shape[p+1, 3]. The intercept is not ridge-penalized. Initial implementation is linear response with regime-conditioned transport; it does not claim arbitrary nonlinear plant dynamics.

Let Z(w) collect the intercept and transported inputs. Observed predictions are H Z(w) Theta. Let D remove the intercept row for regularization, and D1 be the first-difference operator on lag bins. The minimized training objective is

$$ J(Theta, w)=mean(((H Z(w)Theta-Y)/sigmaY)^2)+lambda_theta\lVert DTheta\rVert_F^2+lambda_b mean(((Z(w)Theta B^T-d)/sigmaB)^2)+lambda_s\sum_r\lVert D1w_r\rVert_2^2. $$

Every division is elementwise in a declared physical quantity or a training-only normalized scale. The observation term uses TRAIN target rows only; the balance term uses grid rows belonging exclusively to those training supports. Validation and test inputs/labels do not optimize parameters. A training observation whose support overlaps a held-out region is purged before fitting. Uncertainty scales are declared instrument/simulator inputs, never estimated from test residuals.

For fixed w, the objective is a convex quadratic in Theta. Construct an augmented least-squares system containing uncertainty-weighted support observations, ridge rows and balance rows, then solve with scipy.linalg.lstsq. Do not explicitly invert a normal matrix. For fixed Theta, predicted outputs are linear in each kernel and the objective is convex quadratic on the product of simplices. Solve that block with scipy.optimize.minimize(method='SLSQP'), analytic gradient, bounds[0, 1], one equality sum(w_r)=1 per observed regime, ftol 1e-10, maxiter 200. The overall alternating problem is biconvex, so no global optimum guarantee is asserted.

## Alternating algorithm

1. Validate X, H, Y, B, d, sigma shapes, finite values, support identity, train/validation group separation and available regimes. Reject negative H, zero support mass, nonpositive scales and future data.
2. Fit feature scaling on TRAIN only. Keep response Theta and outputs in physical tonnes/hour without centering or output scaling; sigmaY and sigmaB normalize residuals in those physical units, so B and d remain physical and require no transformed-constraint shortcut. Retain constant-feature masks and refuse an empty identifiable design.
3. Use eight starts: uniform kernel, six normalized triangular kernels centered at round(linspace(0, L-1, 6)), with half-width 2 bins, and one seeded Dirichlet kernel. Starts are identical across hyperparameter candidates and recorded.
4. Solve Theta by augmented least squares at fixed w; compute the full objective and constraint violation.
5. Solve each kernel block by constrained SLSQP with analytic derivatives. Accept only a feasible, nonincreasing objective; if objective rises beyond 1e-10 relative, backtrack on the old/new kernel segment. If no feasible descent exists, retain the old feasible state and report the stalled block.
6. Alternate at most 100 times. Stop only when relative objective improvement<1e-7 and maximum parameter change<1e-6 for three successive iterations. Record objective, steps and simplex/balance residuals. A solver failure is not convergence.
7. Select the best feasible converged start by training objective within that candidate. VALIDATION selects among 12 fixed regularization candidates. Candidate grid is ridge[0.01, 0.1, 1] x balance_weight[0, 1] x smoothness[0.01, 0.1]. Test outcomes never pick a start or candidate.
8. Run identification diagnostics before declaring a recovered transport law. Export prediction and identification/refusal as separate fields. A refused physical interpretation may retain a labelled predictive fit, while the decision surface uses the explicit reference lane.

The analytic derivative is d u_t/d w_{r, l}=X[t, l, :] for matching regime r and 0 otherwise. Therefore d z_t/d w_{r, l}=X[t, l, :]Theta[1:, :], and d observed_prediction/dw=H times that grid derivative. Include2D1^TD1w for smoothness. Independent central finite differences at step 1e-6 must match the analytic objective gradient at atol1e-5/rtol1e-4on nondegenerate fixtures. Simplex perturbations use a reduced L-1 parameterization so the derivative oracle does not leave the feasible manifold silently.

## Identification and refusal

The unregularized observation-plus-known-balance Jacobian, after training normalization and removing redundant simplex coordinates, must have relative smallest singular value>=1e-8. Do not include ridge/smoothness rows when claiming the data identified transport. The diagnostic reports active-face assumptions, rank and condition number. A nearly zero excitation design, an unobserved regime, fewer independent support observations than free coefficients, or unsupported H receives a typed refusal.

Refit200source-support/episode-block bootstrap samples on training data with the frozen hyperparameters. This is a diagnostic uncertainty procedure, not a universal coverage theorem. Record kernel mean residence time and predictive dispersion. If the central 95 percent kernel-mean interval spans more than half the admissible lag range, or equally good feasible starts differ by more than half that range, report transport as weakly identified. These are predeclared research refusal thresholds, not plant safety limits. A negative refusal result is retained.

Profile a kernel's mean lag on a fixed grid of 13 values, minimizing the remaining training parameters under the same constraints. Plot objective increase, not an unjustified likelihood confidence interval. The linear/noiseless manufactured case tests exact recovery; weak-excitation, symmetric/multimodal and changing-regime cases test ambiguity. No target support or lag is estimated from test outcomes.

## Generator and evaluation protocol

The source generator independently creates nonnegative feed, concentrate and tailings truth with exact feed=concentrate+tailings. Known inputs are stepped and smoothly varying within bounds; an independent nonlinear separation-yield law depends on hardness/water/pump state. True transport kernels can be narrow, broad or bimodal, conditioned on available regime labels. Add declared measurement noise after support integration. Store truth separately from fit inputs. Balance-error variants deliberately violate an asserted balance so the failure is visible rather than engineered away.

Six families are nominal, weak excitation, unknown support, regime-delay change, bimodal transport and balance error. TRAIN/VALIDATION/CALIBRATION/TEST are forward blocks within seeded episodes. Purge at least L-1 plus maximum support width grid bins at each boundary; with L13and support width 6 this is 18 bins, or 90 minutes. No support/window crosses a partition. Seeds11, 29, 47 are repeated trials; additional generated seed families are held out from all tuning.

Required comparators are training mean, persistence when a released predecessor exists, fixed-lag support-aware Ridge, uniform-kernel support-aware Ridge, tuned histogram boosting and GP on the same support-aggregated histories. Supply support duration and available regime/balance metadata equally. Report raw and uncertainty-weighted-reconciled boosting/GP outputs when the shared balance is applied; this wrapper is named, not hidden. All methods score the same observation targets. Baselines that ignore support/balance are explicit ablations, not the sole competitors.

Primary scores are per-stream MAE/RMSE in tonnes/hour and paired prediction-error deltas. Secondary scores are physical balance residual, nonnegative-flow violations, interval coverage/width, refusal correctness, identified-kernel mean-lag error against evaluation-only truth and identification rate. There is no combined score. Use paired seed/episode-block95percent intervals and 1000 resamples. Match available histories and cap tuning at 12 candidates per learned family; report the actual compute and training-row differences. GPR's1000row cap receives a matched-data sensitivity.

Hypothesis H1is at least 5 percent lower mean per-stream RMSE than the strongest eligible support-aware comparator, with paired 95 percent interval excluding 0 improvement, on nominal identified held-out cases. H2is at least 20 percent smaller standardized balance residual without an RMSE increase exceeding 2 percent. H3is at least 90 percent refusal sensitivity on manufactured nonidentifiable cases with false refusal<=10 percent on identified controls. These are research success thresholds, not results. Failure of any is reported separately; no combined pass hides it.

Ablations are fixed-transport, point-support, no-balance and shared-regime, one component removed at a time under the same split/budget. Include nonlinear-response and regime-shift failures even if a tree outperforms the linear response. No authentic data currently establishes known transport/support ground truth, so this study supports implementation and controlled identifiability conclusions only, not plant accuracy or recovered mine residence time.

## Acceptance and outputs

The package API is processsupport.transport.SupportTransportRegressor.fit(X, Y, support=H, observation_sigma=sigmaY, balance_matrix=B, balance_target=d, balance_sigma=sigmaB, regime_ids=r, train_indices=..., validation_indices=...). A fitted bundle contains Theta, kernels, ordered feature/output names and units, normalization/masks, regime policy, objective trace, convergence/identification state, split/source/version/digests and documented constraints. predict uses only currently available histories and known support; a missing/unseen required regime refuses the identified method and labels any reference separately.

Gate: tests/test_transport.py::test_gradient_matches_finite_difference; test_simplex_and_monotone_blocks; test_manufactured_recovery; test_unknown_support_refuses; test_weak_identification_refuses; test_test_truth_never_enters_fit; tests/test_transport_protocol.py::test_equal_information_and_ablation_matrix. These are planned acceptance tests, not executions claimed by the design.


## Exact generator and short-history rules

The complete independent generator recipe is docs/design/transport-generator.json:12episodes per repetition, 6TRAIN/2VALIDATION/2CALIBRATION/2TEST, 288 five-minute bins each, 12 cold-startbins excluded, explicit seed families, inputbounds/step distributions, fixed instrument noise, nonlinear yield law, true kernels, supports and all six stress transformations. True parameters are evaluation-only. The algorithm does not call its own predictor to generate truth.

For lag_bins=1, the sole kernel is[1]; there is no free transport parameter and no recovered-residence claim. For lag_bins=2, deduplicate deterministic grid/triangular starts and fill to eight feasible starts with recorded Dirichlet seeds. For every L, kernel length equals actual supplied history, normalizedsum 1; no empty start and no unseenhistorypadding. The canonical scientific study usesL13.

Gate: tests/test_transport.py::test_physical_output_offset_and_unit_conversion verifies that converting outputunits transforms Y, sigmaY, B, d, sigmaB coherently and cannot silently center a physical balance. If a future implementation optimizes centered outputs zn=(z-c)/s, it must explicitly use Bn=Bdiag(s), dn=d-Bc and sigmaYn=sigmaY/s in a versioned amended contract; the present implementation does not do so.

Comparator selection and all budgets freeze before test. An amended budget after inspecting test outcomes requires a new study with fresh held-out observations; old test data are consumed. The best TEST comparator can be reported descriptively but cannot retroactively define the inferential comparator.
