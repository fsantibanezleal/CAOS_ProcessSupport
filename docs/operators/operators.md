# Physical and statistical operators

These operators answer bounded numerical questions about observations. They do not infer the meaning of a column from its name. A caller must establish the quantity, unit, material basis, source identity, support and decision information before using a reference model. Sampling and sample preparation are part of the measurement chain when the intended target extends beyond the delivered specimen, as explained in the [Eurachem sampling guide](https://www.eurachem.org/images/stories/Guides/pdf/UfS_2019_EN_P2.pdf).

## Compositing and causal alignment

For positive declared support weights, the composite is

$$\bar{x}=\frac{\sum_i w_i x_i}{\sum_i w_i}.$$

Here x is the measured quantity and w represents declared mass, length or duration. Those supports are alternatives with different meanings. A two-metre interval is not automatically twice the dry mass of a one-metre interval. Density, diameter, moisture and recovery information would be needed to justify that conversion. Wet-mass and dry-solids assays cannot be combined by merely relabelling a weight.

For values 1 and 3 with weights 1 and 3, the contributions are 0.25 and 2.25 and the result is 2.5. Constant fields remain constant under any positive compatible weights. Multiplying all weights by the same unit-conversion factor leaves the composite unchanged. The result retains normalized weights, effective support, original row IDs and excluded rows. An explicit observed-only policy reports the lost support fraction. A censored value is refused because a limit is not a point observation; it is never converted to zero.

Alignment considers observation end, release and decision separately. At decision d, a row can participate only if its observation end and documented release are no later than d and its age does not exceed the declared maximum. A bounded release uses its documented upper endpoint. Unknown release is excluded. The latest observed eligible row is selected; conflicting rows at the same observation end require an explicit replicate policy.

Numeric timestamps must share verified UTC or verified relative seconds. An ambiguous local clock is refused. Original row order is not a clock. Retrospective mode is explicitly offline and does not convert unknown availability into a causal claim. Persistence uses the same release checks and therefore has no output when there is no valid predecessor.

## Missingness, drift and reference information

`quality.profile` preserves the raw vector and flags every generated fill. Bounded forward fill uses only a preceding value and stops after the declared consecutive gap. It never interpolates from a later observation. Median and scale are fitted only on supplied training indices, or supplied as an already frozen reference. The rolling inspection uses a trailing window. A constant window is a quality signal; a changed constant training reference is reported without inventing a variance.

A standardized median shift can indicate drift or a real operating-regime change. The code deliberately uses that combined label. A large score does not identify which mechanism occurred, and filling a gap does not establish its missingness mechanism. Users must inspect reference selection, sampler changes, maintenance and ore changes before attributing a shift to sensor failure.

## Metric interpolation and ordinary kriging

IDW uses normalized inverse-distance weights, with a numerically stable logarithmic calculation for nonzero distances. An exact sample coordinate returns that sample's admitted value. Coincident records with matching values can share a documented support aggregation. Conflicting values refuse unless the caller explicitly chooses weighted replicate averaging and supplies positive support weights. The original replicate row groups remain in the result.

Distance requires a common metric frame. A documented local metre frame can support conditional interpolation without a geodetic datum, but it cannot support geographic placement or an invented reprojection. Two-dimensional collar coordinates paired with a hole composite describe a different target from a measured interval in three dimensions. A vertical midpoint derived without a trajectory survey is labelled authored geometry.

Ordinary kriging calls the actual [PyKrige two-dimensional](https://geostat-framework.readthedocs.io/projects/pykrige/en/stable/generated/pykrige.ok.OrdinaryKriging.html) or [three-dimensional engine](https://geostat-framework.readthedocs.io/projects/pykrige/en/stable/generated/pykrige.ok3d.OrdinaryKriging3D.html). It uses the declared spherical, exponential or Gaussian variogram, six training-only lag bins and no hidden pseudo-inverse or nugget. A caller can pass training-fitted variogram parameters explicitly. The adapter retains fitted parameters and checks the ordinary mean constraint independently. Negative variance beyond a relative rounding tolerance refuses. Rounding-level adjustment is recorded with the original variance.

The kriging variance is conditional on the chosen covariance model and admitted data. It is not uncertainty about an unknown geological domain, assay support mismatch or the frame itself. Held-out source holes, rather than randomly withheld rows from the same hole, are needed for an honest spatial generalization question.

## Fragmentation, size distributions and energy

`blasting.kuznetsov` implements the Cunningham-adapted Kuz-Ram central median convention:

$$x_{50}=A(V/Q)^{0.8}Q^{1/6}(115/E)^{19/30}\quad\text{cm}.$$

A is a declared empirical rock factor, V is blasted volume in cubic metres, Q is explosive mass in kilograms and E is relative weight strength with ANFO equal to 100. The factor 115 corresponds to TNT in that strength convention. The original Kuznetsov relation concerned a mean-size interpretation; treating it as the adapted median without naming the convention would conceal a real distinction. [Sanchidrián and Ouchterlony](https://doi.org/10.1007/s00603-016-1131-9) discuss the mean/characteristic/median issue and the assumptions of these empirical laws. The function's metadata explicitly names the adaptation and unestablished local calibration. It produces no blast-safety or vibration recommendation.

The Rosin-Rammler cumulative passing model is

$$P(s)=1-\exp[-(s/a)^b],\qquad a>0,\ b>0.$$

Size s and scale a share the declared length unit; b is dimensionless. The scale is the characteristic 63.2-percent passing size, not the median. The reported 80-percent passing size is a times the b-th root of minus log 0.2. Increasing sieve sizes, nondecreasing cumulative fractions and at least two interior fractions are required. The solver operates on positive log parameters and reports its bounds, residuals, rank and condition. A nonmonotone cumulative table or censored-to-zero substitution is not silently corrected.

The Bond reference uses micrometre sizes and a work index in kWh per dry tonne:

$$W=10W_i\left(P_{80}^{-1/2}-F_{80}^{-1/2}\right).$$

F80 must exceed positive P80. The adapter converts millimetres or metres to micrometres before applying the coefficient. With F80 equal to 400 micrometres, P80 equal to 100 and work index 10 kWh/t, the result is 5 kWh/t. The [Global Mining Guidelines Group's Bond efficiency guideline](https://gmggroup.org/wp-content/uploads/2024/07/GUIDELINE__Determining-the-Bond-Efficiency-of-Industrial-Grinding-Circuits_2021.pdf) explains the laboratory and operating-index distinction. A numerical energy calculation does not calibrate a plant or establish the correctness of a work-index test.

## Batch flotation and leaching

The flotation families are a single first-order rate and a uniform rate distribution:

$$R(t)=R_\infty(1-e^{-kt}),$$

$$R(t)=R_\infty\left[1-\frac{1-e^{-k_{\max}t}}{k_{\max}t}\right].$$

The [published distributed-reaction formulation](https://www.mdpi.com/2075-163X/10/10/913) makes the parameter distinction explicit: the rectangular model's rate is the distribution's upper endpoint; its mean is half that endpoint. Recovery and asymptote are fractions, while rate is inverse declared time. The implementation evaluates the removable zero-time limit stably and uses four log-spaced starts, bounded nonlinear least squares and training-residual bootstrap refits. Bootstrap draws outside fractional support are refused rather than clipped. The requested, successful and refused counts remain visible.

A fit needs at least five distinct positive times. A locked-cycle recovery scalar is not a kinetic time series. Full rank does not establish the chosen family as uniquely correct: mixtures, changing chemical conditions and a short observation window can generate similar curves. The package reports rank and conditioning and does not label a poorly identified covariance as reliable. The broader [first-order distribution study](https://doi.org/10.1016/S0301-7516(99)00069-1) shows why presupposing a rate distribution limits interpretation.

The shrinking-core references fit reaction or product-layer diffusion forms:

$$1-(1-X)^{1/3}=kt,$$

$$1-3(1-X)^{2/3}+2(1-X)=kt.$$

X is conversion fraction and k has inverse-time units under the stated normalization. The implementation fits the transformed residual, returns the inverse curve, and reports a rate-objective profile and the observed conversion range. A comparable [primary reactive-transport derivation](https://www.sciencedirect.com/science/article/pii/S0309170826000795) distinguishes reaction and diffusion contributions. This reference fit does not model heap permeability, channeling, thermal transport or safe reagent dosage. A single-family fit explicitly leaves discrimination among mechanisms unestablished.

## Settling, reconciliation and inventory

Reduced interface models use either a constant velocity or exponential height decay from a declared initial height. They describe a bounded illustrative settling interval rather than a thickener design. A declared compressive regime refuses. The closed-column accounting assumes constant solids volume and no water loss. The initial solids fraction is a volume fraction, not a mass fraction; conversion from mass fraction needs both phase densities. Solids volume is initial height times area times initial solids volume fraction; suspension water is current suspension volume minus solids volume; clarified water is the volume released above the interface. Their sum equals initial water volume at every fitted time. Heights below the pure-solids volume or above the initial column violate this declared model.

Affine reconciliation minimizes a covariance-weighted discrepancy subject to A x equals b. Positive-definite covariance is required. The unconstrained solution uses a Cholesky/linear solve, not an explicit normal-matrix inverse. Requested nonnegativity uses actual SLSQP and checks both solver success and affine feasibility. The adapter preserves raw closure, standardized corrections and a gross-discrepancy flag. Enforcing a balance does not locate a faulty instrument or prove the measurements were accurate.

The dynamic observer uses known discrete F, H, Q and R matrices. The posterior covariance follows the Joseph form, preserving the declared linear Gaussian assumptions. Singular zero-variance directions are accepted only when the corresponding deterministic observation is consistent. If nonnegativity is requested and a posterior is materially negative, the core raises a refusal carrying the unconstrained diagnostic reference. It never clips the state while retaining an incompatible covariance.

## Healthy references and intervals

The transparent anomaly score fits training medians and IQR/1.349 scales, drops zero-information dimensions, imputes query gaps with the fitted median and averages clipped squared standardized distances. The clipping threshold is dimensionless. Changed dropped dimensions and imputed cells remain explicit. A constant training matrix refuses. Selecting an alert threshold requires a separate admissible healthy calibration population; this function does not borrow test outcomes or claim remaining useful life.

Split-conformal intervals use the residual order statistic at rank ceiling of (n+1)(1-alpha). A rank exceeding the calibration count produces an unbounded interval. Interpolation would change the finite-sample procedure. The [conformal tutorial](https://arxiv.org/abs/2107.07511) describes the exchangeability assumptions; temporal or changing-ore data do not inherit them automatically.

Fixed-step adaptive inference uses the [Gibbs-Candes update](https://arxiv.org/abs/2106.00170). Every delayed outcome is paired with its stored original interval and consumed once, in release order. Prediction precedes same-instant feedback by default. Unknown release records never update. Alpha is not clipped: values at or below zero give an unbounded interval and values at or above one give an empty interval. The result retains the exact alpha path, original states and updates, without a conditional operational-safety guarantee.
