"""Bounded batch kinetic reference models; no implied full-plant transport."""

import numpy as np
from scipy.optimize import least_squares, brentq
from ._validation import array, require
from .results import NumericalResult, ScientificRefusal


def _data(times, values, time_unit):
    t, y = array(times, "times", 1), array(values, "values", 1)
    require(
        t.shape == y.shape and len(np.unique(t[t > 0])) >= 5,
        "sampling",
        "At least five distinct positive times are required",
    )
    require(np.all(t >= 0) and np.all(np.diff(t) > 0), "timebase", "Times must increase and be nonnegative")
    require(time_unit in {"s", "min", "h"}, "units", "Declare a supported time unit")
    require(
        np.all((y >= 0) & (y <= 1)),
        "fraction-domain",
        "Measured conversion/recovery must be a fraction in [0,1]",
    )
    require(np.ptp(y) > 1e-12, "identification", "A constant response cannot identify a kinetic law")
    return t, y


def _flotation_curve(t, rate, asymptote, family):
    u = rate * t
    if family == "first-order":
        return asymptote * (-np.expm1(-u))
    ratio = np.ones_like(u)
    np.divide(-np.expm1(-u), u, out=ratio, where=u != 0)
    return asymptote * (1 - ratio)


def _fit_flotation(t, y, family, max_nfev):
    time_scale = float(t.max())
    candidates = []
    for start in np.logspace(-2, 2, 4):
        opt = least_squares(
            lambda p: _flotation_curve(t, p[0] / time_scale, p[1], family) - y,
            [start, min(0.999999, max(0.01, float(y.max())))],
            bounds=([1e-12, 0], [1e6, 1]),
            max_nfev=max_nfev,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        if opt.success:
            candidates.append(opt)
    if not candidates:
        raise ScientificRefusal("nonconvergence", "No bounded kinetic start converged")
    opt = min(candidates, key=lambda o: float(o.fun @ o.fun))
    return opt, np.array([opt.x[0] / time_scale, opt.x[1]])


def fit_flotation(
    times,
    recovery,
    *,
    family="first-order",
    time_unit="min",
    max_nfev=2000,
    bootstrap_samples=200,
    seed=11,
    source_ids=(),
):
    require(family in {"first-order", "rectangular-rate"}, "family", "Unsupported flotation family")
    require(
        1 <= max_nfev <= 2000 and 0 <= bootstrap_samples <= 200,
        "budget",
        "Kinetic fit/bootstrap budget exceeded",
    )
    t, y = _data(times, recovery, time_unit)
    opt, params = _fit_flotation(t, y, family, max_nfev)
    fitted = _flotation_curve(t, *params, family)
    rank = np.linalg.matrix_rank(opt.jac)
    condition = float(np.linalg.cond(opt.jac))
    residual = y - fitted
    samples = []
    failures = 0
    rng = np.random.default_rng(seed)
    for _ in range(bootstrap_samples):
        generated = fitted + rng.choice(residual - residual.mean(), len(t), replace=True)
        # Bootstrap draws outside fractional measurement support are refused, not clipped.
        if np.any((generated < 0) | (generated > 1)):
            failures += 1
            continue
        try:
            _, parameter = _fit_flotation(t, generated, family, max_nfev)
            samples.append(parameter)
        except ScientificRefusal:
            failures += 1
    interval = np.quantile(samples, [0.025, 0.975], axis=0).tolist() if len(samples) >= 2 else None
    identified = bool(rank == 2 and condition < 1e8)
    return NumericalResult(
        fitted,
        dict(
            parameters={"rate": float(params[0]), "asymptote": float(params[1])},
            rate_unit="1/" + time_unit,
            rate_interpretation="single rate"
            if family == "first-order"
            else "upper limit of a uniform rate distribution; its mean is rate/2",
            family=family,
            rank=int(rank),
            condition=condition,
            identified=identified,
            residuals=fitted - y,
            bounds={"asymptote": [0.0, 1.0], "dimensionless_rate": [1e-12, 1e6]},
            bootstrap={
                "requested": bootstrap_samples,
                "successful": len(samples),
                "refused": failures,
                "parameter_percentiles_95": interval,
                "coverage_claim": False,
            },
            nfev=int(opt.nfev),
        ),
        source_ids,
        status="available" if identified else "partial",
        unit="fraction",
    )


def fit_leach(times, conversion, *, family="reaction-control", time_unit="min", max_nfev=2000, source_ids=()):
    require(
        family in {"reaction-control", "diffusion-control"}, "family", "Unsupported shrinking-core family"
    )
    require(1 <= max_nfev <= 2000, "budget", "Fit budget cannot exceed 2000 evaluations")
    t, x = _data(times, conversion, time_unit)

    def transform(z):
        if family == "reaction-control":
            return 1 - np.cbrt(1 - z)
        return 1 - 3 * np.cbrt(1 - z) ** 2 + 2 * (1 - z)

    target = transform(x)
    initial = max(float(t @ target / (t @ t)), np.finfo(float).eps / t.max())
    opt = least_squares(
        lambda k: k[0] * t - target,
        [initial],
        bounds=(0, np.inf),
        max_nfev=max_nfev,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    if not opt.success:
        raise ScientificRefusal("nonconvergence", "Leaching fit did not converge")
    rate = float(opt.x[0])
    fitted = []
    for ti in t:
        z = rate * ti
        fitted.append(
            0.0 if z <= 0 else 1.0 if z >= 1 else brentq(lambda a: transform(a) - z, 0, 1, xtol=1e-13)
        )
    profile_rates = rate * np.linspace(0.1, 2, 13)
    profile = [float(np.mean((k * t - target) ** 2)) for k in profile_rates]
    return NumericalResult(
        np.asarray(fitted),
        dict(
            parameters={"rate": rate},
            rate_unit="1/" + time_unit,
            family=family,
            rank=int(np.linalg.matrix_rank(opt.jac)),
            condition=float(np.linalg.cond(opt.jac)),
            conversion_range=[float(x.min()), float(x.max())],
            transformed_residuals=rate * t - target,
            rate_profile={"rates": profile_rates, "objective": profile},
            family_discrimination="not-established-by-single-family-fit",
            nfev=int(opt.nfev),
        ),
        source_ids,
        unit="fraction",
    )
