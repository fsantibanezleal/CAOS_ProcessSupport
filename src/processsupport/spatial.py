"""Metric IDW and actual PyKrige adapters with preserved geometry evidence."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from ._validation import array, ids, require
from .results import NumericalResult, ScientificRefusal, DependencyUnavailable


def _prepare(coordinates, values, queries, frame, row_ids, weights=None, policy="matching-only"):
    x, y, q = array(coordinates, "coordinates", 2), array(values, "values", 1), array(queries, "queries", 2)
    require(
        len(x) == len(y) and x.shape[1] == q.shape[1] and x.shape[1] in {2, 3},
        "geometry",
        "Shared two- or three-dimensional coordinates are required",
    )
    require(
        isinstance(frame, dict)
        and frame.get("kind") in {"local-metric", "geodetic-projected"}
        and frame.get("axis_units") == "m"
        and bool(frame.get("id"))
        and bool(frame.get("source_ids")),
        "metric-frame",
        "Document a common metre frame and its source",
    )
    require(
        frame.get("trajectory_assumption") in {"surveyed", "vertical-assumed", "not-applicable"},
        "geometry",
        "Declare trajectory evidence",
    )
    if x.shape[1] == 3:
        require(
            frame["trajectory_assumption"] != "not-applicable",
            "geometry",
            "Three-dimensional support requires surveyed or explicitly assumed trajectory",
        )
    names = ids(row_ids, len(x))
    w = np.ones(len(x)) if weights is None else array(weights, "support_weights", 1)
    require(
        len(w) == len(x) and (w > 0).all(), "support", "Replicate weights must be positive and match rows"
    )
    require(policy in {"matching-only", "weighted-mean"}, "replicates", "Unknown replicate policy")
    unique, inverse = np.unique(x, axis=0, return_inverse=True)
    targets, groups = [], []
    for i in range(len(unique)):
        group = np.flatnonzero(inverse == i)
        matching = np.all(y[group] == y[group[0]])
        require(
            matching or (policy == "weighted-mean" and weights is not None),
            "coincident-conflict",
            "Coincident values disagree without a declared noise/weighted-replicate policy",
            row_ids=[names[j] for j in group],
        )
        targets.append(float(np.average(y[group], weights=w[group])))
        groups.append([names[j] for j in group])
    return unique, np.asarray(targets), q, groups


def idw(
    coordinates,
    values,
    queries,
    *,
    frame,
    power=2.0,
    neighbors=16,
    support_weights=None,
    row_ids=None,
    source_ids=(),
    replicate_policy="matching-only",
):
    x, y, q, groups = _prepare(
        coordinates, values, queries, frame, row_ids, support_weights, replicate_policy
    )
    require(
        np.isfinite(power) and power > 0 and isinstance(neighbors, (int, np.integer)) and neighbors > 0,
        "parameters",
        "Positive IDW power and neighbor count are required",
    )
    distance = cdist(q, x)
    estimates = []
    neighbor_rows = []
    sums = []
    for d in distance:
        exact = np.flatnonzero(d == 0)
        selected = exact[:1] if len(exact) else np.argsort(d, kind="stable")[: min(neighbors, len(x))]
        if len(exact):
            w = np.ones(1)
        else:
            log_weight = -power * np.log(d[selected])
            w = np.exp(log_weight - log_weight.max())
            w /= w.sum()
        estimates.append(float(w @ y[selected]))
        sums.append(float(w.sum()))
        neighbor_rows.append([groups[i] for i in selected])
    return NumericalResult(
        np.asarray(estimates),
        dict(
            frame=frame,
            dimension=x.shape[1],
            replicate_groups=groups,
            replicate_policy=replicate_policy,
            neighbors=neighbor_rows,
            weight_sums=sums,
            power=power,
            geometry_evidence=_geometry(frame, x.shape[1]),
        ),
        source_ids,
    )


def _geometry(frame, dimension):
    if dimension == 2:
        return "declared-2D-metric-support"
    return (
        "authored-vertical-midpoint"
        if frame["trajectory_assumption"] == "vertical-assumed"
        else "surveyed-support"
    )


def kriging(
    coordinates,
    values,
    queries,
    *,
    frame,
    dimension=2,
    variogram_model="spherical",
    variogram_parameters=None,
    nlags=6,
    row_ids=None,
    source_ids=(),
):
    x, y, q, groups = _prepare(coordinates, values, queries, frame, row_ids)
    require(
        dimension in {2, 3} and x.shape[1] == dimension,
        "geometry",
        "Kriging dimension must match all coordinate axes",
    )
    require(
        len(x) >= dimension + 1 and np.linalg.matrix_rank(x - x.mean(axis=0)) == dimension,
        "geometry-rank",
        "Declared spatial dimensions lack independent coordinate support",
    )
    require(
        variogram_model in {"spherical", "exponential", "gaussian"} and nlags == 6,
        "variogram",
        "Use a declared model and six training-only lag bins",
    )
    try:
        from pykrige.ok import OrdinaryKriging
        from pykrige.ok3d import OrdinaryKriging3D
    except ImportError as exc:
        raise DependencyUnavailable(
            "missing-dependency", "Install processsupport[spatial] for actual PyKrige"
        ) from exc
    kwargs = dict(
        variogram_model=variogram_model,
        variogram_parameters=variogram_parameters,
        nlags=nlags,
        verbose=False,
        enable_plotting=False,
        exact_values=True,
        pseudo_inv=False,
    )
    try:
        engine = (
            OrdinaryKriging(x[:, 0], x[:, 1], y, **kwargs)
            if dimension == 2
            else OrdinaryKriging3D(x[:, 0], x[:, 1], x[:, 2], y, **kwargs)
        )
        outputs, variance = engine.execute(
            "points", *[q[:, j] for j in range(dimension)], backend="vectorized"
        )
        # Independent affine constraint diagnostic using the engine's fitted variogram.
        gamma = engine.variogram_function(engine.variogram_model_parameters, cdist(x, x))
        np.fill_diagonal(gamma, 0)
        matrix = np.block([[gamma, np.ones((len(x), 1))], [np.ones((1, len(x))), np.zeros((1, 1))]])
        require(
            np.linalg.matrix_rank(matrix) == len(x) + 1,
            "singular-covariance",
            "Kriging constraint matrix is rank deficient",
        )
        right = engine.variogram_function(engine.variogram_model_parameters, cdist(x, q))
        right[cdist(x, q) == 0] = 0
        weights = solve(matrix, np.vstack([right, np.ones((1, len(q)))]), assume_a="sym")[:-1]
    except ScientificRefusal:
        raise
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
        raise ScientificRefusal(
            "kriging-engine", "Actual PyKrige fit or solve failed", details={"engine_error": str(exc)}
        ) from exc
    output = np.asarray(outputs, dtype=float)
    raw_variance = np.asarray(variance, dtype=float)
    tolerance = 1e-10 * max(float(np.var(y)), np.finfo(float).tiny)
    require(
        np.isfinite(output).all() and np.isfinite(raw_variance).all() and np.min(raw_variance) >= -tolerance,
        "kriging-variance",
        "Kriging returned nonfinite values or materially negative variance",
    )
    require(
        np.allclose(weights.sum(axis=0), 1, atol=1e-8, rtol=1e-8),
        "kriging-weights",
        "Kriging weights violate ordinary mean constraint",
    )
    return NumericalResult(
        output,
        dict(
            variance=np.maximum(raw_variance, 0),
            raw_variance=raw_variance,
            variance_roundoff_adjusted=bool(np.any(raw_variance < 0)),
            variance_tolerance=tolerance,
            engine="pykrige.ok.OrdinaryKriging" if dimension == 2 else "pykrige.ok3d.OrdinaryKriging3D",
            frame=frame,
            dimension=dimension,
            geometry_evidence=_geometry(frame, dimension),
            variogram_model=variogram_model,
            variogram_parameters=engine.variogram_model_parameters,
            weight_sums=weights.sum(axis=0),
            replicate_groups=groups,
            constraint_condition=float(np.linalg.cond(matrix)),
        ),
        source_ids,
    )
