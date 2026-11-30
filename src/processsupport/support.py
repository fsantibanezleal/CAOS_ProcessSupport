"""Positive declared-support compositing; no inferred wet/dry conversion."""

import numpy as np
from ._validation import array, ids, require
from .results import NumericalResult


def composite(
    values,
    weights,
    *,
    unit,
    basis,
    weight_basis,
    missing_policy="reject",
    row_ids=None,
    source_ids=(),
    value_bases=None,
    censoring=None,
):
    v, w = array(values, "values", 1, finite=False), array(weights, "weights", 1)
    require(
        v.shape == w.shape and (w > 0).all(),
        "support",
        "Equal-length positive support weights are required",
        "weights",
    )
    require(
        bool(unit) and basis in {"dry-solids", "wet-mass", "slurry-volume", "metal-mass"},
        "unit-basis",
        "Declare a supported unit and physical basis",
        "basis",
    )
    require(
        weight_basis in {"mass", "length", "duration"},
        "support",
        "Declare mass, length or duration support",
        "weight_basis",
    )
    require(missing_policy in {"reject", "observed-only"}, "policy", "Unknown missing-data policy")
    names = ids(row_ids, len(v))
    if value_bases is not None:
        require(
            len(value_bases) == len(v) and all(b == basis for b in value_bases),
            "unit-basis",
            "Physical bases cannot be mixed",
            "value_bases",
        )
    if censoring is not None:
        require(
            len(censoring) == len(v) and all(c == "none" for c in censoring),
            "censoring",
            "A censored assay is not a point value",
            "censoring",
        )
    observed = np.isfinite(v)
    require(
        observed.all() or missing_policy == "observed-only",
        "missing",
        "Missing values require the explicit observed-only policy",
        "values",
    )
    require(observed.any(), "missing", "No observed value remains", "values")
    with np.errstate(over="ignore", invalid="ignore"):
        effective = w[observed].sum()
        total = w.sum()
    require(
        np.isfinite(effective) and np.isfinite(total),
        "support-overflow",
        "Declared total support exceeds finite numerical representation",
    )
    contributions = np.zeros(len(v))
    contributions[observed] = (w[observed] / effective) * v[observed]
    value = contributions.sum()
    require(np.isfinite(value), "support-overflow", "Weighted result is not finitely representable")
    return NumericalResult(
        float(value),
        dict(
            contributions=contributions.tolist(),
            normalized_weights=np.where(observed, w / effective, 0).tolist(),
            effective_weight=float(effective),
            retained_fraction=float(effective / total),
            row_ids=names,
            excluded_row_ids=[names[i] for i in np.flatnonzero(~observed)],
            weight_basis=weight_basis,
            missing_policy=missing_policy,
        ),
        source_ids,
        unit=unit,
        basis=basis,
    )
