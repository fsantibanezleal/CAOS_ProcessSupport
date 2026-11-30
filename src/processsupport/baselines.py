"""Transparent release-aware and training-frozen reference predictors."""

import numpy as np
from .alignment import asof
from ._validation import array, require
from .results import NumericalResult


def persistence(
    observation_times,
    release_times,
    values,
    decision_times,
    *,
    max_age_s,
    timebase,
    row_ids=None,
    source_ids=(),
):
    result = asof(
        observation_times,
        release_times,
        values,
        decision_times,
        max_age_s=max_age_s,
        timebase=timebase,
        row_ids=row_ids,
        source_ids=source_ids,
    )
    result.diagnostics["method"] = "released-predecessor-persistence"
    return result


def fit_healthy_reference(train_features, *, feature_names=None, feature_units=None, source_ids=()):
    x = array(train_features, "train_features", 2, finite=False)
    require(
        len(x) >= 2 and not np.isinf(x).any(),
        "training-reference",
        "At least two finite-or-missing training rows are required",
    )
    observed = np.sum(np.isfinite(x), axis=0)
    medians = np.array(
        [np.median(x[np.isfinite(x[:, i]), i]) if observed[i] else 0 for i in range(x.shape[1])]
    )
    filled = np.where(np.isfinite(x), x, medians)
    q = np.quantile(filled, [0.25, 0.75], axis=0)
    scales = (q[1] - q[0]) / 1.349
    require(
        np.isfinite(medians).all() and np.isfinite(scales).all(),
        "reference-scale",
        "Healthy-reference transforms must be finitely representable",
    )
    mask = (observed > 1) & (scales > 0) & (np.ptp(filled, axis=0) > 0)
    require(mask.any(), "constant-reference", "No informative healthy-reference feature remains")
    names = list(feature_names) if feature_names is not None else [f"feature-{i}" for i in range(x.shape[1])]
    units = list(feature_units) if feature_units is not None else ["unspecified"] * x.shape[1]
    require(
        len(names) == len(units) == x.shape[1] and len(set(names)) == len(names),
        "feature-order",
        "Feature metadata must match columns",
    )
    return dict(
        schema_version="1.0.0",
        medians=medians.tolist(),
        scales=scales.tolist(),
        mask=mask.tolist(),
        observed_counts=observed.tolist(),
        feature_names=names,
        feature_units=units,
        source_ids=list(source_ids),
    )


def healthy_distance(reference, query_features, *, clip=5.0, source_ids=()):
    x = array(query_features, "query_features", 2, finite=False)
    require(
        isinstance(reference, dict) and {"medians", "scales", "mask"} <= set(reference),
        "reference-state",
        "Healthy reference is missing its frozen numerical transforms",
    )
    require(
        isinstance(reference["mask"], list) and all(isinstance(v, bool) for v in reference["mask"]),
        "reference-state",
        "Restored reference mask must contain actual booleans",
    )
    med, scale = (
        array(reference["medians"], "reference.medians", 1),
        array(reference["scales"], "reference.scales", 1),
    )
    mask = np.asarray(reference["mask"], dtype=bool)
    require(
        x.shape[1] == len(med) == len(scale) == len(mask) and mask.any(),
        "feature-order",
        "Reference and query columns do not match",
    )
    require(
        clip > 0 and np.isfinite(clip) and np.all(scale[mask] > 0) and np.all(scale >= 0),
        "reference-scale",
        "Healthy-reference scales and clip must be positive",
    )
    require(not np.isinf(x).any(), "nonfinite", "Infinite query features are invalid")
    imputed = ~np.isfinite(x)
    filled = np.where(imputed, med, x)
    z = (filled[:, mask] - med[mask]) / scale[mask]
    score = np.mean(np.minimum(np.abs(z), clip) ** 2, axis=1)
    changed = np.any(filled[:, ~mask] != med[~mask], axis=1) if (~mask).any() else np.zeros(len(x), bool)
    return NumericalResult(
        score,
        dict(
            feature_mask=mask,
            changed_dropped_feature=changed,
            imputed_cells=imputed,
            clip=clip,
            reference=reference,
            score="mean-clipped-squared-robust-standardized-distance",
        ),
        source_ids,
        unit="dimensionless",
    )
