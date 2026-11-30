"""Causal missingness and drift profiling with training-frozen thresholds."""

import numpy as np
from ._validation import array, ids, require
from .results import NumericalResult


def profile(
    values,
    time_s,
    *,
    train_indices=None,
    reference=None,
    window=10,
    drift_z=3.0,
    missing_policy="preserve",
    max_fill_gap=0,
    row_ids=None,
    source_ids=(),
):
    raw, t = array(values, "values", 1, finite=False), array(time_s, "time_s", 1)
    require(
        len(raw) == len(t) and np.all(np.diff(t) > 0),
        "timebase",
        "Times must increase strictly and match values",
    )
    require(
        3 <= window <= 1000 and int(window) == window and drift_z >= 0 and max_fill_gap >= 0,
        "parameters",
        "Invalid causal window or gap bounds",
    )
    require(missing_policy in {"preserve", "forward-fill-bounded"}, "policy", "Unsupported missing policy")
    names = ids(row_ids, len(raw))
    if reference is None:
        require(
            train_indices is not None, "training-reference", "Supply training indices or a frozen reference"
        )
        ix = np.asarray(train_indices, dtype=int)
        require(
            len(ix) > 1 and (ix >= 0).all() and (ix < len(raw)).all(),
            "training-reference",
            "Invalid training rows",
        )
        ref = raw[ix]
        ref = ref[np.isfinite(ref)]
        require(len(ref) > 1, "training-reference", "At least two observed reference values are required")
        reference = {
            "median": float(np.median(ref)),
            "scale": float(np.std(ref)),
            "training_row_ids": [names[i] for i in ix],
        }
    require(
        np.isfinite(reference["median"]) and np.isfinite(reference["scale"]) and reference["scale"] >= 0,
        "training-reference",
        "Invalid frozen reference",
    )
    result = raw.copy()
    flags = []
    gap = 0
    for i, x in enumerate(raw):
        row = []
        if not np.isfinite(x):
            gap += 1
            row.append("missing")
            if (
                missing_policy == "forward-fill-bounded"
                and i > 0
                and gap <= max_fill_gap
                and np.isfinite(result[i - 1])
            ):
                result[i] = result[i - 1]
                row.append("causal-fill")
        else:
            gap = 0
        recent = raw[max(0, i - window + 1) : i + 1]
        finite = recent[np.isfinite(recent)]
        if len(finite) == window and np.ptp(finite) == 0:
            row.append("constant-window")
        if len(finite) >= 3:
            delta = abs(float(np.median(finite)) - reference["median"])
            if reference["scale"] == 0:
                if delta > 0:
                    row.append("changed-constant-reference")
            elif delta / reference["scale"] > drift_z:
                row.append("drift-or-regime-change")
        flags.append({"row_id": names[i], "flags": row})
    return NumericalResult(
        result,
        dict(
            raw=raw,
            flags=flags,
            reference=reference,
            missing_policy=missing_policy,
            max_fill_gap=max_fill_gap,
        ),
        source_ids,
    )
