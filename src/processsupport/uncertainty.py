"""Finite-rank residual intervals and fixed-step delayed adaptive inference."""

import math
import numpy as np
from ._validation import array, require
from .results import NumericalResult


def _interval(residuals, point, alpha):
    n = len(residuals)
    if alpha <= 0:
        return None, None, "unbounded", None
    if alpha >= 1:
        return None, None, "empty", 0
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        return None, None, "unbounded", rank
    radius = float(np.partition(residuals, rank - 1)[rank - 1])
    return float(point - radius), float(point + radius), "finite", rank


def split_conformal(calibration_residuals, predictions, *, alpha=0.10, source_ids=()):
    scores = np.abs(array(calibration_residuals, "calibration_residuals", 1))
    point = array(predictions, "predictions", 1)
    require(
        np.isfinite(alpha) and 0 < alpha < 1,
        "alpha",
        "Split-conformal alpha must lie strictly between zero and one",
    )
    result = [_interval(scores, p, alpha) for p in point]
    return NumericalResult(
        dict(
            lower=[r[0] for r in result], upper=[r[1] for r in result], interval_state=[r[2] for r in result]
        ),
        dict(
            rank=result[0][3],
            calibration_count=len(scores),
            alpha=alpha,
            exchangeability_required=True,
            conditional_safety_guarantee=False,
        ),
        source_ids,
    )


def aci(
    predictions,
    calibration_residuals,
    released_targets,
    *,
    decision_times_s,
    target_release_times_s,
    availability_status,
    forecast_ids,
    timebase,
    alpha=0.10,
    gamma=0.01,
    zero_latency=False,
    source_ids=(),
):
    require(
        timebase in {"verified-utc-seconds", "verified-relative-seconds"},
        "timebase",
        "Online ACI requires a verified timebase",
    )
    p = array(predictions, "predictions", 1)
    scores = np.abs(array(calibration_residuals, "calibration_residuals", 1))
    target = array(released_targets, "released_targets", 1, finite=False)
    decisions = array(decision_times_s, "decision_times_s", 1)
    release = array(target_release_times_s, "target_release_times_s", 1, finite=False)
    n = len(p)
    names = list(forecast_ids)
    statuses = list(availability_status)
    require(
        all(len(x) == n for x in [target, decisions, release, statuses, names]),
        "shape",
        "Forecast/release vectors must have equal lengths",
    )
    require(
        len(set(names)) == n and all(isinstance(x, str) and x for x in names),
        "identity",
        "Forecast IDs must be unique nonempty strings",
    )
    require(np.all(np.diff(decisions) > 0), "event-order", "Decision times must increase strictly")
    require(set(statuses) <= {"known", "bounded-upper", "unknown"}, "availability", "Unknown release status")
    require(
        np.isfinite(alpha) and np.isfinite(gamma) and gamma > 0,
        "alpha",
        "Finite alpha and positive fixed step are required",
    )
    known = np.array([s != "unknown" and np.isfinite(r) for s, r in zip(statuses, release)])
    require(
        np.all(release[known] >= decisions[known]),
        "event-order",
        "Target release cannot precede its forecast decision",
    )
    current = float(alpha)
    lower = []
    upper = []
    states = []
    ranks = []
    used = []
    updates = []
    consumed = set()

    def update_until(time, before_index, inclusive):
        nonlocal current
        ready = [
            j
            for j in range(before_index)
            if j not in consumed
            and known[j]
            and np.isfinite(target[j])
            and (release[j] <= time if inclusive else release[j] < time)
        ]
        for j in sorted(ready, key=lambda j: (release[j], j)):
            miss = (
                0
                if states[j] == "unbounded"
                else 1
                if states[j] == "empty"
                else int(target[j] < lower[j] or target[j] > upper[j])
            )
            prior = current
            current += gamma * (alpha - miss)
            consumed.add(j)
            updates.append(
                dict(
                    forecast_id=names[j],
                    release_time_s=float(release[j]),
                    miss=miss,
                    alpha_before=prior,
                    alpha_after=current,
                    original_interval_state=states[j],
                )
            )

    for i, decision in enumerate(decisions):
        update_until(decision, i, bool(zero_latency))
        used.append(current)
        lo, hi, state, rank = _interval(scores, p[i], current)
        lower.append(lo)
        upper.append(hi)
        states.append(state)
        ranks.append(rank)
        update_until(decision, i + 1, True)
    return NumericalResult(
        dict(lower=lower, upper=upper, interval_state=states),
        dict(
            alpha_used=used,
            final_alpha=current,
            target_alpha=alpha,
            gamma=gamma,
            ranks=ranks,
            updates=updates,
            updated_forecast_ids=[u["forecast_id"] for u in updates],
            unknown_release_ids=[names[i] for i in range(n) if not known[i]],
            same_instant_policy="earlier-forecasts-before-prediction"
            if zero_latency
            else "prediction-before-feedback",
            calibration_scores="frozen",
            conditional_safety_guarantee=False,
        ),
        source_ids,
    )
