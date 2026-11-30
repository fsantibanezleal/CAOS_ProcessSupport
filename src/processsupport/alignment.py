"""Release-aware alignment on an explicitly verified timebase."""

import numpy as np
from ._validation import array, ids, require
from .results import NumericalResult


def asof(
    observation_times,
    release_times,
    values,
    decision_times,
    *,
    max_age_s,
    timebase,
    row_ids=None,
    source_ids=(),
    availability_status=None,
    retrospective=False,
):
    require(
        timebase in {"verified-utc-seconds", "verified-relative-seconds"},
        "timebase",
        "Known UTC or relative seconds are required",
        "timebase",
    )
    t, v = array(observation_times, "observation_times", 1), array(values, "values", 1)
    decisions = array(decision_times, "decision_times", 1)
    releases = array(release_times, "release_times", 1, finite=False)
    require(len(t) == len(v) == len(releases), "shape", "Observation vectors must match")
    require(np.isfinite(max_age_s) and max_age_s >= 0, "staleness", "Maximum age must be nonnegative")
    names = ids(row_ids, len(t))
    status = (
        list(availability_status)
        if availability_status is not None
        else ["known" if np.isfinite(x) else "unknown" for x in releases]
    )
    require(
        len(status) == len(t) and set(status) <= {"known", "bounded-upper", "unknown"},
        "availability",
        "Invalid availability status",
    )
    known = np.array([s != "unknown" and np.isfinite(r) for s, r in zip(status, releases)])
    require(
        np.all(releases[known] >= t[known]),
        "availability",
        "Release cannot precede the represented observation end",
    )
    selected, chosen, exclusion = [], [], []
    for decision in decisions:
        eligible = np.flatnonzero(
            known & (t <= decision) & (releases <= decision) & (decision - t <= max_age_s)
        )
        if not len(eligible):
            selected.append(None)
            chosen.append(None)
        else:
            latest = eligible[t[eligible] == t[eligible].max()]
            require(
                np.ptp(v[latest]) == 0,
                "ambiguous-release",
                "Conflicting equally recent observations require a declared replicate policy",
            )
            index = int(latest[np.argmax(releases[latest])])
            selected.append(float(v[index]))
            chosen.append(names[index])
        exclusion.append(
            {
                "unknown": [names[i] for i in np.flatnonzero(~known)],
                "future": [
                    names[i] for i in np.flatnonzero(known & ((releases > decision) | (t > decision)))
                ],
                "stale": [names[i] for i in np.flatnonzero(known & (decision - t > max_age_s))],
            }
        )
    return NumericalResult(
        selected,
        dict(
            selected_row_ids=chosen,
            exclusions=exclusion,
            timebase=timebase,
            availability_policy="offline-only" if retrospective else "asof-known-or-upper-bound",
            retrospective=bool(retrospective),
        ),
        source_ids,
    )
