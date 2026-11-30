"""Linear Gaussian observer with a Joseph covariance update and no silent clipping."""

import numpy as np
from scipy.linalg import solve
from ._validation import array, covariance, require
from .results import NumericalResult, ScientificRefusal


def kalman(
    F, H, Q, R, observations, initial_state, initial_covariance, *, nonnegative=False, dt_s=1.0, source_ids=()
):
    f, h, y = array(F, "F", 2), array(H, "H", 2), array(observations, "observations", 2)
    x = array(initial_state, "initial_state", 1).copy()
    n = len(x)
    q = y.shape[1]
    require(f.shape == (n, n) and h.shape == (q, n), "shape", "Observer matrix dimensions do not match")
    require(np.isfinite(dt_s) and dt_s > 0, "timebase", "Declare a positive discrete time step")
    p = covariance(initial_covariance, n, "initial_covariance")
    process, measurement = covariance(Q, n, "Q"), covariance(R, q, "R")
    states, covariances, innovations, ranks = [], [], [], []
    for row in y:
        prior = f @ x
        pp = f @ p @ f.T + process
        innovation = row - h @ prior
        s = h @ pp @ h.T + measurement
        rank = np.linalg.matrix_rank(s)
        ranks.append(int(rank))
        if rank == q:
            gain = solve(s, h @ pp, assume_a="sym").T
        else:
            inverse = np.linalg.pinv(s, hermitian=True)
            require(
                np.linalg.norm(innovation - s @ inverse @ innovation)
                <= 1e-10 * max(1.0, np.linalg.norm(row)),
                "deterministic-inconsistency",
                "Observation contradicts a zero-variance direction",
            )
            gain = pp @ h.T @ inverse
        x = prior + gain @ innovation
        a = np.eye(n) - gain @ h
        p = a @ pp @ a.T + gain @ measurement @ gain.T
        p = covariance(p, n, "posterior_covariance")
        states.append(x.copy())
        covariances.append(p.copy())
        innovations.append(innovation)
    result = np.asarray(states)
    details = dict(
        covariances=np.asarray(covariances),
        innovations=np.asarray(innovations),
        innovation_ranks=ranks,
        dt_s=dt_s,
        state_rounding_tolerance=1e-10,
    )
    if nonnegative and np.any(result < -1e-10):
        raise ScientificRefusal(
            "negative-state",
            "Unconstrained observer produces a negative physical state",
            reference={"name": "unconstrained-linear-observer", "states": result, "diagnostics": details},
        )
    details["rounding_negative"] = bool(np.any(result < 0))
    return NumericalResult(result, details, source_ids)
