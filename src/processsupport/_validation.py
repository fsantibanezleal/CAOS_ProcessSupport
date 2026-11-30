"""Common shape, finite, identity and covariance invariants."""

import numpy as np
from .results import ScientificRefusal


def require(condition, code, message, field=None, **details):
    if not condition:
        raise ScientificRefusal(code, message, field, details)


def array(value, name, ndim=None, finite=True):
    try:
        a = np.asarray(value, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ScientificRefusal("numeric-type", "Expected a numeric array", name) from exc
    require(a.size > 0, "empty", "Empty arrays have no scientific support", name)
    if ndim is not None:
        require(a.ndim == ndim, "shape", f"Expected {ndim} dimensions", name, actual=list(a.shape))
    if finite:
        require(
            np.isfinite(a).all(),
            "nonfinite",
            "Nonfinite values require an explicit missing-data policy",
            name,
        )
    return a


def ids(row_ids, n):
    names = list(row_ids) if row_ids is not None else [str(i) for i in range(n)]
    require(
        len(names) == n and all(isinstance(name, str) and name for name in names) and len(set(names)) == n,
        "identity",
        "Row IDs must be unique and match rows",
        "row_ids",
    )
    return names


def covariance(value, n, name, positive=False):
    a = array(value, name, 2)
    require(a.shape == (n, n), "shape", "Covariance shape does not match state", name)
    scale = max(float(np.max(np.abs(a))), np.finfo(float).tiny)
    require(
        np.allclose(a, a.T, atol=1e-12 * scale, rtol=1e-12),
        "covariance",
        "Covariance must be symmetric",
        name,
    )
    eigen = np.linalg.eigvalsh(a)
    require(
        eigen.min() > 0 if positive else eigen.min() >= -1e-12 * scale,
        "covariance",
        "Covariance must be positive definite" if positive else "Covariance must be positive semidefinite",
        name,
    )
    return (a + a.T) / 2


def positive(value, name):
    a = array(value, name)
    require((a > 0).all(), "physical-domain", "Expected strictly positive physical values", name)
    return a
