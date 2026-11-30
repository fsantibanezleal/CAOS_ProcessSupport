"""Constrained Rosin-Rammler cumulative particle-size fit."""

import numpy as np
from scipy.optimize import least_squares
from ._validation import array, positive, require
from .results import NumericalResult, ScientificRefusal


def fit_rosin_rammler(sizes, cumulative_fraction, *, size_unit="um", max_nfev=2000, source_ids=()):
    x, y = positive(sizes, "sizes"), array(cumulative_fraction, "cumulative_fraction", 1)
    require(
        x.ndim == 1 and x.shape == y.shape and len(x) >= 3,
        "shape",
        "At least three size/fraction pairs are required",
    )
    require(size_unit in {"um", "mm", "m"}, "units", "Declare a length unit")
    require(
        np.all(np.diff(x) > 0) and np.all(np.diff(y) >= 0) and np.all((y >= 0) & (y <= 1)),
        "cumulative-domain",
        "Sizes must increase and cumulative fractions must not decrease",
    )
    require(
        np.ptp(y) > 0 and np.sum((y > 0) & (y < 1)) >= 2,
        "identification",
        "Insufficient uncensored particle-size information",
    )
    require(1 <= max_nfev <= 2000, "budget", "Fit budget cannot exceed 2000 evaluations")

    def curve(params):
        scale, shape = np.exp(params)
        power = np.exp(np.clip(shape * np.log(x / scale), -700, 700))
        return -np.expm1(-power)

    bounds = ([np.log(x.min() * 1e-6), np.log(1e-6)], [np.log(x.max() * 1e6), np.log(100)])
    opt = least_squares(
        lambda p: curve(p) - y,
        [np.log(np.median(x)), 0],
        bounds=bounds,
        max_nfev=max_nfev,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    if not opt.success:
        raise ScientificRefusal(
            "nonconvergence", "Particle-size fit did not converge", details={"solver": opt.message}
        )
    rank = np.linalg.matrix_rank(opt.jac)
    require(rank == 2, "identification", "Particle-size parameters are rank deficient")
    scale, shape = np.exp(opt.x)
    return NumericalResult(
        curve(opt.x),
        dict(
            parameters={"scale": float(scale), "shape": float(shape)},
            residuals=curve(opt.x) - y,
            rank=int(rank),
            condition=float(np.linalg.cond(opt.jac)),
            parameterization="positive log scale and log shape",
            nfev=int(opt.nfev),
            bounds={"scale": [float(x.min() * 1e-6), float(x.max() * 1e6)], "shape": [1e-6, 100.0]},
            p80=float(scale * (-np.log(0.2)) ** (1 / shape)),
        ),
        source_ids,
        unit="fraction",
    )
