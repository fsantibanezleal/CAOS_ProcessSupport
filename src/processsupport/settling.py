"""Reduced batch interface fits with explicit closed-column inventory."""

import numpy as np
from scipy.optimize import least_squares
from ._validation import array, require
from .results import NumericalResult, ScientificRefusal


def fit(
    times,
    heights,
    *,
    initial_height_m,
    solids_fraction,
    family="constant-velocity",
    regime="hindered",
    area_m2=1.0,
    max_nfev=2000,
    source_ids=(),
):
    require(
        regime in {"hindered", "dilute"},
        "compressive-regime",
        "The reduced interface law does not model compression",
        "regime",
    )
    require(
        family in {"constant-velocity", "exponential-interface"}, "family", "Unsupported interface family"
    )
    t, h = array(times, "times", 1), array(heights, "heights", 1)
    require(
        t.shape == h.shape and len(t) >= 3 and np.all(t >= 0) and np.all(np.diff(t) > 0),
        "sampling",
        "At least three increasing nonnegative times are required",
    )
    require(
        np.isfinite([initial_height_m, area_m2, solids_fraction]).all()
        and initial_height_m > 0
        and area_m2 > 0
        and 0 < solids_fraction <= 0.7
        and np.isfinite(initial_height_m * area_m2),
        "physical-domain",
        "Positive column and declared solids fraction are required",
    )
    floor = initial_height_m * solids_fraction
    require(
        np.all((h >= floor) & (h <= initial_height_m)),
        "inventory",
        "Interface violates the declared closed-column solids/water inventory",
    )
    require(t.max() > 0 and 1 <= max_nfev <= 2000, "budget", "Invalid time range or fit budget")
    upper = (
        (initial_height_m - floor) / t.max()
        if family == "constant-velocity"
        else -np.log(solids_fraction) / t.max()
    )

    def curve(rate):
        return (
            initial_height_m - rate * t
            if family == "constant-velocity"
            else initial_height_m * np.exp(-rate * t)
        )

    opt = least_squares(
        lambda v: curve(v[0]) - h,
        [upper / 2],
        bounds=(0, upper),
        max_nfev=max_nfev,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    if not opt.success:
        raise ScientificRefusal("nonconvergence", "Settling fit did not converge")
    fitted = curve(opt.x[0])
    solids = initial_height_m * area_m2 * solids_fraction
    suspended_water = fitted * area_m2 - solids
    clarified = (initial_height_m - fitted) * area_m2
    return NumericalResult(
        fitted,
        dict(
            parameters={"rate": float(opt.x[0])},
            rate_unit="m/s" if family == "constant-velocity" else "1/s",
            family=family,
            regime=regime,
            solids_volume_m3=np.full(len(t), solids),
            suspension_water_m3=suspended_water,
            clarified_water_m3=clarified,
            initial_water_m3=initial_height_m * area_m2 - solids,
            initial_solids_volume_fraction=solids_fraction,
            solids_fraction_basis="volume",
            assumptions=["closed-column", "constant-solids-volume", "no-compression"],
            residuals=fitted - h,
        ),
        source_ids,
        unit="m",
    )
