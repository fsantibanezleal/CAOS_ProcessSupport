"""Bond reference: micrometre sizes and kWh per dry tonne work index."""

import numpy as np
from ._validation import positive, require
from .results import NumericalResult


def bond(f80, p80, work_index, *, size_unit="um", work_index_unit="kWh/t", source_ids=()):
    require(
        size_unit in {"um", "mm", "m"} and work_index_unit == "kWh/t",
        "units",
        "Bond requires known length and kWh/t work-index units",
    )
    factor = {"um": 1.0, "mm": 1000.0, "m": 1e6}[size_unit]
    f, p, wi = (
        positive(f80, "f80") * factor,
        positive(p80, "p80") * factor,
        positive(work_index, "work_index"),
    )
    require(np.all(f > p), "physical-domain", "Feed F80 must exceed product P80")
    value = 10 * wi * (1 / np.sqrt(p) - 1 / np.sqrt(f))
    return NumericalResult(
        float(value) if value.ndim == 0 else value,
        dict(
            f80_um=f,
            p80_um=p,
            work_index_kwh_t=wi,
            empirical=True,
            coefficient_convention="10 with micrometres and kWh/t; not plant calibration",
        ),
        source_ids,
        unit="kWh/t",
        basis="dry-solids",
    )
