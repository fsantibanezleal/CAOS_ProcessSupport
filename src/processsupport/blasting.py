"""Explicit Kuznetsov-Cunningham empirical fragmentation convention."""

from ._validation import positive, require
from .results import NumericalResult


def kuznetsov(
    rock_factor, rock_volume_m3, explosive_kg, relative_strength_pct, *, size_unit="cm", source_ids=()
):
    require(size_unit in {"cm", "mm"}, "units", "Fragment-size output must be cm or mm")
    a, volume, charge, strength = [
        positive(x, n)
        for x, n in zip(
            [rock_factor, rock_volume_m3, explosive_kg, relative_strength_pct],
            ["rock_factor", "rock_volume_m3", "explosive_kg", "relative_strength_pct"],
        )
    ]
    require(
        all(value.ndim == 0 for value in [a, volume, charge, strength]),
        "shape",
        "Fragmentation reference inputs are scalar quantities",
    )
    value = a * (volume / charge) ** 0.8 * charge ** (1 / 6) * (115 / strength) ** (19 / 30)
    if size_unit == "mm":
        value = value * 10
    return NumericalResult(
        float(value),
        dict(
            powder_factor_kg_m3=float(charge / volume),
            convention="Cunningham-adapted Kuz-Ram median x50 cm=A*(V/Q)^0.8*Q^(1/6)*(115/RWS)^(19/30); RWS ANFO=100, TNT=115",
            original_kuznetsov_quantity="mean fragment size; not relabelled as a median",
            empirical=True,
            calibration="not-established",
            operational_recommendation=False,
        ),
        source_ids,
        unit=size_unit,
    )
