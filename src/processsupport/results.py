"""Explicit scientific results, errors and JSON-safe serialization."""

from dataclasses import dataclass, field
from collections.abc import Mapping
import numpy as np


def json_safe(value):
    """Represent declared missing/nonfinite diagnostics as null, never JSON NaN."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    return value


class ScientificRefusal(ValueError):
    """An input or interpretation cannot support the requested calculation."""

    def __init__(self, code, message, field=None, details=None, reference=None):
        super().__init__(message)
        self.code, self.field = str(code), field
        self.details = details or {}
        self.reference = reference

    def to_dict(self):
        return json_safe(
            dict(
                status="refused",
                code=self.code,
                message=str(self),
                field=self.field,
                details=self.details,
                reference=self.reference,
            )
        )


class DependencyUnavailable(ScientificRefusal):
    """A named real engine is absent; no replacement is admitted."""


@dataclass
class NumericalResult:
    value: object
    diagnostics: dict = field(default_factory=dict)
    source_ids: tuple = ()
    status: str = "available"
    unit: str | None = None
    basis: str | None = None

    def __post_init__(self):
        self.source_ids = tuple(self.source_ids or ())

    @property
    def predictions(self):
        return self.value

    def to_dict(self):
        return json_safe(
            dict(
                value=self.value,
                diagnostics=self.diagnostics,
                source_ids=self.source_ids,
                status=self.status,
                unit=self.unit,
                basis=self.basis,
            )
        )
