"""Independent review counterexamples for overflow, restored state and evidence."""

import copy
import numpy as np
import pytest
from processsupport import ScientificRefusal
from processsupport.support import composite
from processsupport.settling import fit as settle
from processsupport.baselines import healthy_distance
from processsupport.transport import SupportTransportRegressor
from test_transport import manufactured


def test_overflowing_support_is_refused_instead_of_available_zero():
    with pytest.raises(ScientificRefusal):
        composite([1, 1], [1e308, 1e308], unit="%", basis="dry-solids", weight_basis="length")


def test_nonfinite_settling_geometry_is_refused():
    with pytest.raises(ScientificRefusal):
        settle([0, 1, 2], [1, 0.9, 0.8], initial_height_m=1, solids_fraction=0.2, area_m2=np.inf)


@pytest.mark.parametrize("invalid", [{}, {"medians": [np.nan], "scales": [1.0], "mask": [True]}])
def test_invalid_restored_healthy_reference_is_typed_refusal(invalid):
    with pytest.raises(ScientificRefusal):
        healthy_distance(invalid, [[1.0]])


@pytest.fixture(scope="module")
def fitted():
    x, y, kwargs, _ = manufactured(n=40)
    kwargs = {**kwargs, "train_indices": np.arange(30), "validation_indices": np.arange(30, 40)}
    model = SupportTransportRegressor(ridge=0, balance_weight=1, smoothness=0).fit(x, y, **kwargs)
    return model, x, y, kwargs


def test_restored_transport_cannot_erase_known_units(fitted):
    state = copy.deepcopy(fitted[0].to_dict())
    state["metadata"]["feature_units"] = ["unknown"] * 2
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor.from_dict(state)


def test_bootstrap_cannot_expand_frozen_train_into_heldout(fitted):
    model, x, y, kwargs = fitted
    with pytest.raises(ScientificRefusal, match="(?i)diagnostic"):
        model.bootstrap(
            x,
            y,
            groups=np.arange(40) // 4,
            n_bootstrap=2,
            **{**kwargs, "train_indices": np.arange(40), "validation_indices": ()},
        )


def test_small_bootstrap_is_exploratory_and_cannot_certify_identification(fitted):
    base, x, y, kwargs = fitted
    model = SupportTransportRegressor.from_dict(base.to_dict())
    result = model.bootstrap(x, y, groups=np.arange(40) // 3, n_bootstrap=2, **kwargs)
    assert result.status == "partial"
    assert model.fit_result_.diagnostics["identification"]["bootstrap_status"] != "complete"


def test_repeated_lag_grid_cannot_bypass_full_profile(fitted):
    model, x, y, kwargs = fitted
    mean = float(model.kernels_[0] @ np.arange(3))
    with pytest.raises(ScientificRefusal, match="profile"):
        model.profile_mean_lag(x, y, regime="ore-a", grid=[mean] * 13, **kwargs)


def test_postfit_diagnostics_cannot_change_frozen_balance(fitted):
    model, x, y, kwargs = fitted
    altered = {**kwargs, "balance_target": np.ones((len(x), 1))}
    with pytest.raises(ScientificRefusal, match="(?i)diagnostic"):
        model.profile_mean_lag(x, y, regime="ore-a", **altered)


def test_authored_2d_geometry_does_not_infer_observed_collar_support():
    from processsupport.spatial import idw

    frame = {
        "kind": "local-metric",
        "axis_units": "m",
        "id": "authored-grid",
        "source_ids": ["authored"],
        "trajectory_assumption": "not-applicable",
    }
    result = idw([[0, 0], [1, 1]], [1, 2], [[0.5, 0.5]], frame=frame)
    assert result.diagnostics["geometry_evidence"] == "declared-2D-metric-support"


def test_one_regime_profile_never_certifies_another_unprofiled_regime():
    x, y, kwargs, _ = manufactured(n=40)
    kwargs["regime_ids"] = np.repeat(["ore-a", "ore-b"], 20)
    model = SupportTransportRegressor(ridge=0, balance_weight=1, smoothness=0).fit(x, y, **kwargs)
    model.profile_mean_lag(x, y, regime="ore-a", **kwargs)
    identity = model.fit_result_.diagnostics["identification"]
    assert "ore-a" in identity["profile_by_regime"]
    assert "ore-b" not in identity["profile_by_regime"]
    assert identity["profile_status"] != "complete"


@pytest.mark.parametrize(
    "unit",
    [
        {"symbol": "unknown", "dimension": "mass-flow", "basis": "dry-solids"},
        {"symbol": "t/h", "dimension": None, "basis": None},
        {"symbol": "", "dimension": "mass-flow", "basis": "dry-solids"},
    ],
)
def test_structured_unknown_units_cannot_be_restored(fitted, unit):
    state = copy.deepcopy(fitted[0].to_dict())
    state["metadata"]["feature_units"] = [unit] * 2
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor.from_dict(state)


@pytest.mark.parametrize(
    "field,value",
    [
        ("feature_names", ["duplicate", "duplicate"]),
        ("output_names", ["a", "", "b"]),
    ],
)
def test_restored_quantity_names_keep_fit_identity_invariants(fitted, field, value):
    state = copy.deepcopy(fitted[0].to_dict())
    state["metadata"][field] = value
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor.from_dict(state)


def test_restored_regime_identity_cannot_be_empty(fitted):
    state = copy.deepcopy(fitted[0].to_dict())
    state["regimes"] = [""]
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor.from_dict(state)
