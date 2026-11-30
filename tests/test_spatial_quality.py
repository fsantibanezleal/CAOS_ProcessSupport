"""Metric geometry, real engine and causal quality negative controls."""

import numpy as np
import pytest
from processsupport import ScientificRefusal
from processsupport.spatial import idw, kriging
from processsupport.quality import profile

FRAME = dict(
    kind="local-metric",
    id="authored-metre-frame",
    axis_units="m",
    trajectory_assumption="not-applicable",
    source_ids=["authored"],
)


def test_idw_exact_and_independent_midpoint():
    r = idw([[0, 0], [2, 0]], [2, 6], [[0, 0], [1, 0]], frame=FRAME, neighbors=2)
    np.testing.assert_allclose(r.value, [2, 4])
    np.testing.assert_allclose(r.diagnostics["weight_sums"], [1, 1])


def test_coincident_conflict_and_unknown_metric_refuse():
    with pytest.raises(ScientificRefusal):
        idw([[0, 0], [0, 0]], [1, 4], [[0, 0]], frame=FRAME)
    with pytest.raises(ScientificRefusal):
        idw([[0, 0], [1, 1]], [1, 4], [[0, 0]], frame={**FRAME, "axis_units": "unknown"})


def test_actual_pykrige_two_dimensions():
    x = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [0, 2.0]])
    y = 2 + x[:, 0] + x[:, 1]
    r = kriging(x, y, x[:2], frame=FRAME, variogram_parameters={"sill": 3, "range": 3, "nugget": 0})
    np.testing.assert_allclose(r.value, y[:2], atol=1e-8)
    assert r.diagnostics["engine"] == "pykrige.ok.OrdinaryKriging"
    np.testing.assert_allclose(r.diagnostics["weight_sums"], 1, atol=1e-8)
    assert np.asarray(r.diagnostics["variance"]).min() >= 0


def test_actual_pykrige_three_dimensions_and_geometry_label():
    x = np.array([[a, b, c] for a in [0, 1] for b in [0, 1] for c in [0, 1.0]])
    y = x @ np.array([1, 2, 3.0])
    frame = {**FRAME, "trajectory_assumption": "vertical-assumed"}
    r = kriging(
        x, y, x[:2], dimension=3, frame=frame, variogram_parameters={"sill": 8, "range": 3, "nugget": 0}
    )
    np.testing.assert_allclose(r.value, y[:2], atol=1e-8)
    assert r.diagnostics["engine"] == "pykrige.ok3d.OrdinaryKriging3D"
    assert r.diagnostics["geometry_evidence"] == "authored-vertical-midpoint"
    with pytest.raises(ScientificRefusal):
        kriging(x, y, x[:2], dimension=2, frame=frame)


def test_quality_training_only_bounded_fill_and_drift():
    raw = [0, 1, 0, 1, None, None, None, 8, 8, 8]
    r = profile(
        raw,
        np.arange(10),
        train_indices=[0, 1, 2, 3],
        window=3,
        missing_policy="forward-fill-bounded",
        max_fill_gap=2,
    )
    assert r.value[4] == r.value[5] == 1
    assert np.isnan(r.value[6])
    assert "causal-fill" in r.diagnostics["flags"][4]["flags"]
    assert "drift-or-regime-change" in r.diagnostics["flags"][9]["flags"]
    assert r.diagnostics["reference"]["median"] == 0.5
