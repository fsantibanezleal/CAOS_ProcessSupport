"""Independent linear recovery, derivative, unit and negative-control tests."""

import json
import numpy as np
import pytest

from processsupport import ScientificRefusal
from processsupport.transport import SupportTransportRegressor, _objective_gradient, _starts


def manufactured(n=100, lags=3, seed=301):
    rng = np.random.default_rng(seed)
    series = rng.normal(size=(n + lags - 1, 2))
    history = np.stack([series[lags - 1 - lag : lags - 1 - lag + n] for lag in range(lags)], axis=1)
    weights = np.array([0.6, 0.3, 0.1]) if lags == 3 else np.ones(lags) / lags
    u = np.einsum("l,nlp->np", weights, history)
    theta = np.array([[100, 30, 70], [10, 3, 7], [3, 1, 2.0]])
    y = np.column_stack([np.ones(n), u]) @ theta
    return (
        history,
        y,
        dict(
            feature_units=["index", "t/h"],
            output_units=["t/h", "t/h", "t/h"],
            support=np.eye(n),
            observation_sigma=np.ones_like(y),
            regime_ids=np.repeat("ore-a", n),
            train_indices=np.arange(n),
            balance_matrix=np.array([[1.0, -1, -1]]),
            balance_target=np.zeros((n, 1)),
            balance_sigma=np.full((n, 1), 5.0),
        ),
        weights,
    )


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(14, 3, 2))
    theta = rng.normal(size=(3, 3))
    h = np.zeros((7, 14))
    for j in range(7):
        h[j, 2 * j : 2 * j + 2] = 0.5
    y = rng.normal(size=(7, 3))
    sigma = rng.uniform(0.5, 2, size=y.shape)
    r = np.arange(14) % 2
    w = np.array([[0.2, 0.3, 0.5], [0.4, 0.25, 0.35]])
    b = np.array([[1.0, -1, -1]])
    d = np.zeros((14, 1))
    sb = np.ones((14, 1))
    value, gradient = _objective_gradient(
        w, theta, x, h, y, sigma, r, b, d, sb, ridge=0.1, balance_weight=0.4, smoothness=0.07
    )

    def independent_objective(weights):
        u = np.sum(x * weights[r, :, None], axis=1)
        z = np.column_stack([np.ones(len(x)), u]) @ theta
        return (
            np.mean(((h @ z - y) / sigma) ** 2)
            + 0.1 * np.sum(theta[1:] ** 2)
            + 0.4 * np.mean(((z @ b.T - d) / sb) ** 2)
            + 0.07 * np.sum(np.diff(weights, axis=1) ** 2)
        )

    assert value == pytest.approx(independent_objective(w), abs=1e-12)
    for regime in range(2):
        for lag in range(2):
            delta = np.zeros_like(w)
            delta[regime, lag] = 1e-6
            delta[regime, -1] = -1e-6
            finite = (independent_objective(w + delta) - independent_objective(w - delta)) / (2e-6)
            assert gradient[regime, lag] - gradient[regime, -1] == pytest.approx(finite, abs=1e-5, rel=1e-4)


def test_short_history_starts():
    for lag in [1, 2, 3, 13]:
        starts = _starts(lag, 2, 11)
        assert len(starts) == 8
        for w in starts:
            assert w.shape == (2, lag)
            assert (w >= 0).all()
            np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-12)


def test_manufactured_recovery():
    x, y, kwargs, truth = manufactured()
    model = SupportTransportRegressor(ridge=0, balance_weight=1, smoothness=0).fit(x, y, **kwargs)
    np.testing.assert_allclose(model.kernels_[0], truth, atol=2e-5)
    np.testing.assert_allclose(
        model.predict(x, support=kwargs["support"], regime_ids=kwargs["regime_ids"]).value, y, atol=1e-4
    )
    assert model.fit_result_.diagnostics["identification"]["identified"]


def test_simplex_and_monotone_blocks():
    x, y, kwargs, _ = manufactured(n=70)
    model = SupportTransportRegressor(ridge=0.01, balance_weight=1, smoothness=0.01).fit(x, y, **kwargs)
    np.testing.assert_allclose(model.kernels_.sum(axis=1), 1, atol=1e-9)
    assert model.kernels_.min() >= -1e-10
    for run in model.fit_result_.diagnostics["starts"]:
        objectives = np.array([row["objective"] for row in run["trace"]])
        assert np.all(np.diff(objectives) <= 1e-9 * np.maximum(1, np.abs(objectives[:-1])))


def test_unknown_support_refuses():
    x, y, kwargs, _ = manufactured()
    with pytest.raises(ScientificRefusal) as error:
        SupportTransportRegressor().fit(x, y, **{**kwargs, "support": None})
    assert error.value.code == "unknown-support"


def test_weak_identification_refuses():
    x, y, kwargs, _ = manufactured()
    x[:] = x[:, :1, :]
    model = SupportTransportRegressor(ridge=0, balance_weight=0, smoothness=0.1).fit(x, y, **kwargs)
    assert not model.fit_result_.diagnostics["identification"]["identified"]
    with pytest.raises(ScientificRefusal):
        model.predict(x, support=kwargs["support"], regime_ids=kwargs["regime_ids"], require_identified=True)
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor().fit(np.ones_like(x), y, **kwargs)


def test_nonconvergence_not_hidden():
    x, y, kwargs, _ = manufactured()
    with pytest.raises(ScientificRefusal) as error:
        SupportTransportRegressor(max_iter=1).fit(x, y, **kwargs)
    assert error.value.code == "nonconvergence"


def test_serialization_and_test_truth_never_enters_fit():
    x, y, kwargs, _ = manufactured(n=100)
    kwargs.update(
        train_indices=np.arange(70),
        validation_indices=np.arange(70, 100),
        feature_names=["hardness", "feed"],
        feature_units=["index", "t/h"],
        output_names=["feed", "concentrate", "tailings"],
        output_units=["t/h"] * 3,
        observation_ids=[f"source-{j}" for j in range(100)],
        source_ids=["authored-oracle"],
    )
    a = SupportTransportRegressor(ridge=0, smoothness=0).fit(x, y, **kwargs)
    changed = y.copy()
    changed[70:] += 1e6
    b = SupportTransportRegressor(ridge=0, smoothness=0).fit(x, changed, **kwargs)
    np.testing.assert_array_equal(a.theta_, b.theta_)
    np.testing.assert_array_equal(a.kernels_, b.kernels_)
    state = json.loads(json.dumps(a.to_dict(), allow_nan=False))
    restored = SupportTransportRegressor.from_dict(state)
    pa = a.predict(x, support=kwargs["support"][70:], regime_ids=kwargs["regime_ids"]).value
    pb = restored.predict(x, support=kwargs["support"][70:], regime_ids=kwargs["regime_ids"]).value
    np.testing.assert_array_equal(pa, pb)
    assert state["metadata"]["training_observation_ids"] == [f"source-{j}" for j in range(70)]
    with pytest.raises(ScientificRefusal):
        restored.predict(x, support=kwargs["support"], regime_ids=np.repeat("unseen-ore", len(x)))


def test_physical_output_offset_and_unit_conversion():
    x, y, kwargs, _ = manufactured(n=70)
    a = SupportTransportRegressor(ridge=0, smoothness=0).fit(x, y, **kwargs)
    offset = np.array([10.0, 0, 0])
    converted = (y + offset) * 1000
    k2 = {
        **kwargs,
        "observation_sigma": kwargs["observation_sigma"] * 1000,
        "balance_target": np.full_like(kwargs["balance_target"], 10000),
        "balance_sigma": kwargs["balance_sigma"] * 1000,
    }
    b = SupportTransportRegressor(ridge=0, smoothness=0).fit(x, converted, **k2)
    np.testing.assert_allclose(a.kernels_, b.kernels_, atol=2e-5)
    np.testing.assert_allclose(
        b.predict(x, support=kwargs["support"], regime_ids=kwargs["regime_ids"]).value,
        (a.predict(x, support=kwargs["support"], regime_ids=kwargs["regime_ids"]).value + offset) * 1000,
        atol=0.02,
    )


def test_overlap_and_future_availability_refuse():
    x, y, kwargs, _ = manufactured(n=40)
    h = kwargs["support"].copy()
    h[1] = h[0]
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor().fit(
            x, y, **{**kwargs, "support": h, "train_indices": [0], "validation_indices": [1]}
        )
    availability = dict(
        timebase="verified-relative-seconds",
        history_release_times_s=np.arange(40) + 1,
        decision_times_s=np.arange(40),
    )
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor().fit(x, y, **{**kwargs, "availability": availability})


def test_real_interval_support_and_input_units():
    x, grid, kwargs, truth = manufactured(n=90)
    h = np.zeros((30, 90))
    for row in range(30):
        h[row, 3 * row : 3 * row + 3] = [1 / 6, 2 / 6, 3 / 6]
    y = h @ grid
    k = {**kwargs, "support": h, "observation_sigma": np.ones_like(y), "train_indices": np.arange(30)}
    model = SupportTransportRegressor(ridge=0, smoothness=0).fit(x, y, **k)
    np.testing.assert_allclose(model.kernels_[0], truth, atol=2e-5)
    np.testing.assert_allclose(model.predict(x, support=h, regime_ids=k["regime_ids"]).value, y, atol=1e-4)
    changed = x * np.array([1000.0, 0.01])
    other = SupportTransportRegressor(ridge=0, smoothness=0).fit(changed, y, **k)
    np.testing.assert_allclose(model.kernels_, other.kernels_, atol=1e-8)


def test_full_200_block_bootstrap_is_real_and_single_lag_not_recovered():
    x, y, kwargs, _ = manufactured(n=24, lags=1)
    model = SupportTransportRegressor(ridge=0, smoothness=0).fit(x, y, **kwargs)
    result = model.bootstrap(x, y, groups=np.repeat(np.arange(6), 4), n_bootstrap=200, **kwargs)
    assert result.diagnostics["requested"] == result.diagnostics["successful"] == 200
    assert len(set(result.diagnostics["draw_sha256"])) > 190
    assert np.max(result.value["prediction_std"]) < 1e-8
    assert not model.fit_result_.diagnostics["identification"]["identified"]
    json.dumps(result.to_dict(), allow_nan=False)


def test_thirteen_point_profile_and_pending_identification():
    x, y, kwargs, _ = manufactured(n=60)
    model = SupportTransportRegressor(ridge=0.01, smoothness=0.01).fit(x, y, **kwargs)
    with pytest.raises(ScientificRefusal):
        model.predict(x, support=kwargs["support"], regime_ids=kwargs["regime_ids"], require_identified=True)
    profile = model.profile_mean_lag(x, y, regime="ore-a", **kwargs)
    assert len(profile.value) == 13
    assert profile.value[0]["mean_lag_bins"] == 0
    assert profile.value[-1]["mean_lag_bins"] == 2
    assert all(row["status"] in {"converged", "refused"} for row in profile.value)
    assert sum(row["status"] == "converged" for row in profile.value) >= 10


def test_nonlinear_response_failure_is_retained():
    x, _, kwargs, truth = manufactured(n=100)
    u = np.einsum("l,nlp->np", truth, x)
    y = np.column_stack([100 + 10 * u[:, 0] ** 2, 30 + 3 * u[:, 0] ** 2, 70 + 7 * u[:, 0] ** 2])
    model = SupportTransportRegressor(ridge=0.1, smoothness=0.1).fit(x, y, **kwargs)
    prediction = model.predict(x, support=kwargs["support"], regime_ids=kwargs["regime_ids"])
    assert np.sqrt(np.mean((prediction.value - y) ** 2)) > 1
    assert not prediction.diagnostics["recovered_plant_transport_claim"]


def test_overlimit_and_malformed_state_are_typed_refusals():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(600, 1, 32))
    with pytest.raises(ScientificRefusal) as error:
        SupportTransportRegressor(balance_weight=0).fit(
            x,
            np.zeros((600, 32)),
            support=np.eye(600),
            observation_sigma=np.ones((600, 32)),
            regime_ids=np.repeat("a", 600),
            train_indices=np.arange(600),
            feature_units=["dimensionless"] * 32,
            output_units=["dimensionless"] * 32,
        )
    assert error.value.code == "overlimit"
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor.from_dict({"schema_version": "1.0.0"})
    x, y, kwargs, _ = manufactured(n=24, lags=1)
    state = SupportTransportRegressor(ridge=0, smoothness=0).fit(x, y, **kwargs).to_dict()
    state["metadata"]["feature_units"] = ["incorrect-axis-count"]
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor.from_dict(state)


def test_missing_physical_units_refuse():
    x, y, kwargs, _ = manufactured(n=24, lags=1)
    with pytest.raises(ScientificRefusal) as error:
        SupportTransportRegressor().fit(x, y, **{**kwargs, "feature_units": None})
    assert error.value.code == "missing-units"
    with pytest.raises(ScientificRefusal):
        SupportTransportRegressor().fit(x, y, **{**kwargs, "output_units": ["unknown"] * 3})
