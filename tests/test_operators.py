"""Independent numerical and refusal oracles, using authored inputs only."""

import json

import numpy as np
import pytest

from processsupport import ScientificRefusal
from processsupport.support import composite
from processsupport.alignment import asof
from processsupport.reconciliation import reconcile
from processsupport.observer import kalman
from processsupport.energy import bond
from processsupport.blasting import kuznetsov
from processsupport.particles import fit_rosin_rammler
from processsupport.kinetics import fit_flotation, fit_leach
from processsupport.settling import fit as fit_settling
from processsupport.baselines import fit_healthy_reference, healthy_distance
from processsupport.uncertainty import split_conformal, aci


def test_support_hand_calculation_and_lineage():
    r = composite(
        [1, 3],
        [1, 3],
        unit="%",
        basis="dry-solids",
        weight_basis="mass",
        row_ids=["a", "b"],
        source_ids=["authored"],
    )
    assert r.value == 2.5
    assert r.diagnostics["contributions"] == [0.25, 2.25]
    assert r.diagnostics["row_ids"] == ["a", "b"]
    assert r.source_ids == ("authored",)
    assert json.loads(json.dumps(r.to_dict(), allow_nan=False))["value"] == 2.5


@pytest.mark.parametrize(
    "kwargs",
    [{"weights": [0, 1]}, {"value_bases": ["dry-solids", "wet-mass"]}, {"censoring": ["none", "left"]}],
)
def test_incompatible_support_refuses(kwargs):
    args = dict(values=[1, 3], weights=[1, 3], unit="%", basis="dry-solids", weight_basis="mass")
    args.update(kwargs)
    with pytest.raises(ScientificRefusal):
        composite(**args)


def test_asof_release_boundary_unknown_stale():
    r = asof(
        [0, 10, 20],
        [5, 25, None],
        [1, 2, 3],
        [4, 5, 24, 25, 40],
        max_age_s=20,
        timebase="verified-relative-seconds",
        row_ids=["a", "b", "c"],
    )
    assert r.value == [None, 1.0, None, 2.0, None]
    assert r.diagnostics["selected_row_ids"] == [None, "a", None, "b", None]
    with pytest.raises(ScientificRefusal):
        asof([0], [0], [1], [1], max_age_s=1, timebase="local-ambiguous")


def test_affine_reconciliation_independent_solution():
    y = np.array([10.0, 4.0, 5.0])
    r = reconcile(y, np.eye(3), [[1, -1, -1]], [0])
    np.testing.assert_allclose(r.value, [29 / 3, 13 / 3, 16 / 3], atol=1e-10)
    assert abs(r.value[0] - r.value[1] - r.value[2]) < 1e-10
    np.testing.assert_allclose(r.diagnostics["raw_closure"], [1])


def test_reconcile_infeasible_and_singular_refuse():
    with pytest.raises(ScientificRefusal):
        reconcile([1, 1], [[1, 0], [0, 0]], [[1, -1]], [0])
    with pytest.raises(ScientificRefusal):
        reconcile([1, 1], np.eye(2), [[1, 1]], [-1], nonnegative=True)


def test_covariance_weighted_independent_oracle():
    result = reconcile([10, 4, 5], np.diag([1, 4, 9]), [[1, -1, -1]], [0])
    np.testing.assert_allclose(result.value, [10 - 1 / 14, 4 + 4 / 14, 5 + 9 / 14], atol=1e-12)


def test_joseph_observer_analytic_update_and_negative_refusal():
    r = kalman([[1]], [[1]], [[0]], [[1]], [[2], [2]], [0], [[1]])
    np.testing.assert_allclose(r.value[:, 0], [1, 4 / 3], atol=1e-12)
    np.testing.assert_allclose(np.asarray(r.diagnostics["covariances"])[:, 0, 0], [0.5, 1 / 3], atol=1e-12)
    with pytest.raises(ScientificRefusal) as err:
        kalman([[1]], [[1]], [[0]], [[1]], [[-4]], [0], [[1]], nonnegative=True)
    assert err.value.code == "negative-state"
    np.testing.assert_allclose(err.value.reference["states"], [[-2]])


def test_zero_noise_observer_and_inconsistent_deterministic_measurement():
    result = kalman([[1]], [[1]], [[0]], [[0]], [[2], [2], [2]], [2], [[0]])
    np.testing.assert_array_equal(result.value, [[2], [2], [2]])
    np.testing.assert_array_equal(result.diagnostics["covariances"], np.zeros((3, 1, 1)))
    with pytest.raises(ScientificRefusal) as error:
        kalman([[1]], [[1]], [[0]], [[0]], [[3]], [2], [[0]])
    assert error.value.code == "deterministic-inconsistency"


def test_bond_units_and_exact_reference():
    expected = 100 * (1 / 10 - 1 / 20)
    assert bond(400, 100, 10).value == pytest.approx(expected)
    assert bond(0.4, 0.1, 10, size_unit="mm").value == pytest.approx(expected)
    with pytest.raises(ScientificRefusal):
        bond(100, 400, 10)


def test_kuznetsov_coefficient_and_sensitivity():
    x = kuznetsov(8, 1000, 100, 115).value
    assert x == pytest.approx(8 * 10**0.8 * 100 ** (1 / 6))
    assert kuznetsov(8, 1000, 100, 115, size_unit="mm").value == pytest.approx(10 * x)
    assert kuznetsov(8, 1000, 200, 115).value < x


def test_particle_quantile_manufactured_oracle():
    s = np.array([10, 20, 40, 80, 120.0])
    f = 1 - np.exp(-((s / 50) ** 1.5))
    r = fit_rosin_rammler(s, f)
    assert r.diagnostics["parameters"]["scale"] == pytest.approx(50, rel=1e-6)
    assert r.diagnostics["parameters"]["shape"] == pytest.approx(1.5, rel=1e-6)
    with pytest.raises(ScientificRefusal):
        fit_rosin_rammler(s, f[::-1])


@pytest.mark.parametrize("family", ["first-order", "rectangular-rate"])
def test_flotation_actual_fit_and_bootstrap(family):
    t = np.arange(1, 9, dtype=float)
    k = 0.4
    y = 0.8 * (1 - np.exp(-k * t)) if family == "first-order" else 0.8 * (1 - (1 - np.exp(-k * t)) / (k * t))
    r = fit_flotation(t, y, family=family, bootstrap_samples=5)
    assert r.diagnostics["parameters"]["rate"] == pytest.approx(k, rel=1e-5)
    assert r.diagnostics["parameters"]["asymptote"] == pytest.approx(0.8, rel=1e-5)
    assert r.diagnostics["bootstrap"]["requested"] == 5


@pytest.mark.parametrize(
    "family,transform",
    [
        ("reaction-control", lambda x: 1 - (1 - x) ** (1 / 3)),
        ("diffusion-control", lambda x: 1 - 3 * (1 - x) ** (2 / 3) + 2 * (1 - x)),
    ],
)
def test_leach_independent_inverse_oracle(family, transform):
    x = np.linspace(0.1, 0.8, 9)
    t = transform(x) / 0.02
    r = fit_leach(t, x, family=family)
    assert r.diagnostics["parameters"]["rate"] == pytest.approx(0.02, rel=1e-6)
    np.testing.assert_allclose(r.value, x, atol=1e-7)


def test_settling_conservation_and_compression_refusal():
    t = np.arange(6.0)
    r = fit_settling(t, 1 - 0.05 * t, initial_height_m=1, solids_fraction=0.2)
    assert r.diagnostics["parameters"]["rate"] == pytest.approx(0.05)
    np.testing.assert_allclose(r.diagnostics["solids_volume_m3"], 0.2)
    np.testing.assert_allclose(
        r.diagnostics["suspension_water_m3"] + r.diagnostics["clarified_water_m3"], 0.8
    )
    with pytest.raises(ScientificRefusal):
        fit_settling(t, 1 - 0.05 * t, initial_height_m=1, solids_fraction=0.2, regime="compressive")


def test_healthy_distance_unit_equivariance_constant_mask():
    x = np.array([[1, 4, 0], [2, 4, 2], [3, 4, 4], [4, 4, 6], [5, 4, 8.0]])
    ref = fit_healthy_reference(x)
    assert ref["mask"] == [True, False, True]
    a = healthy_distance(ref, [[3, 4, 5]]).value
    scale = np.array([100, 1, 0.01])
    b = healthy_distance(fit_healthy_reference(x * scale), np.array([[3, 4, 5]]) * scale).value
    np.testing.assert_allclose(a, b, atol=1e-12)
    with pytest.raises(ScientificRefusal):
        fit_healthy_reference(np.ones((5, 3)))


def test_conformal_exact_rank_and_unsupported_rank():
    r = split_conformal(np.arange(1, 10.0), [20], alpha=0.1)
    assert r.value["lower"] == [11.0]
    assert r.value["upper"] == [29.0]
    u = split_conformal([1], [5], alpha=0.1)
    assert u.value["interval_state"] == ["unbounded"]
    assert u.value["lower"] == [None]
    json.dumps(u.to_dict(), allow_nan=False)


def test_delayed_aci_uses_original_interval_once():
    r = aci(
        [0, 0, 0, 0],
        np.ones(20),
        [4, 0, 0, 0],
        decision_times_s=[0, 1, 2, 3],
        target_release_times_s=[2, None, None, None],
        availability_status=["known", "unknown", "unknown", "unknown"],
        forecast_ids=["a", "b", "c", "d"],
        timebase="verified-relative-seconds",
        alpha=0.1,
        gamma=0.2,
    )
    assert r.diagnostics["updated_forecast_ids"] == ["a"]
    assert r.diagnostics["alpha_used"] == pytest.approx([0.1, 0.1, 0.1, -0.08])
    assert r.value["interval_state"][-1] == "unbounded"
    assert r.diagnostics["updates"][0]["miss"] == 1


def test_aci_empty_and_future_unknown_refusal():
    r = aci(
        [0],
        np.ones(10),
        [0],
        decision_times_s=[0],
        target_release_times_s=[10],
        availability_status=["known"],
        forecast_ids=["a"],
        timebase="verified-relative-seconds",
        alpha=1.1,
    )
    assert r.value["interval_state"] == ["empty"]
    with pytest.raises(ScientificRefusal):
        aci(
            [0],
            [1],
            [0],
            decision_times_s=[0],
            target_release_times_s=[None],
            availability_status=["unknown"],
            forecast_ids=["a"],
            timebase="unknown",
        )
