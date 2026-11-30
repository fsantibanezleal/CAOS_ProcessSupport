"""Constrained joint support/transport response estimation.

The response is linear in transported inputs. Alternation is biconvex, not a
global-optimum certificate. Prediction and physical identification are separate.
"""

from dataclasses import dataclass
from copy import deepcopy
import hashlib
import json
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import minimize

from ._validation import array, ids, require
from .results import NumericalResult, ScientificRefusal, json_safe


def _digest(value):
    return hashlib.sha256(
        json.dumps(json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _starts(lags, regimes, seed):
    """Eight feasible starts, deduplicating short-history deterministic starts."""
    rng = np.random.default_rng(seed)
    base = [np.ones(lags) / lags]
    for centre in np.rint(np.linspace(0, lags - 1, 6)).astype(int):
        weight = np.maximum(0, 1 - np.abs(np.arange(lags) - centre) / 2)
        weight /= weight.sum()
        if lags > 2 or not any(np.array_equal(weight, previous) for previous in base):
            base.append(weight)
    if lags == 1:
        return [np.ones((regimes, 1)) for _ in range(8)]
    while len(base) < 8:
        base.append(rng.dirichlet(np.ones(lags)))
    return [np.tile(w, (regimes, 1)) for w in base[:8]]


def _aggregated_history(x, support, regime_index, n_regimes):
    return np.asarray(
        [
            np.einsum("mn,nlp->mlp", support * (regime_index == r)[None, :], x, optimize=True)
            for r in range(n_regimes)
        ]
    )


def _objective_gradient(
    kernels,
    theta,
    history,
    support,
    targets,
    sigma,
    regime_index,
    balance_matrix=None,
    balance_target=None,
    balance_sigma=None,
    *,
    ridge=0.0,
    balance_weight=0.0,
    smoothness=0.0,
    aggregated=None,
):
    """Exact kernel gradient in full coordinates; tests use reduced-simplex oracles."""
    n_regimes, lags = kernels.shape
    if aggregated is None:
        aggregated = _aggregated_history(history, support, regime_index, n_regimes)
    observed_input = np.einsum("rmlp,rl->mp", aggregated, kernels, optimize=True)
    observed_prediction = theta[0] + observed_input @ theta[1:]
    residual = observed_prediction - targets
    objective = float(np.mean((residual / sigma) ** 2) + ridge * np.sum(theta[1:] ** 2))
    derivative = np.einsum("rmlp,pq->rmlq", aggregated, theta[1:], optimize=True)
    gradient = 2 * np.einsum("rmlq,mq->rl", derivative, residual / sigma**2, optimize=True) / targets.size
    if balance_weight > 0:
        transported = np.einsum("nlp,nl->np", history, kernels[regime_index], optimize=True)
        grid_prediction = theta[0] + transported @ theta[1:]
        balance_error = grid_prediction @ balance_matrix.T - balance_target
        objective += balance_weight * float(np.mean((balance_error / balance_sigma) ** 2))
        db = np.einsum("nlp,pq,kq->nlk", history, theta[1:], balance_matrix, optimize=True)
        for r in range(n_regimes):
            gradient[r] += (
                2
                * balance_weight
                * np.einsum(
                    "nlk,nk->l",
                    db * (regime_index == r)[:, None, None],
                    balance_error / balance_sigma**2,
                    optimize=True,
                )
                / balance_error.size
            )
    difference = np.diff(kernels, axis=1)
    objective += smoothness * float(np.sum(difference**2))
    if lags > 1:
        gradient[:, :-1] -= 2 * smoothness * difference
        gradient[:, 1:] += 2 * smoothness * difference
    return objective, gradient


@dataclass
class _Problem:
    x: np.ndarray
    h: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    r: np.ndarray
    regimes: list
    b: np.ndarray | None
    d: np.ndarray | None
    sb: np.ndarray | None
    aggregated: np.ndarray


def _support(value, n):
    if value is None:
        raise ScientificRefusal(
            "unknown-support",
            "Known physical support is required; it is never inferred from labels",
            "support",
        )
    h = array(value, "support", 2)
    require(
        h.shape[1] == n and np.all(h >= 0) and np.allclose(h.sum(axis=1), 1, atol=1e-10, rtol=1e-10),
        "support",
        "Support rows must be nonnegative, normalized and match grid histories",
    )
    return h


def _indices(value, n, field, empty=False):
    a = np.asarray(value)
    if a.size == 0 and empty:
        return np.array([], dtype=int)
    require(
        a.ndim == 1 and a.size > 0 and np.issubdtype(a.dtype, np.integer),
        "split-indices",
        "Indices must be nonempty integer vectors",
        field,
    )
    a = a.astype(int)
    require(
        np.all((a >= 0) & (a < n)) and len(np.unique(a)) == len(a),
        "split-indices",
        "Indices must be unique and within observation rows",
        field,
    )
    return a


def _availability(mapping, n, active):
    if mapping is None:
        return "offline-only"
    require(
        isinstance(mapping, dict)
        and mapping.get("timebase") in {"verified-relative-seconds", "verified-utc-seconds"},
        "availability",
        "Online histories need a verified common timebase",
    )
    released = array(mapping.get("history_release_times_s"), "history_release_times_s", finite=False)
    decision = array(mapping.get("decision_times_s"), "decision_times_s", 1)
    require(
        len(released) == len(decision) == n and released.ndim in {1, 2},
        "availability",
        "Release/decision grids must match history rows",
    )
    latest = released if released.ndim == 1 else np.max(released, axis=1)
    require(
        np.isfinite(latest[active]).all() and np.all(latest[active] <= decision[active]),
        "future-information",
        "Required histories include unknown or future releases",
    )
    return "asof-known-or-upper-bound"


def _known_unit(unit):
    if isinstance(unit, dict):
        return {"symbol", "dimension", "basis"} <= set(unit) and all(
            _known_unit(unit[k]) for k in ("symbol", "dimension", "basis")
        )
    return (
        isinstance(unit, str)
        and bool(unit.strip())
        and not any(
            marker in unit.lower()
            for marker in ["unknown", "unspecified", "not_documented", "not-documented"]
        )
    )


class SupportTransportRegressor:
    """Joint simplex transport kernels and physical multi-output linear response."""

    def __init__(
        self,
        ridge=0.1,
        balance_weight=1.0,
        smoothness=0.01,
        seed=11,
        max_iter=100,
        kernel_max_iter=200,
        ablation="none",
    ):
        require(
            all(np.isfinite(v) and v >= 0 for v in [ridge, balance_weight, smoothness]),
            "regularization",
            "Regularization weights must be finite and nonnegative",
        )
        require(
            isinstance(max_iter, int)
            and 1 <= max_iter <= 100
            and isinstance(kernel_max_iter, int)
            and 1 <= kernel_max_iter <= 200,
            "budget",
            "Alternation/kernel budgets cannot exceed 100/200",
        )
        require(
            isinstance(seed, (int, np.integer)) and seed >= 0, "seed", "Seed must be a nonnegative integer"
        )
        require(
            ablation in {"none", "fixed-transport", "point-support", "no-balance", "shared-regime"},
            "ablation",
            "Unknown transport ablation",
        )
        self.ridge, self.balance_weight, self.smoothness = (
            float(ridge),
            float(balance_weight),
            float(smoothness),
        )
        self.seed, self.max_iter, self.kernel_max_iter, self.ablation = (
            int(seed),
            max_iter,
            kernel_max_iter,
            ablation,
        )
        self._profile_constraint = None

    def get_params(self):
        return dict(
            ridge=self.ridge,
            balance_weight=self.balance_weight,
            smoothness=self.smoothness,
            seed=self.seed,
            max_iter=self.max_iter,
            kernel_max_iter=self.kernel_max_iter,
            ablation=self.ablation,
        )

    def _objective(self, w, theta, data):
        return _objective_gradient(
            w,
            theta,
            data.x,
            data.h,
            data.y,
            data.sigma,
            data.r,
            data.b,
            data.d,
            data.sb,
            ridge=self.ridge,
            balance_weight=self._effective_balance,
            smoothness=self.smoothness,
            aggregated=data.aggregated,
        )

    def _theta_system(self, w, data, regularized=True):
        u = np.einsum("nlp,nl->np", data.x, w[data.r], optimize=True)
        z = np.column_stack([np.ones(len(u)), u])
        hz = data.h @ z
        q = data.y.shape[1]
        coefficients = z.shape[1] * q
        estimated_rows = data.y.size + (data.d.size if self._effective_balance > 0 else 0) + coefficients
        require(
            estimated_rows * coefficients * 8 <= 128 * 1024**2,
            "overlimit",
            "Augmented response matrix exceeds the declared 128 MiB allocation bound",
            estimated_bytes=estimated_rows * coefficients * 8,
        )
        observation = np.kron(hz, np.eye(q)) / data.sigma.ravel()[:, None] / np.sqrt(data.y.size)
        target = data.y.ravel() / data.sigma.ravel() / np.sqrt(data.y.size)
        blocks, targets = [observation], [target]
        if self._effective_balance > 0:
            balance = np.einsum("na,kq->nkaq", z, data.b, optimize=True).reshape(-1, coefficients)
            scale = np.sqrt(self._effective_balance / data.d.size) / data.sb.ravel()
            blocks.append(balance * scale[:, None])
            targets.append(data.d.ravel() * scale)
        if regularized and self.ridge > 0:
            penalty = np.zeros((coefficients - q, coefficients))
            penalty[:, q:] = np.sqrt(self.ridge) * np.eye(coefficients - q)
            blocks.append(penalty)
            targets.append(np.zeros(coefficients - q))
        return np.vstack(blocks), np.concatenate(targets)

    def _solve_theta(self, w, data):
        matrix, target = self._theta_system(w, data)
        theta, _, rank, _ = lstsq(matrix, target, lapack_driver="gelsd")
        require(np.isfinite(theta).all(), "nonfinite-solution", "Least-squares response is nonfinite")
        return theta.reshape(data.x.shape[2] + 1, data.y.shape[1]), int(rank)

    def _kernel_constraints(self, regime, lags):
        constraints = [dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(lags))]
        if self._profile_constraint is not None and self._profile_constraint[0] == regime:
            target = self._profile_constraint[1]
            lag = np.arange(lags, dtype=float)
            constraints.append(dict(type="eq", fun=lambda w: w @ lag - target, jac=lambda w: lag))
        return constraints

    def _initial_profile(self, w):
        if self._profile_constraint is None:
            return w
        regime, mean = self._profile_constraint
        lag = np.arange(w.shape[1], dtype=float)
        opt = minimize(
            lambda a: float(np.sum((a - w[regime]) ** 2)),
            w[regime],
            jac=lambda a: 2 * (a - w[regime]),
            method="SLSQP",
            bounds=[(0, 1)] * len(lag),
            constraints=self._kernel_constraints(regime, len(lag)),
            options=dict(ftol=1e-12, maxiter=200),
        )
        require(opt.success, "profile-feasibility", "Mean-lag profile constraint is infeasible")
        w[regime] = opt.x
        return w

    def _run_start(self, initial, data):
        w = self._initial_profile(initial.copy())
        theta, rank = self._solve_theta(w, data)
        objective = self._objective(w, theta, data)[0]
        trace = [
            dict(
                iteration=0,
                block="initial-theta",
                objective=objective,
                simplex_residual=float(np.max(np.abs(w.sum(axis=1) - 1))),
            )
        ]
        stable = 0
        solver_failure = False
        converged = False
        for iteration in range(1, self.max_iter + 1):
            previous_w, previous_theta, previous_objective = w.copy(), theta.copy(), objective
            if w.shape[1] > 1 and self.ablation != "fixed-transport":
                for r in range(len(w)):

                    def function(part):
                        candidate = w.copy()
                        candidate[r] = part
                        value, grad = self._objective(candidate, theta, data)
                        return value, grad[r]

                    opt = minimize(
                        function,
                        w[r],
                        jac=True,
                        method="SLSQP",
                        bounds=[(0, 1)] * w.shape[1],
                        constraints=self._kernel_constraints(r, w.shape[1]),
                        options=dict(ftol=1e-10, maxiter=self.kernel_max_iter),
                    )
                    feasible = bool(
                        np.isfinite(opt.x).all() and opt.x.min() >= -1e-10 and abs(opt.x.sum() - 1) <= 1e-8
                    )
                    if self._profile_constraint is not None and self._profile_constraint[0] == r:
                        feasible &= abs(opt.x @ np.arange(w.shape[1]) - self._profile_constraint[1]) <= 1e-8
                    stalled = not opt.success or not feasible
                    step = 0.0
                    old = w[r].copy()
                    if not stalled:
                        step = 1.0
                        for _ in range(40):
                            candidate = w.copy()
                            candidate[r] = old + step * (opt.x - old)
                            candidate_objective = self._objective(candidate, theta, data)[0]
                            if candidate_objective <= objective + 1e-10 * max(abs(objective), 1e-12):
                                w = candidate
                                objective = candidate_objective
                                break
                            step *= 0.5
                        else:
                            stalled = True
                            step = 0.0
                    if stalled:
                        solver_failure = True
                    trace.append(
                        dict(
                            iteration=iteration,
                            block=f"kernel-{r}",
                            objective=objective,
                            step=step,
                            stalled=stalled,
                            solver_success=bool(opt.success),
                            solver_message=str(opt.message),
                            simplex_residual=float(np.max(np.abs(w.sum(axis=1) - 1))),
                        )
                    )
            theta, rank = self._solve_theta(w, data)
            objective = self._objective(w, theta, data)[0]
            require(
                objective <= previous_objective + 1e-9 * max(abs(previous_objective), 1e-12),
                "nonmonotone-solve",
                "Response least-squares block increased the objective",
            )
            change = max(float(np.max(np.abs(w - previous_w))), float(np.max(np.abs(theta - previous_theta))))
            improvement = max(0.0, previous_objective - objective) / max(abs(previous_objective), 1e-12)
            balance_residual = None
            if self._effective_balance > 0:
                u = np.einsum("nlp,nl->np", data.x, w[data.r], optimize=True)
                balance_residual = float(np.max(np.abs((theta[0] + u @ theta[1:]) @ data.b.T - data.d)))
            trace.append(
                dict(
                    iteration=iteration,
                    block="theta",
                    objective=objective,
                    relative_improvement=improvement,
                    maximum_parameter_change=change,
                    simplex_residual=float(np.max(np.abs(w.sum(axis=1) - 1))),
                    balance_residual=balance_residual,
                )
            )
            stable = stable + 1 if improvement < 1e-7 and change < 1e-6 else 0
            if stable >= 3 and not solver_failure:
                converged = True
                break
        return dict(
            kernels=w,
            theta=theta,
            objective=objective,
            trace=trace,
            converged=converged,
            solver_failure=solver_failure,
            response_rank=rank,
            iterations=iteration,
            initial_kernel=initial,
        )

    def fit(
        self,
        X,
        Y,
        *,
        support,
        observation_sigma,
        regime_ids,
        train_indices,
        validation_indices=(),
        balance_matrix=None,
        balance_target=None,
        balance_sigma=None,
        source_ids=None,
        feature_names=None,
        feature_units=None,
        output_names=None,
        output_units=None,
        availability=None,
        dependency_groups=None,
        observation_ids=None,
    ):
        self.__dict__.pop("fit_result_", None)
        x, y = array(X, "X", 3), array(Y, "Y", 2, finite=False)
        n, lags, p = x.shape
        require(
            feature_units is not None and output_units is not None,
            "missing-units",
            "Declare known ordered feature_units and output_units before physical transport fitting",
        )
        require(
            len(feature_units) == p
            and len(output_units) == y.shape[1]
            and all(_known_unit(unit) for unit in list(feature_units) + list(output_units)),
            "missing-units",
            "Feature/output units are unknown or do not match the numerical axes",
        )
        require(
            1 <= lags <= 13 and 1 <= p <= 32,
            "shape",
            "Transport supports 1..13 lag bins and 1..32 input quantities",
        )
        h = _support(support, n)
        require(len(y) == len(h), "shape", "Each target must have one physical support row")
        sigma = array(observation_sigma, "observation_sigma", 2)
        require(
            sigma.shape == y.shape and np.all(sigma > 0),
            "uncertainty",
            "Each physical target needs a positive declared scale",
        )
        train = _indices(train_indices, len(y), "train_indices")
        validation = _indices(validation_indices, len(y), "validation_indices", empty=True)
        require(
            not np.intersect1d(train, validation).size,
            "split-overlap",
            "Training and validation observations overlap",
        )
        require(np.isfinite(y[train]).all(), "nonfinite-target", "Training targets must be finite")
        untouched = np.setdiff1d(np.arange(len(y)), train)
        active = np.flatnonzero(np.any(h[train] > 0, axis=0))
        if len(untouched):
            require(
                not np.any(h[untouched][:, active] > 0),
                "support-leakage",
                "Training supports overlap held-out grid regions",
            )
        names = ids(observation_ids, len(y))
        if dependency_groups is not None:
            groups = np.asarray(dependency_groups, dtype=str)
            require(
                groups.shape == (len(y),), "split-groups", "Dependency groups must match observation rows"
            )
            require(
                not set(groups[train]) & set(groups[untouched]),
                "split-groups",
                "A dependency group crosses training and held-out roles",
            )
        else:
            groups = None
        policy = _availability(availability, n, active)
        regime = np.asarray(regime_ids, dtype=str)
        require(
            regime.shape == (n,) and np.all(regime != "") and np.all(regime != "None"),
            "regime",
            "Available regime IDs must match grid rows",
        )
        if self.ablation == "shared-regime":
            regime = np.repeat("pooled", n)
        regimes = sorted(set(regime[active]))
        regime_index = np.array([regimes.index(v) for v in regime[active]])
        self.mean_ = x[active].mean(axis=(0, 1))
        self.scale_ = x[active].std(axis=(0, 1))
        self.mask_ = self.scale_ > 0
        require(
            self.mask_.any(),
            "constant-features",
            "No variable training feature can identify a response or transport",
        )
        scaled = (x[active][:, :, self.mask_] - self.mean_[self.mask_]) / self.scale_[self.mask_]
        ht = h[train][:, active].copy()
        if self.ablation == "point-support":
            for row in ht:
                indices = np.flatnonzero(row)
                centre = np.sum(indices * row[indices])
                chosen = indices[np.argmin(np.abs(indices - centre))]
                row[:] = 0
                row[chosen] = 1
        self._effective_balance = 0.0 if self.ablation == "no-balance" else self.balance_weight
        b = d = sb = None
        if self._effective_balance > 0:
            require(
                balance_matrix is not None and balance_target is not None and balance_sigma is not None,
                "missing-balance",
                "Positive balance weight requires genuinely available balance rows and scales",
            )
            b, d, sb = (
                array(balance_matrix, "balance_matrix", 2),
                array(balance_target, "balance_target", 2),
                array(balance_sigma, "balance_sigma", 2),
            )
            require(
                b.shape[1] == y.shape[1] and d.shape == sb.shape == (n, len(b)) and np.all(sb > 0),
                "balance-shape",
                "Balance dimensions and positive physical scales must match grid and outputs",
            )
            require(np.linalg.matrix_rank(b) == len(b), "balance-rank", "Balance rows must be independent")
            d, sb = d[active], sb[active]
        data = _Problem(
            scaled,
            ht,
            y[train],
            sigma[train],
            regime_index,
            regimes,
            b,
            d,
            sb,
            _aggregated_history(scaled, ht, regime_index, len(regimes)),
        )
        starts = _starts(lags, len(regimes), self.seed)
        runs = []
        for start in starts:
            try:
                runs.append(self._run_start(start, data))
            except ScientificRefusal as exc:
                if exc.code == "overlimit":
                    raise
                runs.append(
                    dict(
                        converged=False, objective=None, trace=[], failure=exc.to_dict(), initial_kernel=start
                    )
                )
        converged = [run for run in runs if run["converged"]]
        if not converged:
            raise ScientificRefusal(
                "nonconvergence",
                "No feasible start met the full three-step convergence criterion",
                details={"starts": json_safe(runs), "max_alternations": self.max_iter},
                reference={"name": "unaccepted-feasible-starts", "status": "diagnostic-only"},
            )
        best = min(converged, key=lambda run: run["objective"])
        self.theta_, self.kernels_, self.regimes_ = best["theta"], best["kernels"], regimes
        identification = self._identification(data, runs, best)
        self.lag_bins_, self.n_features_, self.n_outputs_ = lags, p, y.shape[1]
        f_names = list(feature_names) if feature_names is not None else [f"feature-{i}" for i in range(p)]
        f_units = list(feature_units) if feature_units is not None else ["unspecified"] * p
        o_names = (
            list(output_names) if output_names is not None else [f"output-{i}" for i in range(y.shape[1])]
        )
        o_units = list(output_units) if output_units is not None else ["unspecified"] * y.shape[1]
        require(
            len(f_names) == len(f_units) == p
            and len(o_names) == len(o_units) == y.shape[1]
            and all(isinstance(name, str) and name.strip() for name in f_names + o_names)
            and len(set(f_names)) == p
            and len(set(o_names)) == y.shape[1],
            "feature-order",
            "Ordered names and units must match model axes",
        )
        self.metadata_ = dict(
            feature_names=f_names,
            feature_units=f_units,
            output_names=o_names,
            output_units=o_units,
            source_ids=list(source_ids or ()),
            training_observation_ids=[names[i] for i in train],
            validation_observation_ids=[names[i] for i in validation],
            observation_ids_supplied=observation_ids is not None,
            training_grid_indices=active,
            availability_policy=policy,
            output_normalization="physical-unscaled",
            mean_lag_profile_constraint=self._profile_constraint,
            regime_policy="available-input-categories",
            training_groups=None if groups is None else groups[train],
            training_ids_sha256=_digest([names[i] for i in train]),
            support_sha256=_digest(h[train]),
            training_data_sha256=_digest(dict(x=x[active], y=y[train], sigma=sigma[train])),
            diagnostic_context_sha256=_digest(
                dict(train_indices=train, regime=regime[active], b=b, d=d, sb=sb, policy=policy)
            ),
            balance_matrix=b,
            effective_balance_weight=self._effective_balance,
            constraints={
                "simplex": True,
                "output_nonnegative_constraint": False,
                "physical_balance": "soft-declared-uncertainty",
            },
        )
        prediction = data.h @ (
            self.theta_[0] + np.einsum("nlp,nl->np", data.x, self.kernels_[data.r]) @ self.theta_[1:]
        )
        self.fit_result_ = NumericalResult(
            prediction,
            dict(
                converged=True,
                objective=best["objective"],
                selected_start=next(i for i, run in enumerate(runs) if run is best),
                starts=runs,
                identification=identification,
                dropped_feature_indices=np.flatnonzero(~self.mask_),
                simplex_residual=float(np.max(np.abs(self.kernels_.sum(axis=1) - 1))),
                mean_lag_bins=self.kernels_ @ np.arange(lags),
                metadata=self.metadata_,
                research_status="proposal; novelty and superiority unverified",
            ),
            source_ids or (),
            status="available" if identification["identified"] else "partial",
        )
        return self

    def _identification(self, data, runs, best):
        theta_matrix, _ = self._theta_system(best["kernels"], data, regularized=False)
        w, theta = best["kernels"], best["theta"]
        obs = np.einsum("rmlp,pq->rmlq", data.aggregated, theta[1:], optimize=True)
        columns, faces = [], []
        if self._effective_balance > 0:
            db = np.einsum("nlp,pq,kq->nlk", data.x, theta[1:], data.b, optimize=True)
        for r in range(len(w)):
            active = np.flatnonzero(w[r] > 1e-8)
            faces.append(active.tolist())
            for lag in active[:-1]:
                observed = (
                    (obs[r, :, lag] - obs[r, :, active[-1]]) / data.sigma / np.sqrt(data.y.size)
                ).ravel()
                parts = [observed]
                if self._effective_balance > 0:
                    balance = (db[:, lag] - db[:, active[-1]]) * (data.r == r)[:, None]
                    parts.append((balance / data.sb * np.sqrt(self._effective_balance / data.d.size)).ravel())
                columns.append(np.concatenate(parts))
        matrix = np.column_stack([theta_matrix, *columns])
        norms = np.linalg.norm(matrix, axis=0)
        nonzero = norms > np.finfo(float).tiny
        normalized = np.zeros_like(matrix)
        normalized[:, nonzero] = matrix[:, nonzero] / norms[nonzero]
        singular = np.linalg.svd(normalized, compute_uv=False)
        rank = int(np.linalg.matrix_rank(normalized, tol=singular[0] * 1e-8)) if len(singular) else 0
        relative = (
            float(singular[-1] / singular[0])
            if len(singular) and singular[0] > 0 and matrix.shape[0] >= matrix.shape[1]
            else 0.0
        )
        identified = bool(nonzero.all() and rank == matrix.shape[1] and relative >= 1e-8)
        reasons = [] if identified else ["unregularized-jacobian-rank-or-excitation"]
        lag = np.arange(w.shape[1])
        equally_good = [
            run
            for run in runs
            if run.get("converged")
            and run["objective"] <= best["objective"] + 1e-7 * max(abs(best["objective"]), 1e-12)
        ]
        means = np.asarray([run["kernels"] @ lag for run in equally_good])
        ambiguous = bool(len(means) > 1 and np.any(np.ptp(means, axis=0) > (w.shape[1] - 1) / 2))
        if ambiguous:
            identified = False
            reasons.append("equally-good-start-mean-lag-ambiguity")
        if w.shape[1] == 1:
            identified = False
            reasons.append("single-lag-has-no-free-transport-parameter")
        return dict(
            identified=identified,
            reasons=reasons,
            unregularized=True,
            rank=rank,
            free_coefficients=matrix.shape[1],
            rows=matrix.shape[0],
            relative_smallest_singular_value=relative,
            condition=None if relative == 0 else 1 / relative,
            column_normalization="training-weighted-Jacobian unit-norm columns",
            active_faces=faces,
            active_face_assumption="zero kernel entries held fixed for local diagnostic",
            equivalent_start_mean_lags=means,
            bootstrap_status="not-run",
            profile_status="not-run",
            profile_by_regime={},
        )

    def predict(
        self,
        X,
        *,
        support,
        regime_ids,
        availability=None,
        feature_names=None,
        feature_units=None,
        source_ids=(),
        require_identified=False,
        observation_ids=None,
    ):
        require(hasattr(self, "fit_result_"), "not-fitted", "Fit or restore a converged model first")
        x = array(X, "X", 3)
        require(
            x.shape[1:] == (self.lag_bins_, self.n_features_),
            "shape",
            "Query history axes differ from the fitted model",
        )
        h = _support(support, len(x))
        active = np.flatnonzero(np.any(h > 0, axis=0))
        policy = _availability(availability, len(x), active)
        if feature_names is not None:
            require(
                list(feature_names) == self.metadata_["feature_names"],
                "feature-order",
                "Query feature names changed",
            )
        if feature_units is not None:
            require(
                list(feature_units) == self.metadata_["feature_units"],
                "feature-units",
                "Query feature units changed without a declared conversion",
            )
        if (~self.mask_).any():
            reference = self.mean_[~self.mask_]
            tolerance = 1e-12 * np.maximum(np.abs(reference), np.finfo(float).tiny)
            require(
                np.all(np.abs(x[active][:, :, ~self.mask_] - reference) <= tolerance),
                "changed-constant-feature",
                "A query changes a training-constant dropped feature",
            )
        regime = np.asarray(regime_ids, dtype=str)
        require(regime.shape == (len(x),), "regime", "Query regime IDs must match grid rows")
        if self.ablation == "shared-regime":
            regime = np.repeat("pooled", len(x))
        unseen = sorted(set(regime[active]) - set(self.regimes_))
        require(
            not unseen,
            "unseen-regime",
            "Unseen input regime refuses the fitted transport; use a separately named pooled reference",
            unseen=unseen,
        )
        identification = self.fit_result_.diagnostics["identification"]
        interpretation_complete = bool(
            identification["identified"]
            and identification["bootstrap_status"] == "complete"
            and identification["profile_status"] == "complete"
            and identification.get("bootstrap_requested") == 200
            and identification.get("bootstrap_successful") == 200
            and all(identification.get("profile_by_regime", {}).get(r) == "complete" for r in self.regimes_)
        )
        if require_identified:
            require(
                interpretation_complete,
                "weak-identification",
                "Physical transport interpretation is refused or still lacks its bootstrap/profile diagnostics",
                reasons=identification["reasons"],
                bootstrap_status=identification["bootstrap_status"],
                profile_status=identification["profile_status"],
            )
        r = np.array([self.regimes_.index(value) for value in regime[active]])
        scaled = (x[active][:, :, self.mask_] - self.mean_[self.mask_]) / self.scale_[self.mask_]
        u = np.einsum("nlp,nl->np", scaled, self.kernels_[r], optimize=True)
        grid = self.theta_[0] + u @ self.theta_[1:]
        query_support = h[:, active].copy()
        if self.ablation == "point-support":
            for row in query_support:
                indices = np.flatnonzero(row)
                centre = np.sum(indices * row[indices])
                chosen = indices[np.argmin(np.abs(indices - centre))]
                row[:] = 0
                row[chosen] = 1
        predictions = query_support @ grid
        require(np.isfinite(predictions).all(), "nonfinite-prediction", "Transport prediction is nonfinite")
        negative = int(np.sum(predictions < 0))
        interpretation = (
            "identified-diagnostic"
            if interpretation_complete
            else "unverified-pending-bootstrap-profile"
            if identification["identified"]
            else "refused"
        )
        return NumericalResult(
            predictions,
            dict(
                identification=deepcopy(identification),
                prediction_state="converged-predictive-fit",
                physical_interpretation=interpretation,
                physical_output_state="negative-flow-refusal" if negative else "nonnegative-on-this-query",
                recovered_plant_transport_claim=False,
                negative_prediction_count=negative,
                availability_policy=policy,
                support_sha256=_digest(h),
                observation_ids=ids(observation_ids, len(h)),
                metadata=self.metadata_,
            ),
            source_ids or self.metadata_["source_ids"],
            status="available" if identification["identified"] and not negative else "partial",
        )

    def to_dict(self):
        require(
            hasattr(self, "fit_result_"), "not-fitted", "Cannot serialize an unfitted or failed estimator"
        )
        return json_safe(
            dict(
                schema_version="1.0.0",
                package_version="0.1.0",
                estimator="SupportTransportRegressor",
                parameters=self.get_params(),
                theta=self.theta_,
                kernels=self.kernels_,
                regimes=self.regimes_,
                mean=self.mean_,
                scale=self.scale_,
                mask=self.mask_,
                lag_bins=self.lag_bins_,
                n_features=self.n_features_,
                n_outputs=self.n_outputs_,
                metadata=self.metadata_,
                fit_diagnostics=self.fit_result_.diagnostics,
            )
        )

    @classmethod
    def from_dict(cls, state):
        require(isinstance(state, dict), "state-type", "Fitted state must be a mapping")
        required = {
            "schema_version",
            "package_version",
            "estimator",
            "parameters",
            "theta",
            "kernels",
            "regimes",
            "mean",
            "scale",
            "mask",
            "lag_bins",
            "n_features",
            "n_outputs",
            "metadata",
            "fit_diagnostics",
        }
        require(
            required <= set(state),
            "state-fields",
            "Fitted state is missing required fields",
            missing=sorted(required - set(state)),
        )
        require(
            state.get("schema_version") == "1.0.0"
            and state.get("package_version") == "0.1.0"
            and state.get("estimator") == "SupportTransportRegressor",
            "state-version",
            "Unsupported fitted-state contract",
        )
        require(
            isinstance(state["parameters"], dict)
            and set(state["parameters"])
            == {"ridge", "balance_weight", "smoothness", "seed", "max_iter", "kernel_max_iter", "ablation"},
            "state-parameters",
            "Restored parameter names do not match the estimator contract",
        )
        require(
            isinstance(state["mask"], list) and all(isinstance(value, bool) for value in state["mask"]),
            "state-mask",
            "Restored feature mask must contain actual booleans",
        )
        model = cls(**state["parameters"])
        model.theta_ = array(state["theta"], "theta", 2)
        model.kernels_ = array(state["kernels"], "kernels", 2)
        require(
            isinstance(state["regimes"], list)
            and len(state["regimes"]) > 0
            and all(isinstance(r, str) and r.strip() and r != "None" for r in state["regimes"])
            and len(set(state["regimes"])) == len(state["regimes"]),
            "state-regimes",
            "Restored regime identities must be unique nonempty strings",
        )
        model.regimes_ = list(state["regimes"])
        model.mean_ = array(state["mean"], "mean", 1)
        model.scale_ = array(state["scale"], "scale", 1)
        model.mask_ = np.asarray(state["mask"], dtype=bool)
        model.lag_bins_, model.n_features_, model.n_outputs_ = (
            state["lag_bins"],
            state["n_features"],
            state["n_outputs"],
        )
        require(
            model.kernels_.shape == (len(model.regimes_), model.lag_bins_)
            and np.all(model.kernels_ >= -1e-10)
            and np.allclose(model.kernels_.sum(axis=1), 1, atol=1e-8),
            "state-kernel",
            "Restored kernels violate simplex or shape",
        )
        require(
            model.mask_.shape == model.mean_.shape == model.scale_.shape == (model.n_features_,)
            and np.all(model.scale_[model.mask_] > 0)
            and model.theta_.shape == (int(model.mask_.sum()) + 1, model.n_outputs_),
            "state-shape",
            "Restored response or feature transforms are incompatible",
        )
        model.metadata_ = deepcopy(state["metadata"])
        metadata_fields = {
            "feature_names",
            "feature_units",
            "output_names",
            "output_units",
            "effective_balance_weight",
            "source_ids",
        }
        require(
            isinstance(model.metadata_, dict) and metadata_fields <= set(model.metadata_),
            "state-metadata",
            "Fitted state lacks ordered quantity or provenance metadata",
        )
        require(
            all(
                isinstance(model.metadata_[key], list)
                for key in ("feature_names", "feature_units", "output_names", "output_units", "source_ids")
            )
            and all(
                isinstance(name, str) and name.strip()
                for name in model.metadata_["feature_names"] + model.metadata_["output_names"]
            )
            and len(set(model.metadata_["feature_names"])) == model.n_features_
            and len(set(model.metadata_["output_names"])) == model.n_outputs_
            and len(model.metadata_["feature_names"])
            == len(model.metadata_["feature_units"])
            == model.n_features_
            and len(model.metadata_["output_names"])
            == len(model.metadata_["output_units"])
            == model.n_outputs_
            and all(
                _known_unit(u) for u in model.metadata_["feature_units"] + model.metadata_["output_units"]
            ),
            "state-metadata",
            "Restored names and units do not match numerical axes",
        )
        model._profile_constraint = model.metadata_.get("mean_lag_profile_constraint")
        model._effective_balance = model.metadata_["effective_balance_weight"]
        diagnostics = deepcopy(state["fit_diagnostics"])
        require(
            isinstance(diagnostics, dict)
            and isinstance(diagnostics.get("identification"), dict)
            and {"identified", "reasons", "bootstrap_status", "profile_status"}
            <= set(diagnostics["identification"]),
            "state-diagnostics",
            "Restored state lacks identification and diagnostic completion states",
        )
        require(
            diagnostics.get("converged") is True,
            "state-convergence",
            "A restored state must carry convergence evidence",
        )
        model.fit_result_ = NumericalResult(
            None,
            diagnostics,
            model.metadata_["source_ids"],
            status="available" if diagnostics["identification"]["identified"] else "partial",
        )
        return model

    def _check_diagnostic_inputs(self, X, Y, fit_kwargs):
        """Bind every post-fit refit to the original TRAIN data and physical problem."""
        x, y = array(X, "X", 3), array(Y, "Y", 2, finite=False)
        h = _support(fit_kwargs.get("support"), len(x))
        train = _indices(fit_kwargs.get("train_indices"), len(y), "train_indices")
        sigma = array(fit_kwargs.get("observation_sigma"), "observation_sigma", 2)
        require(
            len(h) == len(y) and sigma.shape == y.shape,
            "diagnostic-input",
            "Diagnostic observation shapes differ from the fitted physical problem",
        )
        active = np.flatnonzero(np.any(h[train] > 0, axis=0))
        names = ids(fit_kwargs.get("observation_ids"), len(y))
        require(
            [names[i] for i in train] == self.metadata_["training_observation_ids"]
            and _digest(h[train]) == self.metadata_["support_sha256"]
            and _digest(dict(x=x[active], y=y[train], sigma=sigma[train]))
            == self.metadata_["training_data_sha256"],
            "diagnostic-training-mismatch",
            "Diagnostic refits must use the exact frozen TRAIN identities, support and values",
        )
        regime = np.asarray(fit_kwargs.get("regime_ids"), dtype=str)
        require(regime.shape == (len(x),), "diagnostic-input", "Diagnostic regimes must match grid rows")
        if self.ablation == "shared-regime":
            regime = np.repeat("pooled", len(x))
        b = d = sb = None
        if self._effective_balance > 0:
            b = array(fit_kwargs.get("balance_matrix"), "balance_matrix", 2)
            d = array(fit_kwargs.get("balance_target"), "balance_target", 2)
            sb = array(fit_kwargs.get("balance_sigma"), "balance_sigma", 2)
            require(
                d.shape == sb.shape == (len(x), len(b)),
                "diagnostic-input",
                "Diagnostic balance rows and uncertainties differ",
            )
            d, sb = d[active], sb[active]
        policy = _availability(fit_kwargs.get("availability"), len(x), active)
        signature = _digest(dict(train_indices=train, regime=regime[active], b=b, d=d, sb=sb, policy=policy))
        require(
            signature == self.metadata_.get("diagnostic_context_sha256"),
            "diagnostic-context-mismatch",
            "Diagnostic refits must preserve frozen regimes, balances, availability and TRAIN membership",
        )
        require(
            list(fit_kwargs.get("feature_units", ())) == self.metadata_["feature_units"]
            and list(fit_kwargs.get("output_units", ())) == self.metadata_["output_units"],
            "diagnostic-units",
            "Diagnostic units differ from the fitted physical problem",
        )
        return x, y, h, train, sigma

    def bootstrap(self, X, Y, *, groups, n_bootstrap=200, seed=11, **fit_kwargs):
        """Refit frozen parameters on source-support/episode blocks, never TEST."""
        require(hasattr(self, "fit_result_"), "not-fitted", "Bootstrap requires the selected converged fit")
        require(
            isinstance(n_bootstrap, int) and 2 <= n_bootstrap <= 200,
            "bootstrap-budget",
            "Request between two and 200 block refits",
        )
        X, y, h, train, sigma = self._check_diagnostic_inputs(X, Y, fit_kwargs)
        g = np.asarray(groups, dtype=str)
        require(g.shape == (len(y),), "bootstrap-groups", "Episode/support groups must match observations")
        unique = np.unique(g[train])
        require(
            len(unique) >= 2,
            "bootstrap-groups",
            "At least two independent declared training blocks are required",
        )
        original_groups = self.metadata_.get("training_groups")
        require(
            original_groups is None or np.array_equal(g[train], np.asarray(original_groups)),
            "diagnostic-groups",
            "Bootstrap groups differ from the fitted dependency groups",
        )
        rng = np.random.default_rng(seed)
        means = []
        predictions = []
        failures = []
        draw_digests = []
        for repetition in range(n_bootstrap):
            drawn = rng.choice(unique, len(unique), replace=True)
            rows = np.concatenate([train[g[train] == group] for group in drawn])
            arguments = dict(fit_kwargs)
            arguments.update(
                support=h[rows],
                observation_sigma=sigma[rows],
                train_indices=np.arange(len(rows)),
                validation_indices=(),
                dependency_groups=g[rows],
                observation_ids=[f"bootstrap-{repetition}-{i}" for i in range(len(rows))],
            )
            draw_digests.append(_digest(rows))
            try:
                fit = type(self)(**self.get_params()).fit(X, y[rows], **arguments)
                require(
                    fit.regimes_ == self.regimes_,
                    "bootstrap-regime",
                    "A bootstrap draw omitted a required fitted regime",
                )
                means.append(fit.kernels_ @ np.arange(self.lag_bins_))
                predictions.append(
                    fit.predict(
                        X,
                        support=h[train],
                        regime_ids=fit_kwargs["regime_ids"],
                        availability=fit_kwargs.get("availability"),
                    ).value
                )
            except ScientificRefusal as exc:
                failures.append(dict(repetition=repetition, code=exc.code, message=str(exc)))
        require(
            len(means) >= 2, "bootstrap-refusal", "Fewer than two bootstrap fits converged", failures=failures
        )
        mean_interval = np.quantile(means, [0.025, 0.975], axis=0)
        width = mean_interval[1] - mean_interval[0]
        weak = bool(np.any(width > (self.lag_bins_ - 1) / 2)) if self.lag_bins_ > 1 else False
        identification = self.fit_result_.diagnostics["identification"]
        identification["bootstrap_requested"] = n_bootstrap
        identification["bootstrap_successful"] = len(means)
        identification["bootstrap_status"] = (
            "complete"
            if n_bootstrap == 200 and len(means) == 200
            else "exploratory-budget"
            if n_bootstrap < 200
            else "partial-refits"
        )
        identification["bootstrap_mean_lag_interval_95"] = mean_interval
        if weak:
            identification["identified"] = False
            if "bootstrap-mean-lag-ambiguity" not in identification["reasons"]:
                identification["reasons"].append("bootstrap-mean-lag-ambiguity")
            self.fit_result_.status = "partial"
        return NumericalResult(
            dict(
                kernel_mean_lag_interval_95=mean_interval,
                prediction_mean=np.mean(predictions, axis=0),
                prediction_std=np.std(predictions, axis=0, ddof=1),
            ),
            dict(
                requested=n_bootstrap,
                successful=len(means),
                failures=failures,
                seed=seed,
                blocks=unique,
                draw_sha256=draw_digests,
                mean_lag_samples=np.asarray(means),
                weak_identification=weak,
                frozen_parameters=self.get_params(),
                uncertainty_scope="training-block diagnostic; no universal coverage theorem",
            ),
            self.metadata_["source_ids"],
            status="available" if n_bootstrap == 200 and len(means) == 200 else "partial",
        )

    def profile_mean_lag(self, X, Y, *, regime, grid=None, **fit_kwargs):
        """Constrained training objective profile, never a likelihood interval."""
        require(hasattr(self, "fit_result_"), "not-fitted", "Profile requires the selected converged fit")
        self._check_diagnostic_inputs(X, Y, fit_kwargs)
        require(
            str(regime) in self.regimes_, "unseen-regime", "Only a fitted available regime can be profiled"
        )
        points = np.linspace(0, self.lag_bins_ - 1, 13) if grid is None else array(grid, "grid", 1)
        if self.lag_bins_ == 1:
            points = np.array([0.0])
        require(
            len(points) == (1 if self.lag_bins_ == 1 else 13)
            and np.all((points >= 0) & (points <= self.lag_bins_ - 1))
            and np.allclose(points, np.linspace(0, self.lag_bins_ - 1, len(points)), rtol=0, atol=1e-12)
            and (self.lag_bins_ == 1 or len(np.unique(points)) == 13),
            "profile-grid",
            "The predeclared profile has 13 admissible mean-lag points",
        )
        rows = []
        r = self.regimes_.index(str(regime))
        for mean in points:
            model = type(self)(**self.get_params())
            model._profile_constraint = (r, float(mean)) if self.lag_bins_ > 1 else None
            try:
                model.fit(X, Y, **fit_kwargs)
                value = model.fit_result_.diagnostics["objective"]
                rows.append(
                    dict(
                        mean_lag_bins=float(mean),
                        objective=value,
                        objective_increase=value - self.fit_result_.diagnostics["objective"],
                        status="converged",
                    )
                )
            except ScientificRefusal as exc:
                rows.append(
                    dict(
                        mean_lag_bins=float(mean),
                        objective=None,
                        objective_increase=None,
                        status="refused",
                        refusal=exc.to_dict(),
                    )
                )
        complete = all(row["status"] == "converged" for row in rows)
        identification = self.fit_result_.diagnostics["identification"]
        by_regime = identification.setdefault("profile_by_regime", {})
        by_regime[str(regime)] = "complete" if complete else "partial-refits"
        identification["profile_status"] = (
            "complete" if all(by_regime.get(r) == "complete" for r in self.regimes_) else "partial-refits"
        )
        return NumericalResult(
            rows,
            dict(
                regime=str(regime),
                frozen_parameters=self.get_params(),
                interpretation="training objective increase; not a likelihood confidence interval",
            ),
            self.metadata_["source_ids"],
            status="available" if complete else "partial",
        )
