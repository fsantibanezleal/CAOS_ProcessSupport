"""Covariance-weighted affine reconciliation with optional physical inequalities."""

import numpy as np
from scipy.linalg import solve, cholesky, solve_triangular
from scipy.optimize import minimize
from ._validation import array, covariance as validate_covariance, require
from .results import NumericalResult, ScientificRefusal


def reconcile(
    measured,
    covariance,
    A,
    b,
    *,
    nonnegative=False,
    tolerance=1e-8,
    units=None,
    constraint_units=None,
    source_ids=(),
):
    y, matrix, target = array(measured, "measured", 1), array(A, "A", 2), array(b, "b", 1)
    cov = validate_covariance(covariance, len(y), "covariance", positive=True)
    require(matrix.shape == (len(target), len(y)), "shape", "Constraint dimensions do not match")
    require(np.linalg.matrix_rank(matrix) == len(target), "rank", "Constraint rows must be independent")
    require(0 < tolerance <= 1e-3, "tolerance", "Invalid solution tolerance")
    if units is not None:
        require(
            len(units) == len(y) and all(u and u != "unknown" for u in units),
            "unit-basis",
            "Declare every physical quantity unit",
        )
        if len(set(units)) > 1:
            require(
                constraint_units is not None and len(constraint_units) == len(target),
                "unit-basis",
                "Mixed quantity constraints need explicit scaled constraint units",
            )
    closure = matrix @ y - target
    middle = matrix @ cov @ matrix.T
    try:
        x = y - cov @ matrix.T @ solve(middle, closure, assume_a="pos")
    except np.linalg.LinAlgError as exc:
        raise ScientificRefusal("singular", "Affine reconciliation system is singular") from exc
    chol = cholesky(cov, lower=True)
    if nonnegative and np.any(x < 0):

        def objective(z):
            return float((z - y) @ solve(cov, z - y, assume_a="pos"))

        def gradient(z):
            return 2 * solve(cov, z - y, assume_a="pos")

        opt = minimize(
            objective,
            np.maximum(x, 0),
            jac=gradient,
            method="SLSQP",
            bounds=[(0, None)] * len(y),
            constraints=[dict(type="eq", fun=lambda z: matrix @ z - target, jac=lambda z: matrix)],
            options=dict(ftol=1e-12, maxiter=1000),
        )
        if not opt.success:
            raise ScientificRefusal(
                "infeasible-or-nonconverged",
                "Nonnegative reconciliation did not converge",
                details={"solver": opt.message},
            )
        x = opt.x
    residual = matrix @ x - target
    scale = max(1.0, float(np.linalg.norm(target)), float(np.linalg.norm(matrix) * np.linalg.norm(x)))
    require(
        np.max(np.abs(residual)) <= tolerance * scale,
        "infeasible",
        "Affine solution violates declared tolerance",
    )
    require(
        not nonnegative or np.all(x >= -tolerance),
        "negative-state",
        "Requested nonnegative solution is negative",
    )
    standardized = solve_triangular(chol, x - y, lower=True)
    whitened_closure = solve_triangular(cholesky(middle, lower=True), closure, lower=True)
    return NumericalResult(
        x,
        dict(
            unit_audit="abstract-unspecified"
            if units is None
            else "declared-units; material-basis-not-inferred",
            declared_units=units,
            declared_constraint_units=constraint_units,
            raw_closure=closure,
            closure_residual=residual,
            standardized_residuals=standardized,
            weighted_residual=float(standardized @ standardized),
            raw_standardized_closure=whitened_closure,
            gross_error=bool(np.any(np.abs(whitened_closure) > 3)),
            solver="SLSQP" if nonnegative else "affine-Cholesky",
            tolerance=tolerance,
        ),
        source_ids,
    )
