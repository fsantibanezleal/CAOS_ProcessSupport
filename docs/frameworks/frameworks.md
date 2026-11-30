# Numerical frameworks

The reusable core uses NumPy arrays and SciPy numerical routines. Optional spatial interpolation calls PyKrige 1.7.3. It does not substitute an IDW estimate when a kriging engine is missing, and it does not label a linear surrogate as a neural network. Exact versions exercised by the local suite appear in the test requirements. Public dependency ranges permit independent installation; reproducing a study requires its complete environment lock.

## Least squares and constrained blocks

The response step in transport regression forms an augmented uncertainty-weighted least-squares system. [SciPy's `lstsq`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html) solves that system directly using the SVD driver. Observation residuals are normalized by their count and declared physical uncertainty. Ridge rows exclude the intercept. Available balance rows use their own uncertainty and normalization. No explicit inverse of a normal matrix is formed.

For fixed response coefficients, each regime's kernel is optimized with [SciPy SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html), nonnegative bounds, an exact sum-to-one equality and an analytic objective gradient. The declared budget is 200 solver iterations, with ftol 1e-10. A feasible nonincreasing block is accepted; otherwise the previous feasible state remains diagnostic and the failed block cannot become a convergence claim. Alternation requires the separate parameter and objective criteria for three successive iterations.

The physical reference fits use bounded `scipy.optimize.least_squares`. Their success flags, rank, condition and evaluation counts are part of the result. Changing the optimizer does not waive physical input checks. A low residual alone is insufficient evidence when parameters are unidentifiable.

## PyKrige dimensions and covariance

The [two-dimensional API](https://geostat-framework.readthedocs.io/projects/pykrige/en/stable/generated/pykrige.ok.OrdinaryKriging.html) and [three-dimensional API](https://geostat-framework.readthedocs.io/projects/pykrige/en/stable/generated/pykrige.ok3d.OrdinaryKriging3D.html) are distinct adapters. Every coordinate axis is passed to the matching real engine. Fitting a variogram uses only the caller's supplied training observations. Published coordinates with no metric meaning are refused; a documented common local metre frame is retained with its geographic limitations.

The engine uses exact observations and no pseudo-inverse. Matching coincident observations are explicitly grouped; conflicting coordinates require a different declared replicate/noise model. The adapter independently checks the ordinary mean constraint using the fitted variogram. The numerical variance remains conditional on that model, without an invented uncertainty claim for geological domain mismatch or authored geometry.

## Building and consuming

The distribution uses setuptools and the standard [PyPA build frontend](https://pypi.org/project/build/). A local build produces both source distribution and wheel in a caller-configured external directory. A clean consumer must import the installed wheel outside the source checkout, run an independent numerical calculation and round-trip fitted state. Those tests establish package usability; they do not constitute publishing or a release. Setuptools includes the wheel-building command itself, so the separate wheel manipulation CLI is unnecessary, as the [wheel project's documentation](https://pypi.org/project/wheel/) explains.
