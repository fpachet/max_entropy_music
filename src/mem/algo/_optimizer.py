"""Shared optimizer for mean negative log pseudo-likelihood with L1 couplings."""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
from scipy.optimize import Bounds, minimize

from mem.algo import NDArrayFloat


def fit_parameters(
    data_loss_and_grad: Callable[[NDArrayFloat], tuple[float, NDArrayFloat]],
    *,
    q: int,
    k_max: int,
    penalty: float,
    max_iter: int,
    callback: Callable[[NDArrayFloat], None] | None = None,
) -> NDArrayFloat:
    """Return flat [h, J] parameters. The caller supplies the scaled penalty λ/M.

    For positive λ, write J = U - V with U,V >= 0. At an optimum at least one
    of each pair is zero, so sum(U + V) gives exactly the L1 norm of J. This
    makes the objective smooth even when an interaction vanishes. The q local
    fields stay unconstrained and unpenalized.
    """
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("The L1 penalty must be finite and nonnegative")

    size = k_max * q * q

    def unpack(x):
        if penalty == 0:
            return x
        return np.concatenate((x[:q], x[q : q + size] - x[q + size :]))

    def objective(x):
        loss, grad = data_loss_and_grad(unpack(x))
        if penalty == 0:
            return loss, grad
        return loss + penalty * x[q:].sum(), np.concatenate(
            (grad[:q], grad[q:] + penalty, -grad[q:] + penalty)
        )

    x0 = np.zeros(q + (2 * size if penalty else size))
    bounds = None
    if penalty:
        lower = np.zeros_like(x0)
        lower[:q] = -np.inf
        bounds = Bounds(lower, np.inf)

    result = minimize(
        objective,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        callback=(lambda x: callback(unpack(x))) if callback else None,
        options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-6},
    )
    if not (
        np.isfinite(result.fun)
        and np.isfinite(result.x).all()
        and np.isfinite(result.jac).all()
    ):
        raise RuntimeError("MaxEnt optimization returned non-finite values")
    if not result.success:
        message = (
            f"MaxEnt optimization stopped after {result.nit} "
            f"iteration{'s' if result.nit != 1 else ''}: {result.message}"
        )
        if result.status != 1:  # L-BFGS-B iteration or evaluation limit
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    return unpack(result.x)
