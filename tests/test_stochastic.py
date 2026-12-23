"""``abspack.stochastic``: systems with a random right-hand side, against NumPy."""

import numpy as np
import pytest

import abspack

rng = np.random.default_rng(1)


def spd(k):
    F = rng.standard_normal((k, k))
    return F @ F.T + np.eye(k)


@pytest.mark.parametrize("m, n, r", [(4, 9, 4), (6, 6, 6), (8, 10, 5), (10, 4, 4)])
def test_minimum_variance(m, n, r):
    # rank r; b and its covariance lie in the range of A, so that the system has solutions
    A = rng.standard_normal((m, r)) @ rng.standard_normal((r, n))
    S = A @ spd(n) @ A.T
    b = A @ rng.standard_normal(n)
    mu, C = rng.standard_normal(n), spd(n)
    res = abspack.stochastic(A, b, S, x_mean=mu, x_cov=C)
    P = np.linalg.pinv(A, rcond=1e-10)
    M = np.eye(n) - P @ A
    assert res.rank == r
    assert np.allclose(res.x, mu - P @ (A @ mu - b), atol=1e-8)
    assert np.allclose(res.cov, M @ C @ M.T + P @ S @ P.T, atol=1e-7 * np.abs(S).max())
    # one outcome: x = x1 - G (A x1 - b) solves the system
    x1, eta = rng.standard_normal(n), A @ rng.standard_normal(n)
    assert np.allclose(A @ (x1 - res.G @ (A @ x1 - eta)), eta, atol=1e-8)


def test_conditional():
    A, b = rng.standard_normal((3, 7)), rng.standard_normal(3)
    mu, C = rng.standard_normal(7), 1e-9 * spd(7)  # small units: the rank must not depend on them
    res = abspack.stochastic(A, b, x_mean=mu, x_cov=C, conditional=True)
    K = C @ A.T @ np.linalg.inv(A @ C @ A.T)
    assert res.rank == 3
    assert np.allclose(res.x, mu + K @ (b - A @ mu))
    assert np.allclose(res.cov, C - K @ A @ C, atol=1e-20)


def test_no_solution_and_wrong_input():
    with pytest.raises(abspack.IncompatibleError):
        abspack.stochastic([[1, 1], [1, 1]], [2, 2], np.eye(2))
    assert abspack.stochastic([[1, 1], [1, 1]], [2, 2]).rank == 1
    with pytest.raises(ValueError):
        abspack.stochastic([[1, 1]], [2], conditional=True)
    with pytest.raises(ValueError):
        abspack.stochastic([[1, 1]], [2], [[-1]])
    with pytest.raises(ValueError):
        abspack.stochastic([[1, 1]], [2], x_cov=[[1, 1], [0, 1]])
