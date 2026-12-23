"""Quadratic programming with equality constraints, and linear programming."""

import pickle

import numpy as np
import pytest

import abspack


def random_qp(rng, n=40, k=12):
    M = rng.standard_normal((n, n))
    return M.T @ M + np.eye(n), rng.standard_normal(n), rng.standard_normal((k, n)), rng.standard_normal(k)


def test_kkt():
    G, g, C, c = random_qp(np.random.default_rng(1))
    k = 12
    # The same solution from the whole system of optimality conditions.
    whole = np.block([[G, C.T], [C, np.zeros((k, k))]])
    expected = np.linalg.solve(whole, np.concatenate([g, c]))
    x, multipliers, rank = abspack.kkt(G, g, C, c)
    assert rank == k
    np.testing.assert_allclose(np.concatenate([x, multipliers]), expected, atol=1e-9)


def test_kkt_redundant_and_incompatible():
    G, g, C, c = random_qp(np.random.default_rng(2))
    x = abspack.kkt(G, g, C, c).x
    C2, c2 = np.vstack([C, 2 * C[1]]), np.append(c, 2 * c[1])
    result = abspack.kkt(G, g, C2, c2)
    assert result.rank == 12 and result.multipliers[-1] == 0
    np.testing.assert_allclose(result.x, x, atol=1e-10)
    c2[-1] += 1
    with pytest.raises(abspack.IncompatibleError) as caught:
        abspack.kkt(G, g, C2, c2)
    assert caught.value.result is None


def test_kkt_without_constraints():
    x, multipliers, rank = abspack.kkt([[2, 0], [0, 4]], [2, 4])
    np.testing.assert_allclose(x, [1, 1])  # minus sign: G x = g
    assert multipliers.shape == (0,) and rank == 0


def test_kkt_errors():
    with pytest.raises(abspack.SingularError):
        abspack.kkt(np.zeros((3, 3)), np.ones(3), [[1, 1, 1]], [1])
    with pytest.raises(ValueError, match="symmetric"):
        abspack.kkt([[1, 2], [0, 1]], [1, 1])
    with pytest.raises(ValueError, match="square"):
        abspack.kkt(np.ones((2, 3)), [1, 1])
    with pytest.raises(ValueError, match="together"):
        abspack.kkt(np.eye(2), [1, 1], [[1, 1]])
    with pytest.raises(ValueError, match="C must have 2 columns"):
        abspack.kkt(np.eye(2), [1, 1], [[1, 1, 1]], [1])


# Wyndor: maximise 3 x + 5 y with x <= 4, 2 y <= 12, 3 x + 2 y <= 18.  Solution (2, 6), value 36.
WYNDOR = ([[1, 0, 1, 0, 0], [0, 2, 0, 1, 0], [3, 2, 0, 0, 1]], [4, 12, 18], [-3, -5, 0, 0, 0])


def test_lp():
    x, y, objective, iterations = abspack.lp(*WYNDOR)
    np.testing.assert_allclose(x, [2, 6, 2, 0, 0], atol=1e-5)
    assert objective == pytest.approx(-36) and 0 < iterations < 100
    assert np.dot(WYNDOR[1], y) == pytest.approx(-36)  # duality


def test_lp_bounds():
    bounds = [np.inf, 5, np.inf, np.inf, np.inf]
    np.testing.assert_allclose(abspack.lp(*WYNDOR, bounds).x[:2], [8 / 3, 5], atol=1e-5)
    np.testing.assert_allclose(abspack.lp(*WYNDOR, upper=5).x[1], 5, atol=1e-5)  # the same bound for all
    for wrong in (0, [1, 1, 0, 1, 1], np.nan):
        with pytest.raises(ValueError, match="positive"):
            abspack.lp(*WYNDOR, wrong)
    with pytest.raises(ValueError, match="5 elements"):
        abspack.lp(*WYNDOR, [1, 2])


def test_lp_not_converged():
    with pytest.raises(abspack.NotConvergedError) as caught:
        abspack.lp(*WYNDOR, max_iter=1)
    assert caught.value.result.x.shape == (5,)


def test_lp_without_solution():
    """The proofs are those described in the documentation."""
    A, b, upper = np.array([[1.0, 1, 1], [1, -1, 0]]), np.array([9.0, 1]), np.array([2, np.inf, 3])
    with pytest.raises(abspack.IncompatibleError) as caught:  # the largest sum is 2 + 1 + 3
        abspack.lp(A, b, [1, 1, 1], upper)
    x, y, objective, _ = caught.value.result
    g = A.T @ y
    assert np.isnan(x).all() and objective == np.inf and g[1] <= 1e-9
    assert b @ y - 2 * max(g[0], 0) - 3 * max(g[2], 0) == pytest.approx(1)

    c = np.array([-1, 0, 0])
    with pytest.raises(abspack.UnboundedError) as caught:
        abspack.lp([[1, -1, 0]], [0], c, [np.inf, np.inf, 3])
    x, y, objective, _ = caught.value.result
    np.testing.assert_allclose(x, [1, 1, 0], atol=1e-9)
    assert np.isnan(y).all() and objective == -np.inf


def test_lp_wrong_arguments():
    for keywords in ({"tol": 0}, {"tol": np.nan}, {"max_iter": 0}):
        with pytest.raises(ValueError):
            abspack.lp(*WYNDOR, **keywords)
    with pytest.raises(ValueError, match="at least one"):
        abspack.lp(np.empty((0, 2)), [], [1, 1])


def test_errors_can_be_pickled():  # as multiprocessing does
    error = pickle.loads(pickle.dumps(abspack.IncompatibleError("message", 3)))
    assert str(error) == "message" and error.result == 3
