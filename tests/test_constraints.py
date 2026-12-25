"""Quadratic programming with inequalities, and systems of equations and inequalities."""

import numpy as np
import pytest

import abspack


def random_problem(rng, n=25, m=4, k=50):
    """Strictly convex, with a known point that satisfies all the constraints."""
    M = rng.standard_normal((n, n))
    A, C, inside = rng.standard_normal((m, n)), rng.standard_normal((k, n)), rng.standard_normal(n)
    return M.T @ M + np.eye(n), 50 * rng.standard_normal(n), A, A @ inside, C, C @ inside + 0.1


@pytest.mark.parametrize("seed", range(5))
def test_qp(seed):
    """The optimality conditions, which are sufficient because the problem is convex."""
    G, g, A, b, C, d = random_problem(np.random.default_rng(seed))
    copies = [M.copy() for M in (G, g, A, b, C, d)]
    x, y, z, iterations = abspack.qp(G, g, A, b, C, d)
    np.testing.assert_allclose(G @ x + A.T @ y + C.T @ z, g, atol=1e-9)
    np.testing.assert_allclose(A @ x, b, atol=1e-9)
    slack = d - C @ x
    assert slack.min() > -1e-9 and z.min() >= 0 and abs(slack * z).max() < 1e-8
    assert (z > 0).any() and iterations > 0
    assert all((old == new).all() for old, new in zip(copies, (G, g, A, b, C, d)))


def test_qp_without_inequalities_is_kkt():
    G, g, A, b, _, _ = random_problem(np.random.default_rng(6))
    ours, expected = abspack.qp(G, g, A, b), abspack.kkt(G, g, A, b)
    np.testing.assert_allclose(ours.x, expected.x, atol=1e-10)
    np.testing.assert_allclose(ours.y, expected.multipliers, atol=1e-9)
    assert ours.z.shape == (0,)
    np.testing.assert_allclose(abspack.qp(G, g).x, np.linalg.solve(G, g), atol=1e-10)


def test_qp_problems():
    with pytest.raises(abspack.IncompatibleError) as caught:
        abspack.qp(np.eye(1), [0], C=[[1], [-1]], d=[1, -3])
    assert caught.value.result is None
    with pytest.raises(abspack.NotPositiveDefiniteError):
        abspack.qp([[1, 0], [0, 0]], [1, 1])
    G, g, A, b, C, d = random_problem(np.random.default_rng(7))
    with pytest.raises(abspack.NotConvergedError) as caught:
        abspack.qp(G, g, A, b, C, d, max_iter=2)
    assert caught.value.result.x.shape == (25,) and caught.value.result.iterations == 2


def test_qp_wrong_arguments():
    with pytest.raises(ValueError, match="symmetric"):
        abspack.qp([[1, 2], [0, 1]], [1, 1])
    with pytest.raises(ValueError, match="C and d"):
        abspack.qp(np.eye(2), [1, 1], C=[[1, 1]])
    with pytest.raises(ValueError, match="A must have 2 columns"):
        abspack.qp(np.eye(2), [1, 1], [[1, 1, 1]], [1])
    with pytest.raises(ValueError, match="d contains NaN or infinity"):
        abspack.qp(np.eye(2), [1, 1], C=[[1, 1]], d=[np.inf])
    for keywords in ({"tol": 0}, {"max_iter": 0}, {"dep_tol": -1}):
        with pytest.raises(ValueError):
            abspack.qp(np.eye(2), [1, 1], **keywords)


@pytest.mark.parametrize("seed", range(5))
def test_feasible(seed):
    rng = np.random.default_rng(seed)
    _, _, A, b, C, d = random_problem(rng)
    x = abspack.feasible(A, b, C, d)
    np.testing.assert_allclose(A @ x, b, atol=1e-9)
    assert (C @ x - d).max() < 1e-8

    # One more inequality, against a combination of the constraints: now it is impossible.
    weights, free = rng.random(50), rng.standard_normal(4)
    C, d = np.vstack([C, -(weights @ C + free @ A)]), np.append(d, -(weights @ d + free @ b) - 1)
    with pytest.raises(abspack.IncompatibleError) as caught:
        abspack.feasible(A, b, C, d)
    y, z = caught.value.result
    np.testing.assert_allclose(A.T @ y + C.T @ z, 0, atol=1e-9)
    assert z.min() >= 0 and b @ y + d @ z == pytest.approx(-1)


def test_feasible_one_kind_of_constraint():
    np.testing.assert_allclose(abspack.feasible([[1, 1]], [2]).sum(), 2)
    assert abspack.feasible(C=[[1, 1]], d=[-3]).sum() <= -3 + 1e-9
    with pytest.raises(abspack.IncompatibleError) as caught:
        abspack.feasible([[1, 1], [2, 2]], [1, 3])
    np.testing.assert_allclose(caught.value.result.y @ [1, 3], -1)
    assert caught.value.result.z.shape == (0,)
    with pytest.raises(ValueError, match="give A and b"):
        abspack.feasible()
    with pytest.raises(ValueError, match="C must have 2 columns"):
        abspack.feasible([[1, 1]], [2], [[1]], [1])


def test_qp_sequence_gives_the_answers_of_qp():
    rng = np.random.default_rng(11)
    G, g, A, b, C, d = random_problem(rng)
    copies = [M.copy() for M in (G, A, C)]
    q = abspack.QpSequence(G, A, C)
    first = steps = steps_from_scratch = 0
    for i in range(20):
        r, s = q.solve(g, b, d), abspack.qp(G, g, A, b, C, d)
        for new, old in zip(r[:3], s[:3]):
            np.testing.assert_allclose(new, old, atol=1e-8)
        if i == 0:
            first = r.iterations, s.iterations
        else:
            steps, steps_from_scratch = steps + r.iterations, steps_from_scratch + s.iterations
        g, b, d = g + 0.1 * rng.standard_normal(25), b + 0.001 * rng.standard_normal(4), d + 0.001 * rng.standard_normal(50)
    assert first[0] == first[1]
    assert steps < steps_from_scratch / 3  # the point of the class
    assert all((old == new).all() for old, new in zip(copies, (G, A, C)))
    assert repr(q) == "<abspack.QpSequence, 25 unknowns, 4 equations, 50 inequalities>"


def test_qp_sequence_can_be_used_after_a_failure():
    q = abspack.QpSequence(np.eye(1), C=[[1], [-1]])
    assert q.solve([5], d=[1, 0]).x == pytest.approx([1])
    with pytest.raises(abspack.IncompatibleError) as caught:
        q.solve([0], d=[1, -3])
    assert caught.value.result is None
    assert q.solve([-5], d=[1, 0]).x == pytest.approx([0])
    with pytest.raises(ValueError, match="d contains NaN"):
        q.solve([0], d=[1, np.nan])

    G, g, A, b, C, d = random_problem(np.random.default_rng(7))
    with pytest.raises(abspack.NotConvergedError) as caught:
        abspack.QpSequence(G, A, C, max_iter=2).solve(g, b, d)
    assert caught.value.result.x.shape == (25,)


def test_qp_sequence_without_constraints_and_wrong_arguments():
    r = abspack.QpSequence([[2, 0], [0, 4]]).solve([2, 4])
    np.testing.assert_allclose(r.x, [1, 1])
    assert r.y.size == r.z.size == 0
    with pytest.raises(abspack.NotPositiveDefiniteError):
        abspack.QpSequence([[1, 0], [0, 0]])
    with pytest.raises(ValueError, match="C must have 2 columns"):
        abspack.QpSequence(np.eye(2), C=[[1, 1, 1]])
    for keywords in ({"tol": 0}, {"max_iter": 0}, {"dep_tol": -1}):
        with pytest.raises(ValueError):
            abspack.QpSequence(np.eye(2), **keywords)
    q = abspack.QpSequence(np.eye(2), A=[[1, 1]])
    with pytest.raises(ValueError, match="b is required"):
        q.solve([1, 1])
    with pytest.raises(ValueError, match="d must have 0 elements"):
        q.solve([1, 1], [1], [1])
