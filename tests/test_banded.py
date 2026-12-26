"""Band matrices, compared with NumPy."""

import numpy as np
import pytest

import abspack


@pytest.fixture
def rng():
    return np.random.default_rng(20261226)


def random_bordered(rng, m, n, kl, ku, q, p):
    """The matrix, and its three parts as banded_solve wants them."""
    A = rng.uniform(-1, 1, (m, n))
    mb, nb = m - q, n - p
    ab = np.zeros((kl + ku + 1, nb))
    for i in range(mb):
        for j in range(nb):
            if i - kl <= j <= i + ku:
                ab[ku + i - j, j] = A[i, j]
            else:
                A[i, j] = 0
    return A, ab, A[:mb, nb:], A[mb:]


@pytest.mark.parametrize("m, n", [(30, 30), (20, 33), (33, 20), (1, 1), (4, 2)])
def test_solve(rng, m, n):
    for _ in range(20):
        kl, ku = rng.integers(0, 5, 2)
        q, p = rng.integers(0, min(m, 3) + 1), rng.integers(0, min(n, 3) + 1)
        A, ab, cols, rows = random_bordered(rng, m, n, kl, ku, q, p)
        b = A @ rng.standard_normal(n)
        x, rank = abspack.banded_solve((kl, ku), ab, b, cols, rows)
        np.testing.assert_allclose(A @ x, b, atol=1e-6 * (1 + np.abs(x).max()))
        assert rank <= min(m, n)
        # The rows one at a time: the same operations, so the same numbers.  What is outside the band does not count.
        y = abspack.banded_rows(lambda i: A[i] + (np.abs(np.arange(n) - i) > 40), b, (kl, ku), n, border_rows=q, border_cols=p)
        np.testing.assert_array_equal(x, y.x)


def test_singular_band():
    # Zero diagonal and an odd order: the tridiagonal part is singular, the whole matrix is not.
    n = 102
    ab = np.ones((3, n - 1))
    ab[1] = 0
    rng = np.random.default_rng(1)
    A = np.zeros((n, n))
    A[: n - 1, : n - 1] = np.eye(n - 1, k=1) + np.eye(n - 1, k=-1)
    A[:, -1] = rng.standard_normal(n)
    A[-1] = rng.standard_normal(n)
    x0 = rng.standard_normal(n)
    x, rank = abspack.banded_solve((1, 1), ab, A @ x0, A[:-1, -1:], A[-1:])
    assert rank == n
    np.testing.assert_allclose(x, x0, atol=1e-11)


def test_full_below():
    n = 300
    A = np.tril(np.random.default_rng(2).uniform(-1, 1, (n, n)) / 17, 1) + 3 * np.eye(n)
    x0 = np.linspace(-1, 1, n)
    calls = []

    def row(i):
        calls.append(i)
        return A[i, : i + 2]

    np.testing.assert_allclose(abspack.banded_rows(row, A @ x0, (n, 1)).x, x0, atol=1e-13)
    assert calls == list(range(n))


def test_errors():
    one = [[0, 1], [1, 1], [1, 0]]
    assert abspack.banded_solve((1, 1), one, [2, 2]).rank == 1
    with pytest.raises(abspack.IncompatibleError) as caught:
        abspack.banded_solve((1, 1), one, [2, 3])
    assert caught.value.result is None
    with pytest.raises(ValueError, match="pair"):
        abspack.banded_solve(3, one, [2, 2])
    with pytest.raises(ValueError, match="negative"):
        abspack.banded_solve((-1, 1), one, [2, 2])
    with pytest.raises(ValueError, match="ab must have kl"):
        abspack.banded_solve((1, 2), one, [2, 2])
    with pytest.raises(ValueError, match="last_cols must have 2 rows"):
        abspack.banded_solve((1, 1), one, [2, 2], [[1]])
    with pytest.raises(ValueError, match="last_rows must have 2 columns"):
        abspack.banded_solve((1, 1), one, [2, 2], None, [[1]])
    with pytest.raises(ValueError, match="last_rows has 2 rows"):
        abspack.banded_solve((1, 1), one, [2], None, [[1, 1], [1, 1]])
    with pytest.raises(ZeroDivisionError):
        abspack.banded_rows(lambda i: [1 / (i - 1)], [1, 1], (1, 1))
    with pytest.raises(ValueError, match="at most 2 numbers"):
        abspack.banded_rows(lambda i: [1, 2, 3], [1, 1], (1, 1))
    with pytest.raises(ValueError, match="larger than the matrix"):
        abspack.banded_rows(lambda i: [1], [1, 1], (1, 1), border_cols=3)
    with pytest.raises(abspack.NotConvergedError, match="row 1"):
        abspack.banded_rows(lambda i: [np.nan if i else 1], [1, 1], (1, 1))
    assert abspack.banded_rows(lambda i: [], [], (0, 0)).x.size == 0


@pytest.mark.parametrize("m, n", [(60, 25), (25, 60), (30, 30)])
@pytest.mark.parametrize("integer", [False, True])
def test_least_squares_and_minimum_norm(rng, m, n, integer):
    for _ in range(20):
        A = np.zeros((m, n))
        for i in range(m):  # a staircase; of integers, often of deficient rank
            first = i * n // m
            values = rng.uniform(-1.4, 1.4, min(4, n - first))
            A[i, first : first + 4] = np.round(values) if integer else values
        if not integer and np.linalg.cond(A) > 1e4:
            continue
        b = rng.standard_normal(m)
        rank = np.linalg.matrix_rank(A, tol=1e-10)
        r = abspack.sparse_lstsq(A, b)
        assert r.rank == rank
        np.testing.assert_allclose(r.x, np.linalg.pinv(A, rcond=1e-10) @ b, atol=1e-9 * (1 + np.abs(r.x).max()))
        np.testing.assert_allclose(r.residual, np.linalg.norm(A @ r.x - b), atol=1e-12 * (1 + np.abs(r.x).max()))
        c = A @ rng.standard_normal(n)
        x, rank_too = abspack.sparse_minnorm(A, c)
        assert rank_too == rank
        np.testing.assert_allclose(x, np.linalg.pinv(A, rcond=1e-10) @ c, atol=1e-9)


def test_direct_methods_with_scipy():
    sp = pytest.importorskip("scipy.sparse")
    A = sp.random_array((40, 15), density=0.2, rng=np.random.default_rng(3), format="coo")
    b = np.arange(40.0)
    np.testing.assert_allclose(abspack.sparse_lstsq(A, b).x, np.linalg.pinv(A.toarray()) @ b, atol=1e-10)
    with pytest.raises(abspack.IncompatibleError):
        abspack.sparse_minnorm(A, b)
    with pytest.raises(ValueError, match="b must have 40"):
        abspack.sparse_lstsq(A, b[1:])
