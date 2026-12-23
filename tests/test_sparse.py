"""Sparse matrices and iterative methods, compared with NumPy and SciPy."""

import numpy as np
import pytest

import abspack

sp = pytest.importorskip("scipy.sparse")
linalg = pytest.importorskip("scipy.sparse.linalg")

SQUARE = ["gmres", "lsqr", "craig", "abs-gmres", "abs-lsqr", "abs-craig"]
FORWARD = {"cg", "abs-cg", "gmres"}  # methods that never use the transposed matrix


@pytest.fixture
def rng():
    return np.random.default_rng(20261223)


def tridiagonal(n, skew=0.0):
    return sp.diags([-1.0 - skew, 2.5, -1.0 + skew], [-1, 0, 1], shape=(n, n))


@pytest.mark.parametrize("convert", [sp.csr_matrix, sp.csc_matrix, sp.coo_matrix, sp.csr_array, lambda A: A.toarray()])
@pytest.mark.parametrize("pivoting", ["sparse", "largest"])
def test_solve(rng, convert, pivoting):
    A = tridiagonal(200, 0.3)
    x0 = rng.standard_normal(200)
    x, rank = abspack.sparse_solve(convert(A), A @ x0, pivoting=pivoting)
    assert rank == 200
    np.testing.assert_allclose(x, x0, atol=1e-10)


@pytest.mark.parametrize("m, n", [(30, 50), (50, 30), (40, 40), (1, 5), (5, 1)])
def test_solve_any_rank(rng, m, n):
    for _ in range(20):
        A = sp.csr_matrix(rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.05))
        b = A @ rng.standard_normal(n)
        x, rank = abspack.sparse_solve(A, b)
        assert rank == np.linalg.matrix_rank(A.toarray())
        np.testing.assert_allclose(A @ x, b, atol=1e-9)


def test_solve_repeated_entries_and_empty():
    A = sp.coo_matrix(([1.0, 2.0, 4.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2)).tocsr(copy=True)
    np.testing.assert_allclose(abspack.sparse_solve(A, [3, 4]).x, [1, 1])
    x, rank = abspack.sparse_solve(sp.csr_matrix((2, 3)), [0, 0])
    assert rank == 0 and not x.any()


def test_solve_errors():
    with pytest.raises(abspack.IncompatibleError) as caught:
        abspack.sparse_solve(sp.csr_matrix([[1.0, 1], [2, 2]]), [1, 3])
    assert caught.value.result is None
    with pytest.raises(ValueError, match="b must have 2"):
        abspack.sparse_solve(sp.eye(2), [1, 2, 3])
    with pytest.raises(ValueError, match="pivoting must be one of"):
        abspack.sparse_solve(sp.eye(2), [1, 2], pivoting="none")
    with pytest.raises(ValueError, match="A contains NaN"):
        abspack.sparse_solve(sp.csr_matrix([[np.nan]]), [1])
    with pytest.raises(TypeError, match="real"):
        abspack.sparse_solve(sp.csr_matrix([[1j]]), [1])


@pytest.mark.parametrize("method", ["cg", "abs-cg", *SQUARE])
def test_krylov(rng, method):
    A = tridiagonal(80, 0 if "cg" in method else 0.4).tocsr()
    x0 = rng.standard_normal(80)
    b = A @ x0
    r = abspack.krylov(A, b, method, tol=1e-12)
    np.testing.assert_allclose(r.x, x0, atol=1e-10)
    assert r.residual <= 1e-11 and len(r.history) == r.iterations + 1 and r.history[0] == 1

    used = set()

    def forward(x):
        used.add("A")
        return A @ x

    def backward(x):
        used.add("A'")
        return A.T @ x

    operator = linalg.LinearOperator(A.shape, matvec=forward, rmatvec=backward, dtype=float)
    used.clear()
    same = abspack.krylov(operator, b, method, tol=1e-12)
    np.testing.assert_allclose(same.x, r.x, atol=1e-11)
    assert used == ({"A"} if method in FORWARD else {"A", "A'"})


@pytest.mark.parametrize("method", ["lsqr", "abs-lsqr"])
def test_least_squares(rng, method):
    A, b = rng.standard_normal((60, 20)), rng.standard_normal(60)
    x = abspack.krylov(A, b, method, tol=1e-12).x
    np.testing.assert_allclose(x, np.linalg.lstsq(A, b, rcond=None)[0], atol=1e-10)


@pytest.mark.parametrize("method", ["craig", "abs-craig"])
def test_minimum_norm(rng, method):
    A, b = rng.standard_normal((20, 60)), rng.standard_normal(20)
    x = abspack.krylov(A, b, method, tol=1e-12).x
    np.testing.assert_allclose(x, np.linalg.lstsq(A, b, rcond=None)[0], atol=1e-10)


def test_reorthogonalisation():
    """On an ill-conditioned matrix it saves iterations, as the ABS form does."""
    d = np.geomspace(1e-6, 1, 60)
    A, b = np.diag(d), np.ones(60)
    options = {"tol": 1e-8, "max_iter": 5000}
    plain = abspack.krylov(A, b, "cg", **options).iterations
    full = abspack.krylov(A, b, "cg", reorthogonalize=True, **options).iterations
    assert full <= 60 < plain and abspack.krylov(A, b, "abs-cg", **options).iterations <= 61
    assert abspack.krylov(A, b, "cg", reorthogonalize=10, **options).residual <= 1e-7


def test_krylov_errors(rng):
    A = tridiagonal(50)
    b = rng.standard_normal(50)
    with pytest.raises(abspack.NotConvergedError) as caught:
        abspack.krylov(A, b, "cg", max_iter=3)
    assert caught.value.result.iterations == 3 and 0 < caught.value.result.residual < 1
    with pytest.raises(abspack.NotPositiveDefiniteError):
        abspack.krylov(np.diag([1.0, -1.0]), [1, 1], "cg")
    for arguments, message in [
        ({"method": "bicg"}, "method must be one of"),
        ({"method": "cg", "restart": 3}, "no restart"),
        ({"method": "gmres", "reorthogonalize": True}, "only for"),
        ({"method": "cg", "tol": 0}, "positive"),
    ]:
        with pytest.raises(ValueError, match=message):
            abspack.krylov(A, b, **arguments)
    with pytest.raises(ValueError, match="square matrix, not 2 x 3"):
        abspack.krylov(np.ones((2, 3)), [1, 1], "gmres")


def test_operator_errors():
    class Broken:
        shape = 3, 3

        def matvec(self, x):
            raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        abspack.krylov(Broken(), [1, 1, 1], "cg")
    short = linalg.aslinearoperator(np.eye(3))
    short.matvec = lambda x: x[:2]
    with pytest.raises(ValueError, match="matvec must have 3 elements"):
        abspack.krylov(short, [1, 1, 1], "cg")


def test_kkt(rng):
    n, k = 120, 6
    G = tridiagonal(n).tocsc()
    C = sp.csr_matrix(rng.standard_normal((k, n)) * (rng.random((k, n)) < 0.2))
    g, c = rng.standard_normal(n), rng.standard_normal(k)
    expected = abspack.kkt(G.toarray(), g, C.toarray(), c)
    r = abspack.sparse_kkt(G, g, C, c, tol=1e-12)
    np.testing.assert_allclose(r.x, expected.x, atol=1e-9)
    np.testing.assert_allclose(r.multipliers, expected.multipliers, atol=1e-8)
    assert r.rank == k and r.iterations > 0
    free = abspack.sparse_kkt(G, g)
    np.testing.assert_allclose(G @ free.x, g, atol=1e-8)
    assert free.multipliers.size == 0


def test_kkt_errors():
    eye = sp.eye(3)
    with pytest.raises(abspack.IncompatibleError):
        abspack.sparse_kkt(eye, [0, 0, 0], [[1, 1, 1], [1, 1, 1]], [1, 2])
    with pytest.raises(abspack.NotPositiveDefiniteError):
        abspack.sparse_kkt(-eye, [1, 2, 3])
    with pytest.raises(ValueError, match="symmetric"):
        abspack.sparse_kkt([[1, 1], [0, 1]], [1, 1])
    with pytest.raises(ValueError, match="together"):
        abspack.sparse_kkt(eye, [1, 1, 1], C=[[1, 1, 1]])
    with pytest.raises(ValueError, match="3 columns"):
        abspack.sparse_kkt(eye, [1, 1, 1], [[1, 1]], [1])
