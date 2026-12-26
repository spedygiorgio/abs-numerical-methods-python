"""Sparse matrices and iterative methods, compared with NumPy and SciPy."""

import numpy as np
import pytest

import abspack

sp = pytest.importorskip("scipy.sparse")
linalg = pytest.importorskip("scipy.sparse.linalg")

SQUARE = ["gmres", "lsqr", "craig", "abs-gmres", "abs-lsqr", "abs-craig", "bicg"]
SYMMETRIC_ONLY = ["cg", "abs-cg", "fridman"]
FORWARD = {*SYMMETRIC_ONLY, "gmres"}  # methods that never use the transposed matrix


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


@pytest.mark.parametrize("method", [*SYMMETRIC_ONLY, *SQUARE])
def test_krylov(rng, method):
    A = tridiagonal(80, 0 if method in SYMMETRIC_ONLY else 0.4).tocsr()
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


def test_minimum_norm_ill_conditioned():
    """Singular values from 1 to 1e-8: ABS Craig must reach the tolerance, and with fewer than m extra iterations."""
    rng = np.random.default_rng(1)
    U, V = (np.linalg.qr(rng.standard_normal((n, 60)))[0] for n in (60, 90))
    A = U * np.geomspace(1, 1e-8, 60) @ V.T
    r = abspack.krylov(A, A @ (V @ rng.standard_normal(60)), "abs-craig", tol=1e-12)
    assert r.residual <= 1e-11 and r.iterations < 120


def test_reorthogonalisation():
    """On an ill-conditioned matrix it saves iterations, as the ABS form does."""
    d = np.geomspace(1e-6, 1, 60)
    A, b = np.diag(d), np.ones(60)
    options = {"tol": 1e-8, "max_iter": 5000}
    plain = abspack.krylov(A, b, "cg", **options).iterations
    full = abspack.krylov(A, b, "cg", reorthogonalize=True, **options).iterations
    assert full <= 60 < plain and abspack.krylov(A, b, "abs-cg", **options).iterations <= 61
    assert abspack.krylov(A, b, "cg", reorthogonalize=10, **options).residual <= 1e-7


def test_symmetric_indefinite(rng):
    """Eigenvalues of both signs: CG refuses, Fridman reduces the error at each step."""
    d = np.geomspace(0.01, 1, 80) * np.resize([1, -1], 80)
    Q = np.linalg.qr(rng.standard_normal((80, 80)))[0]
    A, x0 = Q * d @ Q.T, rng.standard_normal(80)
    A = (A + A.T) / 2
    b = A @ x0
    options = {"tol": 1e-11, "max_iter": 3000}
    with pytest.raises(abspack.NotPositiveDefiniteError):
        abspack.krylov(A, b, "cg", **options)
    plain = abspack.krylov(A, b, "fridman", **options)
    full = abspack.krylov(A, b, "fridman", reorthogonalize=True, **options)
    for r in (plain, full):
        np.testing.assert_allclose(r.x, x0, atol=1e-8)
    assert full.iterations <= 81 < plain.iterations


def test_bicg_breakdown():
    with pytest.raises(abspack.NotConvergedError, match="breakdown"):
        abspack.krylov([[0, 1], [-1, 0]], [1, 0], "bicg")


def test_krylov_errors(rng):
    A = tridiagonal(50)
    b = rng.standard_normal(50)
    with pytest.raises(abspack.NotConvergedError) as caught:
        abspack.krylov(A, b, "cg", max_iter=3)
    assert caught.value.result.iterations == 3 and 0 < caught.value.result.residual < 1
    with pytest.raises(abspack.NotPositiveDefiniteError):
        abspack.krylov(np.diag([1.0, -1.0]), [1, 1], "cg")
    for arguments, message in [
        ({"method": "minres"}, "method must be one of"),
        ({"method": "bicg", "restart": 3}, "no restart"),
        ({"method": "fridman", "restart": 3}, "no restart"),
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


SYMMETRIC = ["explicit", "least_change", "definite"]


@pytest.mark.parametrize("convert", [sp.csr_matrix, sp.csc_array, sp.coo_matrix, np.asarray])
@pytest.mark.parametrize("method", [*SYMMETRIC, "general"])
def test_secant(rng, method, convert):
    B = np.asarray(tridiagonal(50).todense())
    d = rng.standard_normal(50)
    d[::7] = 0
    y = (B + np.diag(rng.random(50))) @ d
    new = abspack.sparse_secant(convert(B), d, y, method)
    assert sp.issparse(new) == (convert is not np.asarray)
    if sp.issparse(new):
        assert type(new) is (sp.csr_array if convert is sp.csc_array else sp.csr_matrix)
        new = new.toarray()
    np.testing.assert_allclose(new @ d, y, atol=1e-12)
    assert not new[B == 0].any()
    if method != "general":
        np.testing.assert_array_equal(new, new.T)
    if method == "definite":
        assert np.linalg.eigvalsh(new).min() > 0


def test_secant_least_change(rng):
    """The nearest matrix, against a constrained least-squares problem in the elements of the upper triangle."""
    n = 6
    B = np.asarray(tridiagonal(n).todense())
    d, y = rng.standard_normal((2, n))
    upper = [(i, j) for i in range(n) for j in (i, i + 1) if j < n]
    equations = np.zeros((n, len(upper)))
    for k, (i, j) in enumerate(upper):
        equations[i, k] = d[j]
        equations[j, k] = d[i]
    weights = np.array([1.0 if i == j else 2.0 for i, j in upper])
    change = abspack.kkt(np.diag(weights), np.zeros(len(upper)), equations, y - B @ d).x
    new = abspack.sparse_secant(B, d, y, "least_change")
    np.testing.assert_allclose([new[p] - B[p] for p in upper], change, atol=1e-10)


def test_secant_general_rectangular(rng):
    B = sp.csr_matrix(rng.standard_normal((20, 30)) * (rng.random((20, 30)) < 0.3))
    d, y = rng.standard_normal(30), rng.standard_normal(20)
    np.testing.assert_allclose(abspack.sparse_secant(B, d, y, "general") @ d, y, atol=1e-12)


def test_secant_stored_zeros_and_fixed():
    row, col = [0, 0, 1, 1, 1, 2, 2], [0, 1, 1, 0, 2, 1, 2]
    B = sp.csr_matrix(([1.0, 0, 1, 0, 2, 2, 1], (row, col)), shape=(3, 3))
    d, y = [1, 0, -2], [1, 1, -1]
    before = B.toarray()
    assert abspack.sparse_secant(B, d, y).nnz == 7
    assert abspack.sparse_secant(B, d, y)[1, 0] != 0  # a stored zero may change
    fixed = np.zeros((3, 3), bool)
    fixed[0, 1] = fixed[1, 0] = True
    marks = sp.csr_matrix(fixed.astype(float))
    for f in (fixed, marks, marks.tocsc()):
        new = abspack.sparse_secant(B, d, y, fixed=f)
        assert new[1, 0] == new[0, 1] == 0
        np.testing.assert_allclose(new @ d, y, atol=1e-14)
    marks.data[:] = 0  # stored, but false
    assert abspack.sparse_secant(B, d, y, fixed=marks)[1, 0] != 0
    np.testing.assert_array_equal(B.toarray(), before)


def test_secant_repeated_entries():
    """Elements given twice are added, and the matrix of the user does not change."""
    B = sp.csr_matrix((np.array([1.0, 2, 4]), np.array([0, 0, 1]), np.array([0, 2, 3])), shape=(2, 2))
    new = abspack.sparse_secant(B, [1, 1], [5, 4])
    assert B.nnz == 3 and new.nnz == 2
    np.testing.assert_allclose(new.toarray(), np.diag([5, 4]))


def test_secant_errors():
    identity = sp.identity(2, format="csr")
    with pytest.raises(abspack.IncompatibleError, match="row 1 ") as caught:
        abspack.sparse_secant(identity, [1, 0], [3, 1])
    assert caught.value.result[0, 0] == pytest.approx(3)
    with pytest.raises(abspack.NotPositiveDefiniteError) as caught:
        abspack.sparse_secant(identity, [1, 1], [1, -3], "definite")
    np.testing.assert_allclose(caught.value.result.toarray(), np.diag([1, -3]))
    with pytest.raises(ValueError, match="symmetric"):
        abspack.sparse_secant([[1, 2], [3, 4]], [1, 1], [1, 1])
    with pytest.raises(ValueError, match="square"):
        abspack.sparse_secant([[1, 2]], [1, 1], [1])
    with pytest.raises(ValueError, match="method must be one of"):
        abspack.sparse_secant(identity, [1, 1], [1, 1], "bfgs")
    with pytest.raises(ValueError, match="shape of B"):
        abspack.sparse_secant(identity, [1, 1], [1, 1], fixed=[[1]])
    with pytest.raises(ValueError, match="d must have 2"):
        abspack.sparse_secant(identity, [1], [1, 1])


def engval(x):
    t = x[:-1] ** 2 + x[1:] ** 2
    return (t**2 - 4 * x[:-1] + 3).sum()


def engval_gradient(x):
    t = x[:-1] ** 2 + x[1:] ** 2
    g = np.zeros_like(x)
    g[:-1] += 4 * t * x[:-1] - 4
    g[1:] += 4 * t * x[1:]
    return g


@pytest.mark.parametrize("method", ["explicit", "least_change", "differences"])
def test_sparse_minimize(method):
    n, calls = 200, 0

    def counted(x):
        nonlocal calls
        calls += 1
        return engval(x)

    pattern = sp.diags([1.0, 1.0], [-1, 1], shape=(n, n))  # without the diagonal
    r = abspack.sparse_minimize(counted, np.full(n, 2.0), engval_gradient, pattern, method=method)
    assert r.evaluations == calls and r.iterations > 0 and r.value == engval(r.x)
    np.testing.assert_array_equal(r.gradient, engval_gradient(r.x))
    assert abs(r.gradient).max() <= 1e-7 * abs(engval_gradient(np.full(n, 2.0))).max()
    same = abspack.sparse_minimize(engval, np.full(n, 2.0), engval_gradient, pattern.toarray() != 0, method=method)
    np.testing.assert_array_equal(same.x, r.x)


def test_sparse_minimize_problems():
    x0, pattern = np.full(20, 2.0), sp.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(20, 20))
    with pytest.raises(abspack.NotConvergedError, match="max_iter") as caught:
        abspack.sparse_minimize(engval, x0, engval_gradient, pattern, max_iter=2)
    assert caught.value.result.value < engval(x0)
    with pytest.raises(abspack.NotConvergedError):  # no minimum
        abspack.sparse_minimize(lambda x: x.sum(), x0, np.ones_like, pattern)

    def broken(x):
        raise ZeroDivisionError("mine")

    with pytest.raises(ZeroDivisionError, match="mine"):
        abspack.sparse_minimize(broken, x0, engval_gradient, pattern)
    with pytest.raises(ZeroDivisionError, match="mine"):
        abspack.sparse_minimize(engval, x0, broken, pattern)
    with pytest.raises(ValueError, match="pattern must have shape"):
        abspack.sparse_minimize(engval, x0, engval_gradient, np.eye(3))
    with pytest.raises(ValueError, match="symmetric"):
        abspack.sparse_minimize(engval, x0, engval_gradient, np.triu(np.ones((20, 20))))
    with pytest.raises(ValueError, match="method must be one of"):
        abspack.sparse_minimize(engval, x0, engval_gradient, pattern, method="definite")

    def undefined(x):
        return x.sum() - np.log(x).sum() if (x > 0).all() else np.nan

    r = abspack.sparse_minimize(undefined, np.full(20, 10.0), lambda x: 1 - 1 / x, pattern)
    np.testing.assert_allclose(r.x, 1, atol=1e-6)
