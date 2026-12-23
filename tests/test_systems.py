"""Linear systems, least squares, rank and null space, compared with NumPy."""

import numpy as np
import pytest

import abspack

SHAPES = [(1, 1), (5, 5), (90, 90), (120, 50), (50, 120), (200, 3), (3, 200)]


@pytest.fixture
def rng():
    return np.random.default_rng(20261223)


def low_rank(rng, m, n, r):
    """Random m x n matrix of rank r."""
    return rng.standard_normal((m, r)) @ rng.standard_normal((r, n))


@pytest.mark.parametrize("m, n", SHAPES)
@pytest.mark.parametrize("columns", [None, 1, 4])
def test_full_rank(rng, m, n, columns):
    A = rng.standard_normal((m, n))
    shape = (n,) if columns is None else (n, columns)
    b = A @ rng.standard_normal(shape)  # compatible by construction
    best = np.linalg.lstsq(A, b, rcond=None)[0]  # NumPy gives the minimum norm solution

    basic, small, fit = abspack.solve(A, b), abspack.minnorm(A, b), abspack.lstsq(A, b)
    for result in (basic, small, fit):
        assert result.rank == min(m, n)
        assert result.x.shape == shape
        np.testing.assert_allclose(A @ result.x, b, atol=1e-9)
    np.testing.assert_allclose(small.x, best, atol=1e-8)
    np.testing.assert_allclose(fit.x, best, atol=1e-8)


def test_basic_solution_has_zeros(rng):
    A = rng.standard_normal((4, 10))
    x, rank = abspack.solve(A, rng.standard_normal(4))
    assert rank == 4 and np.count_nonzero(x) <= 4


@pytest.mark.parametrize("m, n, r", [(30, 30, 7), (60, 20, 12), (20, 60, 12), (150, 150, 100)])
def test_rank_deficient(rng, m, n, r):
    A = low_rank(rng, m, n, r)
    b = A @ rng.standard_normal(n)
    for f in (abspack.solve, abspack.minnorm):
        x, rank = f(A, b)
        assert rank == r
        np.testing.assert_allclose(A @ x, b, atol=1e-7)
    # Not numpy.linalg.pinv: its default cutoff, 1e-15, takes rounding noise for rank on the largest case.
    np.testing.assert_allclose(abspack.minnorm(A, b).x, np.linalg.lstsq(A, b, rcond=None)[0], atol=1e-7)

    noisy = rng.standard_normal(m)  # not in the range of A: only a best fit exists
    fit = abspack.lstsq(A, noisy)
    assert fit.rank == r
    np.testing.assert_allclose(fit.x, np.linalg.lstsq(A, noisy, rcond=None)[0], atol=1e-7)
    for f in (abspack.solve, abspack.minnorm):  # and the contradiction does not pass for a solution
        with pytest.raises(abspack.IncompatibleError):
            f(A, noisy)

    Z = abspack.nullspace(A)
    assert abspack.rank(A) == r and Z.shape == (n, n - r)
    np.testing.assert_allclose(A @ Z, 0, atol=1e-8)
    assert np.linalg.matrix_rank(Z) == n - r


def test_incompatible():
    A = [[1, 1, 1], [2, 2, 2], [1, -1, 0]]
    for f in (abspack.solve, abspack.minnorm):
        with pytest.raises(abspack.IncompatibleError, match="incompatible") as caught:
            f(A, [3, 7, 0])
        x, rank = caught.value.result
        assert rank == 2 and x[0] == pytest.approx(x[1])  # the independent equation x0 - x1 = 0 holds
    with pytest.raises(np.linalg.LinAlgError):  # it is also an error of NumPy
        abspack.solve(A, [3, 7, 0])
    # With several right-hand sides one that is incompatible is enough.
    with pytest.raises(abspack.IncompatibleError):
        abspack.solve(A, np.array([[3, 3], [6, 7], [0, 0]]))


def test_tolerances():
    A = np.array([[1.0, 0.0], [1.0, 1e-6]])
    assert abspack.rank(A) == 2
    assert abspack.rank(A, dep_tol=1e-3) == 1
    b = [1.0, 1.0001]
    assert abspack.solve(A, b, dep_tol=1e-3, res_tol=1e-2).rank == 1
    with pytest.raises(abspack.IncompatibleError):
        abspack.solve(A, b, dep_tol=1e-3)
    assert abspack.lstsq(A, b, dep_tol=0).rank == 2


# ---- how arrays are passed ----------------------------------------------------------------------


def test_any_memory_layout(rng):
    A, b = rng.standard_normal((40, 40)), rng.standard_normal((40, 3))
    expected = np.linalg.solve(A, b)
    big = np.zeros((80, 120))
    big[::2, ::-3] = A
    b_swapped = b.astype(">f8")
    for M in (A, np.asfortranarray(A), big[::2, ::-3], A.T.copy().T):
        for B in (b, np.asfortranarray(b), b_swapped):
            np.testing.assert_allclose(abspack.solve(M, B).x, expected, atol=1e-10)


def test_inputs_are_not_modified(rng):
    A, b = np.asfortranarray(rng.standard_normal((20, 30))), rng.standard_normal(20)
    A.flags.writeable = b.flags.writeable = False
    A0, b0 = A.copy(), b.copy()
    for f in (abspack.solve, abspack.minnorm, abspack.lstsq):
        x = f(A, b).x
        x[:] = 0  # the result belongs to the caller
    abspack.nullspace(A)
    assert (A == A0).all() and (b == b0).all()


def test_other_types():
    for A in ([[2, 1], [1, -1]], np.array([[2, 1], [1, -1]], dtype=np.int8), np.float32([[2, 1], [1, -1]])):
        x, rank = abspack.solve(A, (5, 1))
        assert x.dtype == np.float64 and rank == 2 and isinstance(rank, int)
        np.testing.assert_allclose(x, [2, 1], atol=1e-14)


@pytest.mark.parametrize("m, n", [(0, 0), (0, 3), (3, 0)])
def test_empty(m, n):
    A = np.empty((m, n))
    for f in (abspack.solve, abspack.minnorm, abspack.lstsq):
        x, rank = f(A, np.zeros(m))
        assert x.shape == (n,) and rank == 0 and not x.any()
        assert f(A, np.zeros((m, 0))).x.shape == (n, 0)
    np.testing.assert_array_equal(abs(abspack.nullspace(A)), np.eye(n))


def test_wrong_arguments():
    I = np.eye(2)
    for f in (abspack.solve, abspack.minnorm, abspack.lstsq):
        with pytest.raises(ValueError, match="A must have 2 dimensions"):
            f([1, 2], [1, 2])
        with pytest.raises(ValueError, match="b must have 2 elements, not 3"):
            f(I, [1, 2, 3])
        with pytest.raises(ValueError, match="b must have 2 rows, not 1"):
            f(I, [[1, 2]])
        with pytest.raises(ValueError, match="A contains NaN"):
            f([[1, np.nan], [0, 1]], [1, 2])
        with pytest.raises(ValueError, match="b contains NaN or inf"):
            f(I, [1, np.inf])
        with pytest.raises(TypeError):
            f(I, ["1", "2"])
        with pytest.raises(ValueError, match="dep_tol"):
            f(I, [1, 2], dep_tol=-1)


# ---- other types of number ----------------------------------------------------------------------

TYPES = [np.float32, np.complex64, np.complex128]


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("m, n, r", [(1, 1, 1), (70, 70, 70), (90, 40, 40), (40, 90, 40), (60, 50, 20)])
@pytest.mark.parametrize("columns", [None, 3])
def test_types(rng, dtype, m, n, r, columns):
    def random(*shape):
        x = rng.standard_normal(shape)
        return x + 1j * rng.standard_normal(shape) if np.dtype(dtype).kind == "c" else x

    # Condition number below 10 in the null space's complement: single precision is then enough to judge the rank.
    U, V = np.linalg.qr(random(m, r))[0], np.linalg.qr(random(n, r))[0]
    A = (U * np.linspace(1, 5, r)) @ V.conj().T
    size = () if columns is None else (columns,)
    b = A @ random(n, *size)
    small = 1e-9 if dtype is np.complex128 else 1e-2
    best = np.linalg.lstsq(A, b, rcond=1e-10)[0]
    for f in (abspack.solve, abspack.minnorm, abspack.lstsq):
        x, rank = f(A, b, dtype=dtype)
        assert x.dtype == dtype and x.shape == (n, *size) and rank == r
        np.testing.assert_allclose(A @ x, b, atol=small)
        if f is not abspack.solve:
            np.testing.assert_allclose(x, best, atol=small)
    noisy = random(m, *size)
    x = abspack.lstsq(A, noisy, dtype=dtype).x
    np.testing.assert_allclose(x, np.linalg.lstsq(A, noisy, rcond=1e-10)[0], atol=small)
    if r < m:
        with pytest.raises(abspack.IncompatibleError):
            abspack.solve(A, noisy, dtype=dtype)

    Z = abspack.nullspace(A, dtype=dtype)
    assert Z.dtype == dtype and Z.shape == (n, n - r) and abspack.rank(A, dtype=dtype) == r
    np.testing.assert_allclose(A @ Z, 0, atol=small)  # nothing is conjugated


def test_choice_of_type():
    I = np.eye(2)
    for f in (abspack.solve, abspack.minnorm, abspack.lstsq):
        # Double precision unless it is asked otherwise; complex if one of the two arguments is.
        np.testing.assert_allclose(f(I, [1j, 2]).x, [1j, 2])
        np.testing.assert_allclose(f(1j * I, [1, 2]).x, [-1j, -2j])
        assert f(np.complex64(I), [1, 2]).x.dtype == np.complex128
        assert f(np.float32(I), [1, 2]).x.dtype == np.float64
        assert f(I, [1, 2], dtype="complex64").x.dtype == np.complex64
        with pytest.raises(TypeError, match="real numbers"):  # not silently truncated to the real part
            f(I * 1j, [1, 2], dtype=float)
        with pytest.raises(ValueError, match="dtype must be"):
            f(I, [1, 2], dtype=int)
        with pytest.raises(ValueError, match="too large for float32"):
            f(1e200 * I, [1, 2], dtype=np.float32)
        with pytest.raises(ValueError, match="A contains NaN"):
            f([[1j, np.nan], [0, 1]], [1, 2])
    assert abspack.nullspace([[1, 1j]]).dtype == np.complex128
    # A real matrix with this condition number has full rank only in double precision.
    A = [[1, 1], [1, 1 + 1e-6]]
    assert abspack.rank(A) == 2 and abspack.rank(A, dtype=np.float32) == 1
    # The other functions are for real numbers.
    with pytest.raises(TypeError, match="complex"):
        abspack.lstsq_refined(I * 1j, [1, 2])
    with pytest.raises(TypeError, match="complex"):
        abspack.kkt(I * 1j, [1, 2])


def hilbert(n):
    """Hilbert matrix multiplied by the least common multiple of its denominators: integers, exact in a double."""
    i = np.arange(1, n + 1)
    return np.lcm.reduce(np.arange(1, 2 * n)) // (i[:, None] + i - 1)


@pytest.mark.parametrize("n", [4, 8, 10])  # condition numbers 1.6e4, 1.5e10, 1.6e13
def test_refined_is_exact(rng, n):
    H, x = hilbert(n), rng.integers(1, 9, (n, 2))
    noise = rng.integers(-1000, 1000, (n, 2))
    # Square; least squares, with a residual orthogonal to the columns; minimum norm, with two equal halves.
    for A, b, exact in [
        (H, H @ x, x),
        (np.vstack([H, H]), np.vstack([H @ x + noise, H @ x - noise]), x),
        (np.hstack([H, H]), 2 * H @ x, np.vstack([x, x])),
    ]:
        fit = abspack.lstsq_refined(A, b)
        np.testing.assert_allclose(fit.x, exact, rtol=1e-15)
        assert fit.rank == n and fit.change.shape == (2,)
        plain = abspack.lstsq(A, b, dep_tol=1e-14).x
        error = np.linalg.norm(plain - exact, axis=0) / np.linalg.norm(exact, axis=0)
        assert (fit.change < 1000 * error).all() and (fit.change > error / 1000).all()


def test_refined_shapes_and_failures(rng):
    A, b = rng.standard_normal((30, 7)), rng.standard_normal(30)
    fit = abspack.lstsq_refined(A, b)
    assert fit.x.shape == (7,) and isinstance(fit.change, float) and fit.change < 1e-13
    np.testing.assert_allclose(fit.x, abspack.lstsq(A, b).x, atol=1e-13)
    singular = low_rank(rng, 30, 7, 5)
    with pytest.raises(abspack.NotConvergedError) as e:
        abspack.lstsq_refined(singular, b)
    assert e.value.result.rank == 5 and np.isnan(e.value.result.change)
    np.testing.assert_allclose(e.value.result.x, abspack.lstsq(singular, b).x, atol=1e-10)
