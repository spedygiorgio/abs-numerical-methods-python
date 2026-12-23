"""Integer systems and Hermite form.  All the comparisons are exact."""

import itertools

import numpy as np
import pytest

import abspack

REDUCTIONS = ["each step", "at end", "never"]


def exact(*arrays):
    """The same matrices with Python integers, whose products cannot overflow."""
    return [np.asarray(a).astype(object) for a in arrays]


def determinant(M):
    """Exact determinant, by Bareiss' elimination without fractions."""
    M, sign, previous = [list(map(int, row)) for row in M], 1, 1
    for k in range(len(M) - 1):
        pivot = next((i for i in range(k, len(M)) if M[i][k]), None)
        if pivot is None:
            return 0
        if pivot != k:
            M[k], M[pivot], sign = M[pivot], M[k], -sign
        for i in range(k + 1, len(M)):
            for j in range(k + 1, len(M)):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // previous
        previous = M[k][k]
    return sign * M[-1][-1]


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_all_the_solutions(reduction):
    """Against a search among all the vectors with small entries."""
    rng = np.random.default_rng(1)
    outcomes = set()
    for trial in range(60):
        A, b = rng.integers(-4, 5, (2, 3)), rng.integers(-4, 5, 2)
        if trial % 4 == 0:  # dependent rows, with right-hand sides that agree or not
            A[1], b[1] = 2 * A[0], 2 * b[0] + trial % 8
        box = np.array(list(itertools.product(range(-6, 7), repeat=3)))
        found = box[(box @ A.T == b).all(axis=1)]
        try:
            x, N, rank = abspack.isolve(A, b, reduction=reduction)
        except abspack.IncompatibleError as error:
            assert len(found) == 0
            outcomes.add(type(error))
            continue
        outcomes.add("solved")
        assert (A @ x == b).all() and not (A @ N).any() and N.shape == (3, 3 - rank)
        assert rank == np.linalg.matrix_rank(A)
        # Every solution found is x + N q with q integer.
        if N.shape[1]:
            q = np.rint(np.linalg.lstsq(N.astype(float), (found - x).T.astype(float), rcond=None)[0]).astype(int)
            assert (x[:, None] + N @ q == found.T).all()
    assert outcomes == {"solved", abspack.IncompatibleError, abspack.NoIntegerSolutionError}


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_large_numbers(reduction):
    """Beyond 64 bits the results are Python integers, still exact."""
    rng = np.random.default_rng(2)
    A, known = rng.integers(-99, 100, (12, 20)), rng.integers(-9, 10, 20)
    b = A @ known
    x, N, rank = abspack.isolve(A, b, reduction=reduction)
    A, x, N = exact(A, x, N)
    assert rank == 12 and (A @ x == b).all() and N.shape == (20, 8) and not (A @ N).any()

    A = rng.integers(-99, 100, (15, 15))
    L, U, rank, pivots = abspack.hermite(A, reduction=reduction)
    assert L.dtype == object and rank == 15 and (pivots == np.arange(15)).all()
    A, U = exact(A, U)
    assert (A @ U == L).all() and abs(determinant(U)) == 1
    assert np.prod(np.diag(L)) == abs(determinant(A)) > 2**63
    for i in range(15):
        assert not L[i, i + 1 :].any() and all(0 <= t < L[i, i] for t in L[i, :i])


def test_hermite_deficient():
    A = np.array([[2, 4, 6], [1, 2, 3], [0, 3, 5]])
    L, U, rank, pivots = abspack.hermite(A)
    assert L.dtype == np.int64 and rank == 2 and pivots.tolist() == [0, 2]
    assert (A @ U == np.column_stack([L, np.zeros(3, int)])).all()


def test_empty():
    x, N, rank = abspack.isolve(np.empty((0, 2), int), [])
    assert not x.any() and abs(determinant(N)) == 1 and rank == 0
    assert abspack.hermite(np.zeros((2, 3), int)).L.shape == (2, 0)


def test_messages_name_the_row():
    with pytest.raises(abspack.NoIntegerSolutionError, match=r"row 1 \(counted from 0\)"):
        abspack.isolve([[1, 0], [0, 2]], [1, 3])
    with pytest.raises(abspack.IncompatibleError, match="row 1") as caught:
        abspack.isolve([[1, 1], [2, 2]], [1, 3])
    assert not isinstance(caught.value, abspack.NoIntegerSolutionError)


def test_accepted_types():
    expected = abspack.isolve([[6, 10]], [4])
    for dtype in (np.int8, np.uint64, object):
        result = abspack.isolve(np.array([[6, 10]], dtype), np.array([4], dtype))
        assert (result.x == expected.x).all()
    A = np.arange(1, 13).reshape(3, 4)  # stored by rows, and a view with gaps
    for view in (A, A[:, ::2], A.T):
        L, U, _, _ = abspack.hermite(view)
        assert (view @ U)[:, : L.shape[1]].tolist() == L.tolist()
    with pytest.raises(TypeError, match="A must contain integers"):
        abspack.isolve([[1.0, 2.0]], [1])
    with pytest.raises(ValueError, match="A has entries that do not fit in 64 bits"):
        abspack.isolve([[2**63, 1]], [1])
    with pytest.raises(ValueError, match="b must have 1 elements"):
        abspack.isolve([[1, 2]], [1, 2])
    with pytest.raises(ValueError, match="reduction"):
        abspack.hermite([[1]], reduction="LLL")
