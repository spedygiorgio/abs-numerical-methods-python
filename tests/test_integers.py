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


def independent_rows(rng, m, n, largest=4):
    while True:
        A = rng.integers(-largest, largest + 1, (m, n))
        if abspack.isolve(A, np.zeros(m, int)).rank == m:
            return A


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("m, n", [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3)])
def test_inequalities(reduction, m, n):
    """Every vector of a box satisfies the inequalities if and only if it has the form promised, for one column only."""
    rng = np.random.default_rng(10 * m + n)
    box = np.array(list(itertools.product(range(-4, 5), repeat=n))).T
    for _ in range(8):
        A, b = independent_rows(rng, m, n, 4 if m < 3 else 2), rng.integers(-6, 7, m)
        points, steps, nullspace, complete = abspack.iinequalities(A, b, reduction=reduction)
        D = A @ steps
        step = np.diag(D)
        assert complete and (step > 0).all() and not (D - np.diag(step)).any()
        assert nullspace.shape == (n, n - m) and not (A @ nullspace).any()
        assert (A @ points <= b[:, None]).all()
        # x = X_k - M eta + N q: then A X_k - A x = D eta, and what is left must be an integer combination of N.
        found = np.zeros(box.shape[1], int)
        for x_k in points.T:
            eta, remainder = np.divmod((A @ (x_k[:, None] - box)).T, step)
            rest = box - x_k[:, None] + steps @ eta.T
            q = np.round(np.linalg.pinv(nullspace) @ rest).astype(int) if n > m else np.zeros((0, rest.shape[1]), int)
            found += (remainder == 0).all(axis=1) & (eta >= 0).all(axis=1) & (nullspace @ q == rest).all(axis=0)
        np.testing.assert_array_equal(found, (A @ box <= b[:, None]).all(axis=0))


def test_inequalities_many_points():
    A = np.array([[1000, 1], [1, 1000]])
    r = abspack.iinequalities(A, [1500, -1])
    assert not r.complete and r.points.shape == (2, 1) and (A @ r.points[:, 0] <= [1500, -1]).all()
    # Entries beyond 64 bits, in one of the three matrices.
    A = np.array([[2**62, 1, 0], [3, 2**61, 5]])
    points, steps, nullspace, _ = abspack.iinequalities(A, [1, -1])
    A, points, steps, nullspace = exact(A, points, steps, nullspace)
    assert (A @ points <= np.array([[1], [-1]])).all() and not (A @ nullspace).any()
    assert max(abs(nullspace).flat) > 2**63
    with pytest.raises(ValueError, match="max_points"):
        abspack.iinequalities([[1]], [1], max_points=0)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_ilp(n):
    """Against a search in a box that contains the feasible cone near its vertex."""
    rng = np.random.default_rng(n)
    box = np.array(list(itertools.product(range(-25, 26), repeat=n))).T
    outcomes = set()
    for _ in range(30):
        A, b = independent_rows(rng, n, n), rng.integers(-6, 7, n)
        c = -rng.integers(0, 4, n) @ A if rng.random() < 0.7 else rng.integers(-4, 5, n)
        try:
            r = abspack.ilp(A, b, c)
        except abspack.UnboundedError as error:
            r = error.result
            assert (A @ r.ray <= 0).all() and c @ r.ray < 0 and r.bound is None
            outcomes.add("unbounded")
        else:
            inside = (A @ box <= b[:, None]).all(axis=0)
            assert r.ray is None and r.bound <= r.value <= (c @ box[:, inside]).min()
            outcomes.add("solved")
        assert (A @ r.x <= b).all() and r.value == c @ r.x and type(r.value) is int
    assert outcomes == {"solved", "unbounded"}


def test_ilp_problems():
    A, b, c = [[1000003, 1], [0, 999983]], [7, 4], [-1000003, -999984]
    with pytest.raises(abspack.NotConvergedError, match="max_steps") as caught:
        abspack.ilp(A, b, c, max_steps=1)
    r = caught.value.result
    assert (np.array(A) @ r.x <= b).all() and r.bound <= r.value and r.ray is None
    # The message is not lost when the result needs more than 64 bits: reading it calls the library again.
    big = 2**62
    with pytest.raises(abspack.UnboundedError, match="minimum") as caught:
        abspack.ilp([[1, big]], [0], [-big, 1])
    assert caught.value.result.value == -big * int(caught.value.result.x[0]) + int(caught.value.result.x[1])
    for A in ([[1, 2], [2, 4]], [[1], [2]]):
        for solve in (lambda A, b: abspack.ilp(A, b, [1] * len(A[0])), abspack.iinequalities):
            with pytest.raises(abspack.DependentRowsError) as caught:
                solve(A, [1, 1])
            assert caught.value.result is None
    with pytest.raises(ValueError, match="c must have 2"):
        abspack.ilp([[1, 2]], [1], [1])
    with pytest.raises(ValueError, match="b must have 1"):
        abspack.ilp([[1, 2]], [1, 2], [1, 1])
    with pytest.raises(ValueError, match="max_steps"):
        abspack.ilp([[1, 2]], [1], [1, 1], max_steps=0)
    with pytest.raises(TypeError, match="c must contain integers"):
        abspack.ilp([[1, 2]], [1], [1.0, 1.0])
