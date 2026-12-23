"""Equations one at a time, threads, information."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import abspack


@pytest.mark.parametrize("kind", ["basic", "minnorm", "editable"])
def test_stream(kind):
    rng = np.random.default_rng(3)
    A, b = rng.standard_normal((6, 9)), rng.standard_normal(6)
    s = abspack.Stream(9, kind)
    assert (s.n, s.kind, s.rank) == (9, kind, 0) and not s.x.any()
    for i in range(6):
        assert s.add(A[i], b[i]) is True
        np.testing.assert_allclose(A[: i + 1] @ s.x, b[: i + 1], atol=1e-11)
    assert s.rank == 6
    if kind == "minnorm":
        np.testing.assert_allclose(s.x, np.linalg.pinv(A) @ b, atol=1e-11)

    before = s.x
    assert s.add(A[0] - A[3], b[0] - b[3]) is False
    with pytest.raises(abspack.IncompatibleError):
        s.add(A[0] - A[3], b[0] - b[3] + 1)
    assert s.rank == 6 and (s.x == before).all()  # the contradiction left no trace

    Z = s.nullspace()
    assert Z.shape == (9, 3) and np.linalg.matrix_rank(Z) == 3
    np.testing.assert_allclose(A @ Z, 0, atol=1e-11)
    assert "6 independent equations in 9 unknowns" in repr(s)


def test_stream_up_to_full_rank():
    s = abspack.Stream(3)
    assert s.nullspace().shape == (3, 3)
    for i in range(3):
        s.add(np.eye(3)[i], i)
    np.testing.assert_array_equal(s.x, [0, 1, 2])
    assert s.nullspace().shape == (3, 0)


def test_editable_stream():
    """Additions, removals and changes in random order, against a copy of the equations changed by NumPy."""
    rng = np.random.default_rng(5)
    n = 10
    s, A, b = abspack.Stream(n, "editable"), np.empty((0, n)), np.empty(0)
    for _ in range(600):
        k, choice = len(b), rng.random()
        if k < 3 or (k < n - 2 and choice < 0.3):
            a, beta = rng.standard_normal(n), rng.standard_normal()
            assert s.add(a, beta) is True
            A, b = np.vstack([A, a]), np.append(b, beta)
        elif choice < 0.55:
            i = int(rng.integers(k))
            s.remove(i)
            A, b = np.delete(A, i, axis=0), np.delete(b, i)
        elif choice < 0.75:  # another row in the place of row i
            i = int(rng.integers(k))
            new = rng.standard_normal(n)
            assert s.rank_one(np.eye(k)[i], new - A[i]) is None
            A[i] = new
        elif choice < 0.95:  # another column in the place of column j
            j, new = int(rng.integers(n)), rng.standard_normal(k)
            assert s.rank_one(new - A[:, j], np.eye(n)[j]) is None
            A[:, j] = new
        else:
            b = rng.standard_normal(k)
            s.set_rhs(b)
        x = s.x
        assert s.rank == len(b) and np.count_nonzero(x) <= len(b)  # a basic solution
        np.testing.assert_allclose(A @ x, b, atol=1e-10 * (1 + abs(x).max()))
    np.testing.assert_allclose(A @ s.nullspace(), 0, atol=1e-9)


def test_editable_stream_rank_drop():
    s = abspack.Stream(2, "editable")
    s.add([1, 0], 1), s.add([0, 1], 2)
    with pytest.raises(abspack.IncompatibleError):  # the second would become x = 2
        s.rank_one([0, 1], [1, -1])
    np.testing.assert_array_equal(s.x, [1, 2])
    s.set_rhs([1, 1])
    assert s.rank_one([0, 1], [1, -1]) in (0, 1)  # now it becomes x = 1, like the first
    assert s.rank == 1
    np.testing.assert_array_equal(s.x, [1, 0])


def test_editable_stream_wrong_arguments():
    for kind in ("basic", "minnorm"):
        with pytest.raises(TypeError, match="editable"):
            abspack.Stream(2, kind).remove(0)
    s = abspack.Stream(2, "editable")
    s.add([1, 1], 1)
    for i in (1, -1):
        with pytest.raises(IndexError):
            s.remove(i)
    with pytest.raises(ValueError, match="u must have 1 elements"):
        s.rank_one([1, 2], [1, 2])
    with pytest.raises(ValueError, match="b must have 1 elements"):
        s.set_rhs([1, 2])


def test_stream_wrong_arguments():
    for n in (0, -1):
        with pytest.raises(ValueError):
            abspack.Stream(n)
    with pytest.raises(TypeError):
        abspack.Stream(2.5)
    with pytest.raises(ValueError, match="kind"):
        abspack.Stream(2, "huang")
    with pytest.raises(MemoryError):
        abspack.Stream(2**62)
    s = abspack.Stream(2)
    with pytest.raises(ValueError, match="a must have 2 elements"):
        s.add([1, 2, 3], 1)
    with pytest.raises(ValueError, match="beta"):
        s.add([1, 2], np.nan)
    assert s.rank == 0


def test_stream_is_released():
    s = abspack.Stream(10)
    alive = weakref.ref(s)
    del s
    gc.collect()
    assert alive() is None


def test_threads():
    """Many threads: independent problems, and a single stream shared by all."""
    rng = np.random.default_rng(4)
    problems = [(rng.standard_normal((60, 60)), rng.standard_normal(60)) for _ in range(40)]
    A, b = rng.standard_normal((50, 60)), rng.standard_normal(50)
    shared = abspack.Stream(60, "minnorm")
    with ThreadPoolExecutor(8) as pool:
        for (M, rhs), result in zip(problems, pool.map(lambda p: abspack.solve(*p), problems)):
            np.testing.assert_allclose(M @ result.x, rhs, atol=1e-9)
        assert all(pool.map(shared.add, A, b))
    assert shared.rank == 50
    np.testing.assert_allclose(shared.x, np.linalg.pinv(A) @ b, atol=1e-9)


def test_information():
    info = abspack.library_info()
    assert info["version"].startswith("2.") and info["blas"] in ("external BLAS", "built-in")
    assert abspack.__version__.split(".")[:2] == info["version"].split(".")[:2]
    assert all(hasattr(abspack, name) for name in abspack.__all__)
