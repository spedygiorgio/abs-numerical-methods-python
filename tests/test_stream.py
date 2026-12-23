"""Equations one at a time, threads, information."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import abspack


@pytest.mark.parametrize("kind", ["basic", "minnorm"])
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
