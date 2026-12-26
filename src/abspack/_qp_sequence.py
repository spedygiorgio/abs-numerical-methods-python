"""Quadratic programs in sequence, with the same matrices."""

from __future__ import annotations

import ctypes
import threading
import weakref

import numpy as np
from numpy.typing import ArrayLike

from ._capi import Int, check, leading, lib, matrix, output, pointer, tolerance, vector
from ._functions import QpSolution, _limit, _positive, _symmetric


class QpSequence:
    """Quadratic programs with the same ``G``, ``A`` and ``C``, while ``g``, ``b`` and ``d`` change::

        minimise  1/2 x'G x - g'x     subject to   A x = b ,   C x <= d

    Each program starts from the constraints active at the solution before, which saves most of the work when the
    programs are similar, as in predictive control and in parametric studies.  The answers are those of :func:`qp`,
    up to rounding.

    Parameters
    ----------
    G : (n, n) array
        Symmetric and positive definite.
    A : (m, n) array, optional
        Matrix of the equations.
    C : (k, n) array, optional
        Matrix of the inequalities.
    tol, dep_tol, max_iter : optional
        As in :func:`qp`; ``max_iter`` is the limit for one program.

    Raises
    ------
    NotPositiveDefiniteError
        ``G`` is not positive definite.

    Examples
    --------
    The points of the half-plane ``x + y <= 1`` nearest to (2, 1) and to (2, 2):

    >>> import abspack
    >>> q = abspack.QpSequence([[1, 0], [0, 1]], C=[[1, 1]])
    >>> q.solve([2, 1], d=[1]).x.round(6) + 0  # + 0 turns -0 into 0
    array([1., 0.])
    >>> q.solve([2, 2], d=[1]).x.round(6)
    array([0.5, 0.5])
    """

    def __init__(
        self,
        G: ArrayLike,
        A: ArrayLike | None = None,
        C: ArrayLike | None = None,
        *,
        tol: float = 1e-10,
        dep_tol: float | None = None,
        max_iter: int | None = None,
    ):
        G = _symmetric(G)
        n = G.shape[0]
        A = np.empty((0, n), order="F") if A is None else matrix(A, "A", columns=n)
        C = np.empty((0, n), order="F") if C is None else matrix(C, "C", columns=n)
        self._size = n, A.shape[0], C.shape[0]
        # A sequence must not be used by two threads at once, and ctypes lets other threads run during a call: the lock
        # makes them wait for each other.
        self._lock = threading.Lock()
        handle = ctypes.c_void_p()
        check(
            lib.absp_dqp_create(
                *self._size, pointer(G), leading(n), pointer(A), leading(A.shape[0]), pointer(C), leading(C.shape[0]),
                _positive(tol), tolerance(dep_tol, "dep_tol"), _limit(max_iter), ctypes.byref(handle),
            )
        )  # fmt: skip
        self._handle = handle
        # Releases the memory of the C object when this one disappears, or at the end of the program.
        weakref.finalize(self, lib.absp_dqp_free, handle)

    def solve(self, g: ArrayLike, b: ArrayLike | None = None, d: ArrayLike | None = None) -> QpSolution:
        """Solve the program with these vectors.

        ``b`` and ``d`` are required if there are equations and inequalities respectively.  Results and exceptions are
        those of :func:`qp`; ``iterations`` counts also the constraints of the program before that are no longer active.
        After an exception the sequence can still be used.
        """
        n, m, k = self._size
        g, b, d = vector(g, "g", n), _side(b, "b", m, "A"), _side(d, "d", k, "C")
        x, y, z, iterations = output(n), output(m), output(k), Int()
        with self._lock:
            status = lib.absp_dqp_next(
                self._handle, pointer(g), pointer(b), pointer(d), pointer(x), pointer(y), pointer(z), ctypes.byref(iterations)
            )
        result = QpSolution(x, y, z, iterations.value)
        check(status, result if status == 3 else None)  # x means something only if the limit was reached
        return result

    def __repr__(self) -> str:
        return "<abspack.QpSequence, {} unknowns, {} equations, {} inequalities>".format(*self._size)


def _side(value: ArrayLike | None, name: str, size: int, rows_of: str) -> np.ndarray:
    """Right-hand side of the constraints; it may be left out if there are none."""
    if value is None:
        if size:
            raise ValueError(f"{name} is required, because the sequence has a matrix {rows_of}")
        return np.empty(0)
    return vector(value, name, size)
