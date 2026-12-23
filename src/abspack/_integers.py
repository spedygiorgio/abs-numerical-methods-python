"""Systems of equations in integers.  Everything here is exact: no tolerance and no overflow."""

from __future__ import annotations

import ctypes
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._capi import Int, check, integer_pointer, integers, leading, lib, take_integers

# ABSP_REDUCE_EACH_STEP, ABSP_REDUCE_AT_END, ABSP_REDUCE_NEVER
_REDUCTIONS = {"each step": 0, "at end": 1, "never": 2}


class IntegerSolution(NamedTuple):
    """Result of :func:`isolve`: the integer solutions are exactly ``x + nullspace @ q``, ``q`` integer."""

    #: one integer solution
    x: np.ndarray
    #: basis of the integer null space, one vector per column; ``n - rank`` columns
    nullspace: np.ndarray
    #: number of independent equations
    rank: int


class HermiteForm(NamedTuple):
    """Result of :func:`hermite`: ``A @ U`` is ``L`` followed by columns of zeros."""

    #: the Hermite form, with ``rank`` columns
    L: np.ndarray
    #: square integer matrix with determinant 1 or -1
    U: np.ndarray
    #: number of independent rows
    rank: int
    #: for each column of ``L``, the row of its first nonzero entry
    pivot_rows: np.ndarray


def _reduction(name: str) -> int:
    if name not in _REDUCTIONS:
        raise ValueError(f"reduction must be one of {', '.join(map(repr, _REDUCTIONS))}, not {name!r}")
    return _REDUCTIONS[name]


def isolve(A: ArrayLike, b: ArrayLike, *, reduction: str = "each step") -> IntegerSolution:
    """All the **integer** solutions of ``A x = b``, with the integer ABS method.

    Rounding a real solution does not work: ``2 x = 3`` has a real solution and no integer one, and
    ``6 x + 10 y = 4`` has infinitely many of both.

    Parameters
    ----------
    A : (m, n) array of integers, of any shape and rank
        The entries must fit in 64 bits.  Real numbers are refused, even without decimals.
    b : (m,) array of integers
    reduction : {"each step", "at end", "never"}
        When the null-space basis is replaced by an equivalent one with short vectors (LLL algorithm).  The
        default keeps all the numbers small.  ``"never"`` is the ABS method alone: faster on small problems, but
        its numbers grow quickly with the size.  The solutions are equivalent, not identical.

    Returns
    -------
    IntegerSolution
        ``(x, nullspace, rank)``.  The arrays contain 64-bit integers when the numbers fit, otherwise Python
        integers (``dtype=object``).  NumPy does not detect the overflow of 64-bit integers: before
        multiplying large results convert them with ``.astype(object)``.

    Raises
    ------
    NoIntegerSolutionError
        There are real solutions, but no integer one.
    IncompatibleError
        The equations contradict each other.  The exception above is a special case of this one.

    Examples
    --------
    >>> import abspack
    >>> x, nullspace, rank = abspack.isolve([[6, 10]], [4])
    >>> int(6 * x[0] + 10 * x[1])
    4
    >>> abs(nullspace[:, 0])
    array([5, 3])
    """
    A = integers(A, "A", 2)
    m, n = A.shape
    b = integers(b, "b", 1)
    if b.size != m:
        raise ValueError(f"b must have {m} elements, not {b.size}")
    x, basis, rank = ctypes.c_void_p(), ctypes.c_void_p(), Int()
    status = lib.absp_isolve(
        m, n, integer_pointer(A), leading(m), integer_pointer(b), _reduction(reduction),
        ctypes.byref(x), ctypes.byref(basis), ctypes.byref(rank), None,
    )  # fmt: skip
    check(status)  # in case of error there are no objects to release
    try:
        solution = take_integers(x)[:, 0]
    except BaseException:
        lib.absp_integers_free(basis)
        raise
    return IntegerSolution(solution, take_integers(basis), rank.value)


def hermite(A: ArrayLike, *, reduction: str = "each step") -> HermiteForm:
    """Hermite normal form of an integer matrix, by columns: ``A U = [L 0]``.

    The first nonzero entry of each column of ``L`` is positive and larger than the entries on its left, which
    are not negative.  When the rows of ``A`` are independent ``L`` is lower triangular.  ``L`` is unique, ``U`` is
    not.  Its entries are often as large as a determinant, so for more than a dozen rows expect
    ``dtype=object``.

    Arguments and types of the results are those of :func:`isolve`.

    Examples
    --------
    >>> import abspack
    >>> abspack.hermite([[2, 4], [1, 5]]).L
    array([[2, 0],
           [1, 3]])
    """
    A = integers(A, "A", 2)
    m, n = A.shape
    L, U, rank = ctypes.c_void_p(), ctypes.c_void_p(), Int()
    pivots = np.zeros(m, np.int64)
    status = lib.absp_ihermite(
        m, n, integer_pointer(A), leading(m), _reduction(reduction),
        ctypes.byref(L), ctypes.byref(U), ctypes.byref(rank), integer_pointer(pivots),
    )  # fmt: skip
    check(status)
    try:
        form = take_integers(L)
    except BaseException:
        lib.absp_integers_free(U)
        raise
    return HermiteForm(form, take_integers(U), rank.value, pivots[: rank.value].copy())
