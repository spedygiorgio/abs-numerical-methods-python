"""Systems of equations in integers.  Everything here is exact: no tolerance and no overflow."""

from __future__ import annotations

import ctypes
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._capi import Int, check, integer_pointer, integers, last_error, leading, lib, take_integers
from ._functions import _limit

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


class IntegerInequalities(NamedTuple):
    """Result of :func:`iinequalities`: the integer solutions are ``points[:, k] - steps @ eta + nullspace @ q``."""

    #: the solutions with the smallest slacks, one per column; only one of them if they are more than ``max_points``
    points: np.ndarray
    #: one column per inequality; ``A @ steps`` is diagonal and positive
    steps: np.ndarray
    #: basis of the integer null space, one vector per column; ``n - m`` columns
    nullspace: np.ndarray
    #: false if ``points`` contains only one of its columns
    complete: bool


class IlpSolution(NamedTuple):
    """Result of :func:`ilp`."""

    #: the minimiser
    x: np.ndarray
    #: ``c'x``
    value: int
    #: no integer solution has ``c'x`` below it: the minimum over the real numbers, rounded up
    bound: int | None
    #: ``None``; if the problem is unbounded, the direction that proves it
    ray: np.ndarray | None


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
    x, basis = take_integers(x, basis)
    return IntegerSolution(x[:, 0], basis, rank.value)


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
    return HermiteForm(*take_integers(L, U), rank.value, pivots[: rank.value].copy())


def iinequalities(
    A: ArrayLike, b: ArrayLike, *, max_points: int = 1000, reduction: str = "each step"
) -> IntegerInequalities:
    """All the **integer** solutions of ``A x <= b``, when the rows of ``A`` are linearly independent.

    With such rows, at most as many as the unknowns, there are always infinitely many solutions.  Each of them is written in
    exactly one way as ::

        points[:, k] - steps @ eta + nullspace @ q ,     eta >= 0 and q integer

    (Esmaeili, Mahdavi-Amiri and Spedicato 2001).

    Parameters
    ----------
    A : (m, n) array of integers, with m <= n
        As in :func:`isolve`.
    b : (m,) array of integers
    max_points : int
        The number of columns of ``points`` can be as large as a determinant.  If it is above ``max_points`` only one of them is
        computed, and ``complete`` is false.
    reduction : {"each step", "at end", "never"}
        As in :func:`isolve`.

    Returns
    -------
    IntegerInequalities
        ``(points, steps, nullspace, complete)``.  About the type of the arrays see :func:`isolve`.

    Raises
    ------
    DependentRowsError
        The rows of ``A`` are linearly dependent, or more than its columns: this method does not apply.

    Examples
    --------
    >>> import abspack
    >>> r = abspack.iinequalities([[2, 0], [0, 1]], [3, 5])  # 2 x <= 3, y <= 5
    >>> r.points[:, 0], r.complete
    (array([1, 5]), True)
    """
    A = integers(A, "A", 2)
    m, n = A.shape
    b = integers(b, "b", 1)
    if b.size != m:
        raise ValueError(f"b must have {m} elements, not {b.size}")
    points, steps, basis = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    complete = ctypes.c_int()
    status = lib.absp_iinequalities(
        m, n, integer_pointer(A), leading(m), integer_pointer(b), _reduction(reduction), _limit(max_points, "max_points"),
        ctypes.byref(points), ctypes.byref(steps), ctypes.byref(basis), ctypes.byref(complete),
    )  # fmt: skip
    check(status)
    return IntegerInequalities(*take_integers(points, steps, basis), bool(complete.value))


def ilp(A: ArrayLike, b: ArrayLike, c: ArrayLike, *, max_steps: int | None = None) -> IlpSolution:
    """Integer linear programming, exact, with at most as many inequalities as unknowns::

        minimise  c'x     subject to   A x <= b ,   x integer

    The unknowns have no sign: write ``x >= 0`` among the inequalities, as ``-x <= 0``.  The rows of ``A``, these included, must be
    linearly independent.

    Parameters
    ----------
    A : (m, n) array of integers, with m <= n
        As in :func:`isolve`.
    b : (m,) array of integers
    c : (n,) array of integers
    max_steps : int, optional
        Limits the work, measured in elementary steps.  The default always finds the optimum when ``|det A|`` is at most 2
        millions (for ``m < n``: when the vectors ``A x`` are at least one integer vector out of 2 millions), and beyond that only
        on favourable problems.

    Returns
    -------
    IlpSolution
        ``(x, value, bound, ray)``.

    Raises
    ------
    UnboundedError
        ``c'x`` decreases without limit: ``result.x + k * result.ray`` satisfies the inequalities for every integer ``k >= 0``,
        and ``c'ray < 0``.
    NotConvergedError
        ``max_steps`` reached.  ``result.x`` satisfies the inequalities, and no solution has ``c'x`` below ``result.bound``.
    DependentRowsError
        The rows of ``A`` are linearly dependent, or more than its columns: this method does not apply.

    Examples
    --------
    Maximise ``2 x + 3 y`` with ``2 x + y <= 7`` and ``x + 3 y <= 10``:

    >>> import abspack
    >>> r = abspack.ilp([[2, 1], [1, 3]], [7, 10], [-2, -3])
    >>> r.x, r.value
    (array([1, 3]), -11)
    """
    A = integers(A, "A", 2)
    m, n = A.shape
    b, c = integers(b, "b", 1), integers(c, "c", 1)
    for vector, name, size in ((b, "b", m), (c, "c", n)):
        if vector.size != size:
            raise ValueError(f"{name} must have {size} elements, not {vector.size}")
    x, value, bound, ray = (ctypes.c_void_p() for _ in range(4))
    status = lib.absp_ilp(
        m, n, integer_pointer(c), integer_pointer(A), leading(m), integer_pointer(b), _limit(max_steps, "max_steps"),
        ctypes.byref(x), ctypes.byref(value), ctypes.byref(ray), ctypes.byref(bound),
    )  # fmt: skip
    if status not in (0, 3, 8):  # in the other cases there are no objects to release
        check(status)
    message = last_error()  # before the calls that read the objects
    x, value, bound, ray = take_integers(x, value, bound, ray)
    result = IlpSolution(
        x[:, 0], int(value[0, 0]), None if bound is None else int(bound[0, 0]), None if ray is None else ray[:, 0]
    )
    check(status, result, message)
    return result
