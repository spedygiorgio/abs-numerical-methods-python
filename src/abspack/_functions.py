"""The functions that solve one problem in one call."""

from __future__ import annotations

import ctypes
import operator
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._capi import Int, check, leading, lib, matrix, output, pointer, tolerance, vector

# ---- results ------------------------------------------------------------------------------------


class Solution(NamedTuple):
    """Result of :func:`solve`, :func:`minnorm` and :func:`lstsq`."""

    #: the solution, a vector or a matrix like the right-hand side
    x: np.ndarray
    #: numerical rank of the matrix; the solution is unique only if it equals the number of unknowns
    rank: int


class KktSolution(NamedTuple):
    """Result of :func:`kkt`."""

    #: the minimiser
    x: np.ndarray
    #: Lagrange multipliers, one per constraint: ``G x + C' multipliers = g``
    multipliers: np.ndarray
    #: number of independent constraints
    rank: int


class LpSolution(NamedTuple):
    """Result of :func:`lp`."""

    #: the minimiser
    x: np.ndarray
    #: multipliers of the equations (dual variables), one per row of ``A``
    y: np.ndarray
    #: value of ``c'x``
    objective: float
    #: iterations of the interior point method
    iterations: int


# ---- linear systems and least squares -----------------------------------------------------------


def _solve_system(function, A, b, *tolerances: float) -> Solution:
    """Common part of the three functions below, whose C versions have the same arguments."""
    A = matrix(A, "A")
    m, n = A.shape
    b = np.asarray(b)
    one = b.ndim == 1  # a vector is treated as a matrix of one column, and x is returned as a vector
    b = vector(b, "b", m) if one else matrix(b, "b", rows=m)
    columns = 1 if one else b.shape[1]
    x, rank = output(n) if one else output(n, columns), Int()
    status = function(
        m, n, columns, pointer(A), leading(m), pointer(b), leading(m), *tolerances,
        pointer(x), leading(n), ctypes.byref(rank),
    )  # fmt: skip
    result = Solution(x, rank.value)
    check(status, result)
    return result


def solve(A: ArrayLike, b: ArrayLike, *, dep_tol: float | None = None, res_tol: float | None = None) -> Solution:
    """Solve ``A x = b`` with the implicit LX algorithm, for a matrix of any shape and rank.

    Unlike :func:`numpy.linalg.solve`, a rectangular or singular matrix is not an error.  When the system has
    many solutions, a *basic* one is returned, with at least ``n - rank`` zeros.  If you expect a unique
    solution, check that ``rank`` equals the number of unknowns.

    Parameters
    ----------
    A : (m, n) array
    b : (m,) or (m, k) array
        One right-hand side, or one per column.
    dep_tol : float, optional
        An equation counts as dependent on the previous ones when its new part is smaller than ``dep_tol``
        times its norm.  Default ``1e-11``.  A matrix with a condition number above about ``1e12`` may then be
        declared rank deficient: if you know that it has full rank, pass a smaller value, such as ``1e-14``.
    res_tol : float, optional
        A dependent equation ``a'x = beta`` counts as satisfied when
        ``|a'x - beta| <= res_tol * (|beta| + ||a|| ||x||)``.  Default ``1e-8``.

    Returns
    -------
    Solution
        The pair ``(x, rank)``.

    Raises
    ------
    IncompatibleError
        The equations contradict each other, for at least one right-hand side.  Its ``result`` satisfies only
        the independent equations selected by the algorithm.  For a best fit use :func:`lstsq`.

    Examples
    --------
    >>> import abspack
    >>> x, rank = abspack.solve([[2, 1], [1, -1]], [5, 1])
    >>> x
    array([2., 1.])
    """
    return _solve_system(lib.absp_dsolve, A, b, tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"))


def minnorm(A: ArrayLike, b: ArrayLike, *, dep_tol: float | None = None, res_tol: float | None = None) -> Solution:
    """Solve ``A x = b`` choosing the solution of minimum Euclidean norm (modified Huang algorithm).

    Arguments, result and exceptions are those of :func:`solve`.  When the solution is unique the two
    functions agree and :func:`solve` is faster.
    """
    return _solve_system(lib.absp_dminnorm, A, b, tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"))


def lstsq(A: ArrayLike, b: ArrayLike, *, dep_tol: float | None = None) -> Solution:
    """Least squares: minimise ``||A x - b||`` for every column of ``b``, for any shape and rank.

    When the minimiser is not unique, the one of minimum norm is returned.  Here ``dep_tol`` refers to the
    *columns* of ``A``.  They are examined in the given order, without pivoting: when the rank is not
    clear-cut, :func:`numpy.linalg.lstsq`, based on singular values, is a safer judge.

    Returns the pair ``(x, rank)``.
    """
    return _solve_system(lib.absp_dlstsq, A, b, tolerance(dep_tol, "dep_tol"))


def _null_space(A, dep_tol, basis: bool) -> tuple[np.ndarray | None, int]:
    A = matrix(A, "A")
    m, n = A.shape
    # C wants room for n columns, although it writes only n - rank of them.
    Z, rank = output(n, n) if basis else None, Int()
    status = lib.absp_dnullspace(
        m, n, pointer(A), leading(m), tolerance(dep_tol, "dep_tol"), pointer(Z), leading(n), ctypes.byref(rank)
    )
    check(status)
    return Z, rank.value


def nullspace(A: ArrayLike, *, dep_tol: float | None = None) -> np.ndarray:
    """Basis of the null space of ``A``: a matrix ``Z`` with ``n - rank`` columns such that ``A Z = 0``.

    The basis is not orthogonal: it contains an identity matrix in the rows of the unknowns that can be chosen
    freely.  All the solutions of ``A x = b`` are ``solve(A, b).x + Z @ t``, for any ``t``.
    """
    Z, rank = _null_space(A, dep_tol, basis=True)
    assert Z is not None  # for the type checker
    return Z[:, : Z.shape[1] - rank].copy(order="F")  # the copy releases the unused columns


def rank(A: ArrayLike, *, dep_tol: float | None = None) -> int:
    """Numerical rank of ``A``, as found by the implicit LX algorithm."""
    return _null_space(A, dep_tol, basis=False)[1]


# ---- optimisation -------------------------------------------------------------------------------


def kkt(
    G: ArrayLike,
    g: ArrayLike,
    C: ArrayLike | None = None,
    c: ArrayLike | None = None,
    *,
    dep_tol: float | None = None,
    res_tol: float | None = None,
) -> KktSolution:
    """Quadratic programming with equality constraints, by the ABS null-space method::

        minimise  1/2 x'G x - g'x     subject to   C x = c

    Note the **minus** sign before ``g``.

    Parameters
    ----------
    G : (n, n) array
        Symmetric.  If it is indefinite on the null space of ``C``, the result is a stationary point and not a
        minimum: this is *not* detected.
    g : (n,) array
    C, c : (k, n) and (k,) arrays, optional
        The constraints; they may be redundant.  Give both or neither.
    dep_tol, res_tol : float, optional
        As in :func:`solve`, for the constraints.

    Returns
    -------
    KktSolution
        ``(x, multipliers, rank)``, with ``G x + C' multipliers = g``.  The multiplier of a redundant
        constraint is zero.

    Raises
    ------
    IncompatibleError
        The constraints contradict each other.
    SingularError
        ``G`` is singular on the null space of ``C``.
    """
    G = matrix(G, "G")
    n = G.shape[0]
    if G.shape[1] != n:
        raise ValueError(f"G must be square, not {G.shape[0]} x {G.shape[1]}")
    # The library assumes the symmetry without checking it.  Rounding errors are forgiven.
    if n and np.abs(G - G.T).max() > 1e-8 * np.abs(G).max():
        raise ValueError("G must be symmetric")
    if (C is None) != (c is None):
        raise ValueError("C and c must be given together")
    g = vector(g, "g", n)
    C = matrix(np.empty((0, n)) if C is None else C, "C", columns=n)
    k = C.shape[0]
    c = vector(np.empty(0) if c is None else c, "c", k)
    x, multipliers, independent = output(n), output(k), Int()
    status = lib.absp_dkkt(
        n, k, pointer(G), leading(n), pointer(g), pointer(C), leading(k), pointer(c),
        tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"),
        pointer(x), pointer(multipliers), ctypes.byref(independent),
    )  # fmt: skip
    check(status)  # no partial result: in case of error x is not meaningful
    return KktSolution(x, multipliers, independent.value)


def lp(
    A: ArrayLike,
    b: ArrayLike,
    c: ArrayLike,
    upper: ArrayLike | None = None,
    *,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> LpSolution:
    """Linear programming, by a primal-dual interior point method that uses Huang's factors::

        minimise  c'x     subject to   A x = b ,   0 <= x <= upper

    An inequality ``a'x <= beta`` becomes an equation by adding an unknown: ``a'x + s = beta``, ``s >= 0``.

    Parameters
    ----------
    A : (m, n) array, with at least one row and one column
    b : (m,) array
    c : (n,) array
    upper : (n,) array or number, optional
        Upper bounds, positive; ``numpy.inf`` where there is none.
    tol : float
        Relative infeasibility and duality gap at which the iteration stops.
    max_iter : int
        Largest number of iterations.

    Returns
    -------
    LpSolution
        ``(x, y, objective, iterations)``.

    Raises
    ------
    NotConvergedError
        ``result`` is the best point found.  Infeasible and unbounded problems end here too: the method does
        not tell them apart.
    """
    A = matrix(A, "A")
    m, n = A.shape
    if m == 0 or n == 0:
        raise ValueError("A must have at least one row and one column")
    b, c = vector(b, "b", m), vector(c, "c", n)
    if upper is not None:  # not through vector(), which refuses infinity
        upper = np.asarray(upper, dtype=np.float64)
        if upper.ndim > 0 and upper.shape != (n,):
            raise ValueError(f"upper must be a number or have {n} elements")
        upper = np.ascontiguousarray(np.broadcast_to(upper, (n,)))
        if not (upper > 0).all():  # false for NaN too
            raise ValueError("the upper bounds must be positive")
    # In C these values would mean "default": here they are more likely a mistake.
    if not 0 < tol < np.inf:
        raise ValueError("tol must be a positive number")
    max_iter = operator.index(max_iter)
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1")
    x, y, objective, iterations = output(n), output(m), ctypes.c_double(), Int()
    status = lib.absp_dlp(
        m, n, pointer(A), leading(m), pointer(b), pointer(c), pointer(upper), tol, max_iter,
        pointer(x), pointer(y), ctypes.byref(objective), ctypes.byref(iterations),
    )  # fmt: skip
    result = LpSolution(x, y, objective.value, iterations.value)
    check(status, result)
    return result
