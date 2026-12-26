"""The functions that solve one problem in one call."""

from __future__ import annotations

import ctypes
import operator
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from ._capi import Int, check, leading, lib, matrix, number_type, output, pointer, tolerance, typed, vector

# ---- results ------------------------------------------------------------------------------------


class Solution(NamedTuple):
    """Result of :func:`solve`, :func:`minnorm` and :func:`lstsq`."""

    #: the solution, a vector or a matrix like the right-hand side
    x: np.ndarray
    #: numerical rank of the matrix; the solution is unique only if it equals the number of unknowns
    rank: int


class RefinedSolution(NamedTuple):
    """Result of :func:`lstsq_refined`."""

    #: the solution, a vector or a matrix like the right-hand side
    x: np.ndarray
    #: numerical rank of the matrix
    rank: int
    #: size of the first correction, relative to ``x``: an estimate of the error that :func:`lstsq` would make.
    #: One number, or one per column of ``b``
    change: float | np.ndarray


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


class QpSolution(NamedTuple):
    """Result of :func:`qp`: the multipliers satisfy ``G x + A'y + C'z = g``."""

    #: the minimiser
    x: np.ndarray
    #: multipliers of the equations ``A x = b``
    y: np.ndarray
    #: multipliers of the inequalities ``C x <= d``: never negative, zero where ``C x < d``
    z: np.ndarray
    #: steps of the active-set method
    iterations: int


class Certificate(NamedTuple):
    """Proof that ``A x = b``, ``C x <= d`` has no solution, found in the exception of :func:`feasible`.

    It satisfies ``A'y + C'z = 0``, ``z >= 0`` and ``b'y + d'z = -1``.  A solution ``x`` would give
    ``0 = (A'y + C'z)'x <= b'y + d'z = -1``, which is impossible.
    """

    #: one number per equation
    y: np.ndarray
    #: one number per inequality, never negative
    z: np.ndarray


class StochasticSolution(NamedTuple):
    """Result of :func:`stochastic`: the law of the solution of a system with a random right-hand side."""

    #: mean of the solution
    x: np.ndarray
    #: covariance matrix of the solution
    cov: np.ndarray
    #: for every outcome of the right-hand side, ``x = x_mean - G (A x_mean - b)``
    G: np.ndarray
    #: numerical rank of the matrix
    rank: int


# ---- linear systems and least squares -----------------------------------------------------------


def _solve_system(operation: str, A, b, *tolerances: float, dtype=None) -> Solution | RefinedSolution:
    """Common part of the four functions below, whose C versions have the same arguments.

    ``"lstsq_refined"`` has one more, the array ``change``, and exists only in double precision.
    """
    refined = operation == "lstsq_refined"
    b = np.asarray(b)
    dtype = np.dtype(np.float64) if refined else number_type(dtype, A, b)
    A = matrix(A, "A", dtype=dtype)
    m, n = A.shape
    one = b.ndim == 1  # a vector is treated as a matrix of one column, and x is returned as a vector
    b = vector(b, "b", m, dtype) if one else matrix(b, "b", rows=m, dtype=dtype)
    columns = 1 if one else b.shape[1]
    x, rank = output(*((n,) if one else (n, columns)), dtype=dtype), Int()
    change = output(columns) if refined else None
    status = typed(operation, dtype)(
        m, n, columns, pointer(A), leading(m), pointer(b), leading(m), *tolerances,
        pointer(x), leading(n), ctypes.byref(rank), *([pointer(change)] if refined else []),
    )  # fmt: skip
    if refined:
        result = RefinedSolution(x, rank.value, float(change[0]) if one else change)
    else:
        result = Solution(x, rank.value)
    check(status, result)
    return result


def solve(
    A: ArrayLike,
    b: ArrayLike,
    *,
    dep_tol: float | None = None,
    res_tol: float | None = None,
    dtype: DTypeLike | None = None,
) -> Solution:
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
    dtype : optional
        Type of number in which to compute, and of ``x``: ``float64``, ``complex128``, or in single precision ``float32`` and
        ``complex64``.  By default double precision, complex if ``A`` or ``b`` is, whatever the precision of the arrays.
        Single precision takes half the memory and gives about 6 digits at best.  Its default tolerances are larger:
        ``dep_tol`` is ``2e-6 min(m, n)``, at least ``2e-5``, or ``3e-5`` in :func:`minnorm` and :func:`lstsq`;
        ``res_tol`` is ``1e-3``.  A matrix with a condition number above about ``1e4`` may then be declared rank deficient.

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
    return _solve_system("solve", A, b, tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"), dtype=dtype)


def minnorm(
    A: ArrayLike,
    b: ArrayLike,
    *,
    dep_tol: float | None = None,
    res_tol: float | None = None,
    dtype: DTypeLike | None = None,
) -> Solution:
    """Solve ``A x = b`` choosing the solution of minimum Euclidean norm (modified Huang algorithm).

    Arguments, result and exceptions are those of :func:`solve`.  When the solution is unique the two
    functions agree and :func:`solve` is faster.
    """
    return _solve_system("minnorm", A, b, tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"), dtype=dtype)


def lstsq(
    A: ArrayLike, b: ArrayLike, *, dep_tol: float | None = None, dtype: DTypeLike | None = None
) -> Solution:
    """Least squares: minimise ``||A x - b||`` for every column of ``b``, for any shape and rank.

    When the minimiser is not unique, the one of minimum norm is returned.  Here ``dep_tol`` refers to the
    *columns* of ``A``.  They are examined in the given order, without pivoting: when the rank is not
    clear-cut, :func:`numpy.linalg.lstsq`, based on singular values, is a safer judge.  ``dtype`` is that of :func:`solve`.

    Returns the pair ``(x, rank)``.
    """
    return _solve_system("lstsq", A, b, tolerance(dep_tol, "dep_tol"), dtype=dtype)


def lstsq_refined(A: ArrayLike, b: ArrayLike, *, dep_tol: float | None = None) -> RefinedSolution:
    """As :func:`lstsq`, for a matrix of full rank, with a solution correct to about 15 digits.

    The error of the other functions, like that of NumPy, grows with the condition number of ``A``.  Here the
    solution is corrected with residuals computed in twice the working precision (iterative refinement), and
    stays accurate up to a condition number of about ``1e14``.  A square matrix gives the solution of
    ``A x = b``; with fewer rows than columns ``x`` has minimum norm.  Real numbers only.

    The digits are correct *for the numbers stored in* ``A`` *and* ``b``.  If these are measurements, or if they were
    rounded, the error that this causes in ``x`` remains.

    Parameters
    ----------
    A : (m, n) array
    b : (m,) or (m, k) array
    dep_tol : float, optional
        As in :func:`lstsq`, but the default is about ``1e-14``, because the matrix is supposed to have full rank.

    Returns
    -------
    RefinedSolution
        The triple ``(x, rank, change)``.  ``change`` estimates the relative error of the solution without refinement.

    Raises
    ------
    NotConvergedError
        The matrix does not have full rank, or is too ill conditioned.  In ``result``, ``x`` has the accuracy
        of :func:`lstsq`; if the rank is deficient ``change`` is NaN.

    Examples
    --------
    The Hilbert matrix of order 8 multiplied by 360360 has integer entries and condition number 1.5e10.

    >>> import abspack, numpy as np
    >>> i = np.arange(1, 9)
    >>> A = 360360 // (i[:, None] + i - 1)
    >>> x, rank, change = abspack.lstsq_refined(A, A @ np.ones(8))
    >>> bool(abs(x - 1).max() < 1e-15)
    True
    """
    return _solve_system("lstsq_refined", A, b, tolerance(dep_tol, "dep_tol"))


def _null_space(A, dep_tol, dtype, basis: bool) -> tuple[np.ndarray | None, int]:
    dtype = number_type(dtype, A)
    A = matrix(A, "A", dtype=dtype)
    m, n = A.shape
    # C wants room for n columns, although it writes only n - rank of them.
    Z, rank = output(n, n, dtype=dtype) if basis else None, Int()
    status = typed("nullspace", dtype)(
        m, n, pointer(A), leading(m), tolerance(dep_tol, "dep_tol"), pointer(Z), leading(n), ctypes.byref(rank)
    )
    check(status)
    return Z, rank.value


def nullspace(A: ArrayLike, *, dep_tol: float | None = None, dtype: DTypeLike | None = None) -> np.ndarray:
    """Basis of the null space of ``A``: a matrix ``Z`` with ``n - rank`` columns such that ``A Z = 0``.

    The basis is not orthogonal: it contains an identity matrix in the rows of the unknowns that can be chosen
    freely.  All the solutions of ``A x = b`` are ``solve(A, b).x + Z @ t``, for any ``t``.
    ``dep_tol`` and ``dtype`` are those of :func:`solve`.
    """
    Z, rank = _null_space(A, dep_tol, dtype, basis=True)
    assert Z is not None  # for the type checker
    return Z[:, : Z.shape[1] - rank].copy(order="F")  # the copy releases the unused columns


def rank(A: ArrayLike, *, dep_tol: float | None = None, dtype: DTypeLike | None = None) -> int:
    """Numerical rank of ``A``, as found by the implicit LX algorithm."""
    return _null_space(A, dep_tol, dtype, basis=False)[1]


# ---- optimisation -------------------------------------------------------------------------------


def _symmetric(G) -> np.ndarray:
    """The matrix of a quadratic form."""
    G = matrix(G, "G")
    if G.shape[0] != G.shape[1]:
        raise ValueError(f"G must be square, not {G.shape[0]} x {G.shape[1]}")
    # The library assumes the symmetry without checking it.  Rounding errors are forgiven.
    if G.size and np.abs(G - G.T).max() > 1e-8 * np.abs(G).max():
        raise ValueError("G must be symmetric")
    return G


def _pair(M, v, n: int, names: str) -> tuple[np.ndarray, np.ndarray]:
    """Constraints ``M x = v`` or ``M x <= v``; when they are not given, zero rows."""
    if (M is None) != (v is None):
        raise ValueError(f"{names[0]} and {names[1]} must be given together")
    if M is None:
        return np.empty((0, n), order="F"), np.empty(0)
    M = matrix(M, names[0], columns=n)
    return M, vector(v, names[1], M.shape[0])


def _positive(tol: float) -> float:
    """A tolerance that the C function would replace by its default if it were not positive."""
    if not 0 < tol < np.inf:
        raise ValueError("tol must be a positive number")
    return tol


def _limit(max_iter: int | None, name: str = "max_iter") -> int:
    """Largest number of steps; 0 asks the C function for its default."""
    if max_iter is None:
        return 0
    max_iter = operator.index(max_iter)
    if max_iter < 1:
        raise ValueError(f"{name} must be at least 1")
    return max_iter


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
    G = _symmetric(G)
    n = G.shape[0]
    g = vector(g, "g", n)
    C, c = _pair(C, c, n, "Cc")
    k = C.shape[0]
    x, multipliers, independent = output(n), output(k), Int()
    status = lib.absp_dkkt(
        n, k, pointer(G), leading(n), pointer(g), pointer(C), leading(k), pointer(c),
        tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"),
        pointer(x), pointer(multipliers), ctypes.byref(independent),
    )  # fmt: skip
    check(status)  # no partial result: in case of error x is not meaningful
    return KktSolution(x, multipliers, independent.value)


def qp(
    G: ArrayLike,
    g: ArrayLike,
    A: ArrayLike | None = None,
    b: ArrayLike | None = None,
    C: ArrayLike | None = None,
    d: ArrayLike | None = None,
    *,
    tol: float = 1e-10,
    dep_tol: float | None = None,
    max_iter: int | None = None,
) -> QpSolution:
    """Strictly convex quadratic programming with equations and inequalities::

        minimise  1/2 x'G x - g'x     subject to   A x = b ,   C x <= d

    Note the **minus** sign before ``g``, as in :func:`kkt`.  The method is the dual active-set one of Goldfarb
    and Idnani, whose steps are updates of Xia's form of the ABS matrix.  No feasible point is needed to start.

    With ``G`` the identity and ``g = x0`` the result is the point of the feasible set nearest to ``x0``.
    For many programs that differ only in ``g``, ``b`` and ``d``, :class:`QpSequence` is faster.

    Parameters
    ----------
    G : (n, n) array
        Symmetric and positive definite.
    g : (n,) array
    A, b : (m, n) and (m,) arrays, optional
        The equations; give both or neither.  Redundant rows are accepted.
    C, d : (k, n) and (k,) arrays, optional
        The inequalities; give both or neither.  Write ``a'x >= beta`` as ``-a'x <= -beta``.
    tol : float
        Violation accepted, for rows scaled to norm 1, relative to ``|right-hand side| + max|x|``.
    dep_tol : float, optional
        As in :func:`solve`, for the constraints.  Default ``1e-10``.
    max_iter : int, optional
        Largest number of steps, by default ``50 + 20 (m + k + n)``.

    Returns
    -------
    QpSolution
        ``(x, y, z, iterations)``.

    Raises
    ------
    IncompatibleError
        No point satisfies the constraints; :func:`feasible` gives a proof.
    NotPositiveDefiniteError
        ``G`` is not positive definite.
    NotConvergedError
        ``max_iter`` was reached.  ``result`` is the last point, which violates some constraints.

    Examples
    --------
    The point nearest to (2, 1) with ``x + y <= 1``:

    >>> import abspack
    >>> abspack.qp([[1, 0], [0, 1]], [2, 1], C=[[1, 1]], d=[1]).x.round(6) + 0  # + 0 turns -0 into 0
    array([1., 0.])
    """
    G = _symmetric(G)
    n = G.shape[0]
    g = vector(g, "g", n)
    A, b = _pair(A, b, n, "Ab")
    C, d = _pair(C, d, n, "Cd")
    m, k = A.shape[0], C.shape[0]
    x, y, z, iterations = output(n), output(m), output(k), Int()
    status = lib.absp_dqp(
        n, m, k, pointer(G), leading(n), pointer(g),
        pointer(A), leading(m), pointer(b), pointer(C), leading(k), pointer(d),
        _positive(tol), tolerance(dep_tol, "dep_tol"), _limit(max_iter),
        pointer(x), pointer(y), pointer(z), ctypes.byref(iterations),
    )  # fmt: skip
    result = QpSolution(x, y, z, iterations.value)
    check(status, result if status == 3 else None)  # x means something only if the limit was reached
    return result


def feasible(
    A: ArrayLike | None = None,
    b: ArrayLike | None = None,
    C: ArrayLike | None = None,
    d: ArrayLike | None = None,
    *,
    tol: float = 1e-10,
    dep_tol: float | None = None,
    max_iter: int | None = None,
) -> np.ndarray:
    """A point ``x`` with ``A x = b`` and ``C x <= d``, or a proof that there is none.

    Give at least one of the two pairs.  Any shape and rank are accepted.  ``tol`` and ``dep_tol`` are those of
    :func:`qp`; ``max_iter`` is by default ``200 + 20 (k + n)``.

    Raises
    ------
    IncompatibleError
        There is no such point, and ``result`` is the proof, a :class:`Certificate`.
    NotConvergedError
        Undecided, because of ``max_iter`` or of rounding errors.  ``result`` is the last point.

    Examples
    --------
    >>> import abspack
    >>> abspack.feasible(C=[[1], [-1]], d=[3, -3])      # x <= 3 and x >= 3
    array([3.])
    >>> try:
    ...     abspack.feasible(C=[[1], [-1]], d=[1, -3])  # x <= 1 and x >= 3
    ... except abspack.IncompatibleError as error:
    ...     print(error.result.z)                       # half of the first plus half of the second: 0 <= -1
    [0.5 0.5]
    """
    if A is None and C is None:
        raise ValueError("give A and b, or C and d, or all of them")
    n = matrix(A, "A").shape[1] if A is not None else matrix(C, "C").shape[1]
    A, b = _pair(A, b, n, "Ab")
    C, d = _pair(C, d, n, "Cd")
    m, k = A.shape[0], C.shape[0]
    x, y, z = output(n), output(m), output(k)
    status = lib.absp_dfeasible(
        n, m, k, pointer(A), leading(m), pointer(b), pointer(C), leading(k), pointer(d),
        _positive(tol), tolerance(dep_tol, "dep_tol"), _limit(max_iter), pointer(x), pointer(y), pointer(z), None,
    )  # fmt: skip
    check(status, Certificate(y, z) if status == 1 else x)
    return x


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
    IncompatibleError
        No ``x`` satisfies the constraints.  ``result.y`` proves it.  Let ``g = A'y`` and let ``s`` be the sum of
        ``upper_j max(g_j, 0)`` over the finite upper bounds: ``g_j <= 0`` where there is no upper bound, and
        ``b'y - s = 1``, while a solution would give ``b'y = g'x <= s``.
    UnboundedError
        The constraints have solutions, but ``c'x`` decreases without limit.  ``result.x`` is **not** a solution: it is the
        direction that proves it, with ``A x = 0``, ``x >= 0``, ``c'x = -1`` and ``x_j = 0`` where ``upper_j`` is finite.
    NotConvergedError
        ``result`` is the best point found.

    Examples
    --------
    >>> import abspack
    >>> abspack.lp([[1, 1, 1]], [4], [-1, -2, 0]).x.round(6)      # maximise x + 2 y with x + y <= 4
    array([0., 4., 0.])
    >>> try:
    ...     abspack.lp([[1, -1]], [0], [-1, 0])                   # maximise x with x = y
    ... except abspack.UnboundedError as error:
    ...     print(error.result.x.round(6))
    [1. 1.]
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
    tol, max_iter = _positive(tol), _limit(operator.index(max_iter))
    x, y, objective, iterations = output(n), output(m), ctypes.c_double(), Int()
    status = lib.absp_dlp(
        m, n, pointer(A), leading(m), pointer(b), pointer(c), pointer(upper), tol, max_iter,
        pointer(x), pointer(y), ctypes.byref(objective), ctypes.byref(iterations),
    )  # fmt: skip
    result = LpSolution(x, y, objective.value, iterations.value)
    check(status, result)
    return result


# ---- random right-hand side ---------------------------------------------------------------------


def _covariance(value, name: str, size: int) -> np.ndarray | None:
    """A covariance matrix, or ``None`` for zero."""
    if value is None:
        return None
    value = matrix(value, name, rows=size, columns=size)
    if value.size and np.abs(value - value.T).max() > 1e-8 * np.abs(value).max():
        raise ValueError(f"{name} must be symmetric")
    return np.asfortranarray((value + value.T) / 2)  # rounding errors are forgiven


def stochastic(
    A: ArrayLike,
    b: ArrayLike,
    b_cov: ArrayLike | None = None,
    *,
    x_mean: ArrayLike | None = None,
    x_cov: ArrayLike | None = None,
    conditional: bool = False,
    dep_tol: float | None = None,
    res_tol: float | None = None,
    sd_tol: float | None = None,
) -> StochasticSolution:
    """Solve ``A x = b`` when ``b`` is random: mean and covariance of the solution.

    The solution is ``x1 - G (A x1 - b)``, where ``x1`` is a starting point independent of ``b``.  It is normal
    if ``b`` and ``x1`` are.  Without ``x_mean`` and ``x_cov``, ``x1 = 0``.  When there are many solutions, the
    one of smallest total variance is chosen (Huang's method, ``G`` is the pseudoinverse of ``A``).

    Parameters
    ----------
    A : (m, n) array
        Not random.
    b : (m,) array
        Mean of the right-hand side.
    b_cov : (m, m) array, optional
        Its covariance matrix.  Without it ``b`` is constant.
    x_mean : (n,) array, optional
    x_cov : (n, n) array, optional
        Mean and covariance of the starting point.
    conditional : bool
        If true, ``x_mean`` and ``x_cov`` describe what is known of ``x`` beforehand, a normal law, and the result
        is that law **conditioned** on ``A x = b`` (weighted Huang method).  ``x_cov`` is then required.
    dep_tol, res_tol : float, optional
        As in :func:`solve`, but the default ``dep_tol`` is ``1e-10``.
    sd_tol : float, optional
        A redundant equation is compatible only if its violation is zero with probability 1: its standard
        deviation must be below ``sd_tol`` times the size of the terms.  Default ``1e-6``.

    Returns
    -------
    StochasticSolution
        ``(x, cov, G, rank)``.

    Raises
    ------
    IncompatibleError
        There is no solution, for example when two equal rows of ``A`` have independent right-hand sides.
    NotPositiveDefiniteError
        ``conditional`` and ``x_cov`` is not positive semidefinite (only partly detected).
    NotConvergedError
        Numbers at the limits of double precision spoiled a step; there is no answer.

    Examples
    --------
    >>> import abspack
    >>> r = abspack.stochastic([[1, 1]], [2], [[4]])  # x + y = b, b ~ N(2, 4)
    >>> r.x
    array([1., 1.])
    >>> r.cov
    array([[1., 1.],
           [1., 1.]])
    """
    A = matrix(A, "A")
    m, n = A.shape
    b = vector(b, "b", m)
    b_cov = _covariance(b_cov, "b_cov", m)
    x_cov = _covariance(x_cov, "x_cov", n)
    if x_mean is not None:
        x_mean = vector(x_mean, "x_mean", n)
    if conditional and x_cov is None:
        raise ValueError("x_cov is required with conditional=True")
    x, cov, G, independent = output(n), output(n, n), output(n, m), Int()
    status = lib.absp_dstochastic(
        int(bool(conditional)), m, n, pointer(A), leading(m), pointer(b), pointer(b_cov), leading(m),
        pointer(x_mean), pointer(x_cov), leading(n),
        tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"), tolerance(sd_tol, "sd_tol"),
        pointer(x), pointer(cov), leading(n), pointer(G), leading(n), ctypes.byref(independent),
    )  # fmt: skip
    check(status)  # no partial result
    return StochasticSolution(x, cov, G, independent.value)
