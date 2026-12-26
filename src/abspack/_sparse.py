"""Sparse matrices and iterative methods."""

from __future__ import annotations

import ctypes
import operator
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._capi import (
    Callback,
    Int,
    Product,
    check,
    integer_pointer,
    lib,
    matrix,
    output,
    pointer,
    tolerance,
    vector,
    view,
)
from ._functions import Solution, _limit, _positive

_PIVOTING = {"sparse": 0, "largest": 1}  # ABSP_PIVOT_...
_SECANT = {"explicit": 0, "least_change": 1, "general": 2, "definite": 3}  # ABSP_SECANT_...
_METHODS = {  # ABSP_CG, ...
    "cg": 0, "gmres": 1, "lsqr": 2, "craig": 3, "abs-cg": 4, "abs-gmres": 5, "abs-lsqr": 6, "abs-craig": 7,
    "fridman": 8, "bicg": 9,
}  # fmt: skip


class KrylovSolution(NamedTuple):
    """Result of :func:`krylov`."""

    #: the solution
    x: np.ndarray
    #: iterations performed
    iterations: int
    #: ``||b - A x|| / ||b||``, or ``||A'(b - A x)|| / ||A'b||`` for the two LSQR, computed from ``x``
    residual: float
    #: the same quantity as seen by the method, at the start and after each iteration
    history: np.ndarray


class SparseKktSolution(NamedTuple):
    """Result of :func:`sparse_kkt`."""

    #: the minimiser
    x: np.ndarray
    #: Lagrange multipliers, one per constraint: ``G x + C' multipliers = g``
    multipliers: np.ndarray
    #: number of independent constraints
    rank: int
    #: iterations of the conjugate gradients
    iterations: int


class SparseLstsqSolution(NamedTuple):
    """Result of :func:`sparse_lstsq`."""

    #: the solution of minimum norm
    x: np.ndarray
    #: numerical rank
    rank: int
    #: ``||b - A x||``
    residual: float


def choice(value: str, names: dict[str, int], what: str) -> int:
    """The number that the C library uses for a name."""
    try:
        return names[value]
    except (KeyError, TypeError):
        raise ValueError(f"{what} must be one of {', '.join(map(repr, names))}, not {value!r}") from None


def _rows(value, name: str, canonical: bool = False) -> tuple[tuple[int, int], np.ndarray, np.ndarray, np.ndarray]:
    """Size and the three arrays (row_ptr, col, val) of a matrix, sparse (SciPy) or not.

    With ``canonical`` the elements repeated in the same place are added together.  The zeros stored are always kept.
    """
    if hasattr(value, "tocsr"):  # any sparse matrix or array of SciPy, which is not imported here
        if len(value.shape) != 2:
            raise ValueError(f"{name} must have 2 dimensions, not {len(value.shape)}")
        S = value.tocsr()
        if canonical and not S.has_canonical_format:
            S = S.copy()  # it may be the user's matrix itself
            S.sum_duplicates()
        row_ptr, col, val, shape = S.indptr, S.indices, vector(S.data, name, S.data.size), S.shape
    else:
        M = matrix(value, name)
        i, col = np.nonzero(M)  # in the order of the rows
        row_ptr = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=M.shape[0]))])
        val, shape = M[i, col], M.shape
    return (
        (int(shape[0]), int(shape[1])),
        np.ascontiguousarray(row_ptr, np.int64),
        np.ascontiguousarray(col, np.int64),
        np.ascontiguousarray(val, np.float64),
    )


def sparse_solve(
    A,
    b: ArrayLike,
    *,
    pivoting: str = "sparse",
    dep_tol: float | None = None,
    res_tol: float | None = None,
) -> Solution:
    """Solve ``A x = b`` for a sparse matrix of any shape and rank, with the implicit LX algorithm.

    As :func:`solve`, it returns a basic solution and the rank.  The solution is checked in all the equations.

    The memory depends on the matrix and on the order of the equations: it is small for a band matrix, and in the
    worst case that of a dense ``n x n`` matrix.  For a large *square nonsingular* system
    ``scipy.sparse.linalg.spsolve`` is much faster.

    Parameters
    ----------
    A : (m, n) sparse matrix or array of SciPy, or anything accepted by :func:`solve`
    b : (m,) array
    pivoting : {"sparse", "largest"}
        ``"sparse"`` saves memory, and is replaced by ``"largest"`` if the check of the solution fails.
    dep_tol, res_tol : float, optional
        As in :func:`solve`, but the default ``dep_tol`` is ``1e-10``.

    Returns
    -------
    Solution
        The pair ``(x, rank)``.

    Raises
    ------
    IncompatibleError
        The equations contradict each other.
    NotConvergedError
        Rounding errors were too large: ``result`` does not satisfy all the equations.

    Examples
    --------
    >>> import abspack
    >>> abspack.sparse_solve([[4, 0, 1], [0, 3, 0]], [4, 6]).rank
    2
    """
    (m, n), row_ptr, col, val = _rows(A, "A")
    b = vector(b, "b", m)
    x, rank = output(n), Int()
    status = lib.absp_dsparse_solve(
        m, n, integer_pointer(row_ptr), integer_pointer(col), pointer(val), pointer(b),
        choice(pivoting, _PIVOTING, "pivoting"), tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"),
        pointer(x), ctypes.byref(rank), None,
    )  # fmt: skip
    result = Solution(x, rank.value)
    check(status, None if status == 1 else result)  # incompatible: x is not meaningful
    return result


def sparse_lstsq(A, b: ArrayLike, *, dep_tol: float | None = None) -> SparseLstsqSolution:
    """Minimise ``||A x - b||`` for a sparse matrix whose rows have their nonzeros close together (bands, splines).

    Any shape and rank: of all the solutions, the one of minimum norm.  The method is a QR factorisation by rows, without
    iterations.  If ``w`` is the distance between the first and the last nonzero of a row, it needs about ``m w**2`` operations and
    ``n w`` numbers of memory.  The rows can be in any order.  Any pattern is accepted, but if the nonzeros are far apart the cost
    is that of a dense matrix: then :func:`krylov` with ``"lsqr"`` may be better.

    Parameters
    ----------
    A : (m, n) sparse matrix or array of SciPy, or anything accepted by :func:`lstsq`
    b : (m,) array
    dep_tol : float, optional
        A column is a combination of the previous ones if its new part is below ``dep_tol`` times its size.  The default is ``1e-11``.

    Returns
    -------
    SparseLstsqSolution
        The triple ``(x, rank, residual)``.

    Examples
    --------
    >>> import abspack
    >>> x, rank, residual = abspack.sparse_lstsq([[1, 0], [1, 1], [0, 1]], [1, 0, 1])
    >>> x.round(6).tolist(), rank
    ([0.333333, 0.333333], 2)
    """
    (m, n), row_ptr, col, val = _rows(A, "A")
    b = vector(b, "b", m)
    x, residual, rank = output(n), ctypes.c_double(), Int()
    status = lib.absp_dsparse_lstsq(
        m, n, integer_pointer(row_ptr), integer_pointer(col), pointer(val), pointer(b), tolerance(dep_tol, "dep_tol"),
        pointer(x), ctypes.byref(residual), ctypes.byref(rank),
    )  # fmt: skip
    check(status, None)
    return SparseLstsqSolution(x, rank.value, residual.value)


def sparse_minnorm(
    A,
    b: ArrayLike,
    *,
    dep_tol: float | None = None,
    res_tol: float | None = None,
) -> Solution:
    """The solution of ``A x = b`` of minimum norm, for a sparse matrix whose columns have their nonzeros close together.

    Any shape and rank.  The method is Huang's, with the matrix ``H`` kept as a product of reflections; the cost is that of
    :func:`sparse_lstsq` for the transposed matrix.

    Parameters
    ----------
    A : (m, n) sparse matrix or array of SciPy, or anything accepted by :func:`minnorm`
    b : (m,) array
    dep_tol : float, optional
        An equation is a combination of others if its new part is below ``dep_tol`` times its size.  The default is ``1e-11``.
    res_tol : float, optional
        As in :func:`solve`.

    Returns
    -------
    Solution
        The pair ``(x, rank)``.

    Raises
    ------
    IncompatibleError
        No ``x`` satisfies all the equations.

    Examples
    --------
    >>> import abspack
    >>> abspack.sparse_minnorm([[1, 1, 0], [0, 1, 1]], [3, 3]).x.round(6).tolist()
    [1.0, 2.0, 1.0]
    """
    (m, n), row_ptr, col, val = _rows(A, "A")
    b = vector(b, "b", m)
    x, rank = output(n), Int()
    status = lib.absp_dsparse_minnorm(
        m, n, integer_pointer(row_ptr), integer_pointer(col), pointer(val), pointer(b),
        tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"), pointer(x), None, ctypes.byref(rank),
    )  # fmt: skip
    check(status, None)
    return Solution(x, rank.value)


def sparse_secant(B, d: ArrayLike, y: ArrayLike, method: str = "explicit", *, fixed=None):
    """Quasi-Newton update of a sparse matrix: a matrix ``B1`` close to ``B``, with the same pattern and ``B1 d = y``.

    In a quasi-Newton method ``d`` is the step and ``y`` the change of the gradient, or of the values of the equations.

    Parameters
    ----------
    B : (m, n) sparse matrix or array of SciPy, or an ordinary matrix
        In a sparse matrix the elements stored may change, **zeros included**, and the others stay zero.  In an ordinary matrix the
        elements different from zero may change.  The symmetric methods need a symmetric matrix, both triangles given.
    d : (n,) array
    y : (m,) array
    method : {"explicit", "least_change", "general", "definite"}
        ``"explicit"``: symmetric, one row after the other with an explicit formula (Spedicato and Zhao 1993).
        ``"least_change"``: symmetric, the nearest to ``B`` (Marwil, Toint), with twice the work.
        ``"general"``: not symmetric, any shape (Schubert).
        ``"definite"``: symmetric positive definite, ``"explicit"`` followed by a correction if needed.
    fixed : (m, n) matrix, sparse or not, optional
        Different from zero, or true, where the element of ``B`` must not change.  Symmetric for the symmetric methods.

    Returns
    -------
    B1 : sparse if ``B`` is sparse, by rows (CSR); otherwise an array

    Raises
    ------
    IncompatibleError
        Some rows cannot satisfy the equation, because ``d`` is zero at all their elements that may change.  ``result`` satisfies
        it in the other rows.
    NotPositiveDefiniteError
        No definite matrix was found.  There is none if ``d'y <= 0``.  ``result`` is that of ``"explicit"``.

    Examples
    --------
    >>> import abspack
    >>> abspack.sparse_secant([[2, 1, 0], [1, 2, 1], [0, 1, 2]], [1, 0, 0], [3, 2, 0])
    array([[3., 2., 0.],
           [2., 2., 1.],
           [0., 1., 2.]])
    """
    code = choice(method, _SECANT, "method")
    (m, n), row_ptr, col, val = _rows(B, "B", canonical=True)
    d, y = vector(d, "d", n), vector(y, "y", m)
    kept = None
    if fixed is not None:
        shape, where, columns, marks = _rows(fixed, "fixed")
        if shape != (m, n):
            raise ValueError(f"fixed must have the shape of B, {(m, n)}, not {shape}")
        # Each element is identified by one number, its position in the order of the rows.
        places = np.repeat(np.arange(m) * n, np.diff(row_ptr)) + col
        marked = (np.repeat(np.arange(m) * n, np.diff(where)) + columns)[marks != 0]
        kept = np.isin(places, marked).astype(np.intc)
    new, failed = output(val.size), Int(-1)
    status = lib.absp_dsparse_secant(
        code, m, n, integer_pointer(row_ptr), integer_pointer(col), pointer(val),
        None if kept is None else kept.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), pointer(d), pointer(y),
        pointer(new), ctypes.byref(failed),
    )  # fmt: skip
    if status not in (0, 1, 4):
        check(status)
    if hasattr(B, "tocsr"):
        result = type(B.tocsr())((new, col, row_ptr), shape=(m, n))
    else:
        result = np.zeros((m, n))
        result[np.repeat(np.arange(m), np.diff(row_ptr)), col] = new
    message = None
    if status == 1:
        message = f"row {failed.value} cannot satisfy the equation: d is zero at all its elements that may change"
    check(status, result, message)
    return result


def _stored(method: str, restart, reorthogonalize) -> int:
    """The argument ``restart`` of the C function, which has two meanings."""
    if method in ("cg", "craig", "fridman"):
        if restart is not None:
            raise ValueError(f"{method!r} has no restart")
        if reorthogonalize is True:
            return -1  # all of them
        return 0 if reorthogonalize is False else _limit(reorthogonalize)
    if reorthogonalize is not False:
        raise ValueError("reorthogonalize is only for 'cg', 'craig' and 'fridman'")
    if method in ("lsqr", "bicg") and restart is not None:
        raise ValueError(f"{method!r} has no restart")
    return _limit(restart)


def krylov(
    A,
    b: ArrayLike,
    method: str,
    *,
    tol: float = 1e-8,
    max_iter: int | None = None,
    restart: int | None = None,
    reorthogonalize: bool | int = False,
) -> KrylovSolution:
    """Solve ``A x = b``, or a least-squares problem, by an iterative method that starts from ``x = 0``.

    ================  ==========================================  =====================  ===================
    method            problem                                     products per iteration  vectors stored
    ================  ==========================================  =====================  ===================
    ``"cg"``          ``A`` symmetric positive definite           1                      none
    ``"gmres"``       ``A`` square                                1                      1 per iteration
    ``"lsqr"``        least squares, any shape                    2                      none
    ``"craig"``       minimum norm, any shape, compatible system  2                      none
    ``"abs-cg"``      as ``"cg"``                                 1                      2 per iteration
    ``"abs-gmres"``   as ``"gmres"``                              2                      2 per iteration
    ``"abs-lsqr"``    as ``"lsqr"``                               3                      2 per iteration
    ``"abs-craig"``   as ``"craig"``                              3 or 4                 4 per iteration
    ``"fridman"``     ``A`` symmetric, also indefinite            1                      none
    ``"bicg"``        ``A`` square                                2                      none
    ================  ==========================================  =====================  ===================

    The ``abs-`` methods are the others written as members of the ABS class.  With exact arithmetic they would
    give the same points; with rounding they often need fewer iterations on ill-conditioned problems, because every
    direction is corrected against all the previous ones.  ``"cg"`` with ``reorthogonalize=True`` has a similar
    effect at a lower cost.

    ``"fridman"`` (Fridman's method, computed in the same way as SYMMLQ) is meant for symmetric matrices with eigenvalues of both signs.  It
    reduces the error at every step; the residual may grow for a while.  ``"bicg"`` (biconjugate gradients) can stop on a division by
    zero: then try ``"gmres"`` or ``"lsqr"``.

    Parameters
    ----------
    A : matrix, sparse matrix or operator
        An array, a sparse matrix of SciPy, or an object with ``shape``, ``matvec(x)`` and, for the methods other than
        ``"cg"``, ``"abs-cg"``, ``"gmres"`` and ``"fridman"``, ``rmatvec(x)``, such as
        ``scipy.sparse.linalg.LinearOperator``.  For the two CG and Fridman the symmetry is not checked.
    b : (m,) array
    method : str
    tol : float
        Value of ``residual`` at which the iteration stops.  ``"lsqr"`` also stops when ``||b - A x|| <= tol ||b||``.
    max_iter : int, optional
        By default ``2 n``, and ``2 max(m, n)`` for the two Craig.
    restart : int, optional
        For ``"gmres"`` and the ``abs-`` methods: iterations after which the stored vectors are forgotten.  It limits the
        memory, and may slow down or prevent convergence.
    reorthogonalize : bool or int
        For ``"cg"`` and ``"craig"``: correct each residual against all the previous ones, or the latest few.  For
        ``"fridman"``: the same for the directions.

    Returns
    -------
    KrylovSolution
        ``(x, iterations, residual, history)``.

    Raises
    ------
    NotConvergedError
        ``result`` is the last point (the best one for the ``abs-`` methods, Fridman and BiCG).  The residual is computed again from ``x``
        before declaring success.
    NotPositiveDefiniteError
        ``"cg"`` found that the matrix is not positive definite.

    Examples
    --------
    >>> import abspack
    >>> r = abspack.krylov([[4, 1], [1, 3]], [5, 4], "cg")
    >>> r.x.round(6), r.iterations
    (array([1., 1.]), 2)
    """
    number = choice(method, _METHODS, "method")
    callback = None
    if hasattr(A, "matvec") and not hasattr(A, "tocsr"):
        m, n = map(operator.index, A.shape)

        def product(transposed, x, y, _):
            size, name, apply = (n, "rmatvec", A.rmatvec) if transposed else (m, "matvec", A.matvec)
            view(y, size)[:] = vector(np.ravel(apply(view(x, m if transposed else n).copy())), name, size)

        callback = Callback(Product, product)
        function, data = lib.absp_dkrylov, (callback.pointer, None)
    else:
        (m, n), *arrays = _rows(A, "A")
        function = lib.absp_dsparse_krylov
        data = integer_pointer(arrays[0]), integer_pointer(arrays[1]), pointer(arrays[2])
    b = vector(b, "b", m)
    if m == 0 or n == 0:
        raise ValueError("A must have at least one row and one column")
    if m != n and method in ("cg", "abs-cg", "gmres", "abs-gmres", "fridman", "bicg"):
        raise ValueError(f"{method!r} needs a square matrix, not {m} x {n}")
    # The default of the library, needed here to know the size of the history.
    steps = _limit(max_iter) or 2 * (max(m, n) if "craig" in method else n)
    x, iterations, residual, history = output(n), Int(), ctypes.c_double(), output(steps + 1)
    status = function(
        number, m, n, *data, pointer(b), _positive(tol), steps, _stored(method, restart, reorthogonalize),
        pointer(x), ctypes.byref(iterations), ctypes.byref(residual), pointer(history),
    )  # fmt: skip
    if callback:
        callback.raise_error()
    result = KrylovSolution(x, iterations.value, residual.value, history[: iterations.value + 1].copy())
    check(status, result)
    return result


def sparse_kkt(
    G,
    g: ArrayLike,
    C=None,
    c: ArrayLike | None = None,
    *,
    tol: float = 1e-10,
    dep_tol: float | None = None,
    max_iter: int | None = None,
) -> SparseKktSolution:
    """Sparse quadratic programming with many unknowns and **few** equality constraints::

        minimise  1/2 x'G x - g'x     subject to   C x = c

    Note the **minus** sign before ``g``, as in :func:`kkt`.  The method is the conjugate gradient one, projected on the
    constraints by Huang's method and preconditioned by an incomplete Cholesky factorization of ``G``, when there is one.
    Besides the matrices it stores about ``k n`` numbers, for ``k`` constraints, and as many as the nonzeros of ``G``.

    Parameters
    ----------
    G : (n, n) sparse matrix or array of SciPy, or an array
        Symmetric, and positive definite on the null space of ``C``.
    g : (n,) array
    C, c : (k, n) sparse matrix or array, and (k,) array, optional
        The constraints; they may be redundant.  Give both or neither.
    tol : float
        Projected residual at which the iteration stops, relative to the projections of ``g`` and of ``G x``
        at the starting point.
    dep_tol : float, optional
        As in :func:`solve`, for the constraints.  Default ``1e-10``.
    max_iter : int, optional
        By default ``n``.

    Returns
    -------
    SparseKktSolution
        ``(x, multipliers, rank, iterations)``.

    Raises
    ------
    IncompatibleError
        The constraints contradict each other.
    NotPositiveDefiniteError
        ``G`` is not positive definite on the null space of ``C``.
    NotConvergedError
        ``result`` is the last point, which satisfies the constraints.
    """
    (n, columns), *G_arrays = _rows(G, "G")
    if n != columns or n == 0:
        raise ValueError(f"G must be square and not empty, not {n} x {columns}")
    g = vector(g, "g", n)
    if (C is None) != (c is None):
        raise ValueError("C and c must be given together")
    (k, columns), *C_arrays = _rows(np.empty((0, n)) if C is None else C, "C")
    if columns != n:
        raise ValueError(f"C must have {n} columns, not {columns}")
    c = np.empty(0) if c is None else vector(c, "c", k)
    x, multipliers, rank, iterations = output(n), output(k), Int(), Int()
    status = lib.absp_dsparse_kkt(
        n, k, integer_pointer(G_arrays[0]), integer_pointer(G_arrays[1]), pointer(G_arrays[2]), pointer(g),
        integer_pointer(C_arrays[0]), integer_pointer(C_arrays[1]), pointer(C_arrays[2]), pointer(c),
        _positive(tol), tolerance(dep_tol, "dep_tol"), _limit(max_iter),
        pointer(x), pointer(multipliers), ctypes.byref(rank), ctypes.byref(iterations),
    )  # fmt: skip
    if status == -5:
        raise ValueError("G must be symmetric")
    result = SparseKktSolution(x, multipliers, rank.value, iterations.value)
    check(status, result if status == 3 else None)
    return result
