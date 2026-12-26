"""Band matrices, also with some full rows and columns at the end."""

from __future__ import annotations

import ctypes
import operator
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from ._capi import Callback, Int, Row, check, lib, matrix, output, pointer, tolerance, vector, view
from ._functions import Solution


def _widths(bands) -> tuple[int, int]:
    """The pair (kl, ku)."""
    try:
        kl, ku = bands
    except (TypeError, ValueError):
        raise ValueError("bands must be the pair (kl, ku)") from None
    return _count(kl, "kl"), _count(ku, "ku")


def _count(value, name: str) -> int:
    number = operator.index(value)
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def banded_solve(
    bands: tuple[int, int],
    ab: ArrayLike,
    b: ArrayLike,
    last_cols: ArrayLike | None = None,
    last_rows: ArrayLike | None = None,
    *,
    dep_tol: float | None = None,
    res_tol: float | None = None,
) -> Solution:
    """Solve ``A x = b`` for a band matrix of any shape and rank, also with some full columns and rows at the end::

        A = [ B  E ]     B  band matrix: kl diagonals below the main one, ku above
            [  C   ]     E  the last p columns, C the last q rows, both full

    ``B`` may be singular.  Periodic problems have this form, with ``p = q = 1``.  The method is the implicit LX algorithm with a
    moving window: about ``n (kl + p + q) (ku + p)`` operations.  Up to two diagonals on each side it is as fast as LAPACK.

    Parameters
    ----------
    bands : (kl, ku)
        Number of diagonals of ``B`` below and above the main one.
    ab : (kl + ku + 1, n - p) array
        The diagonals of ``B``, one per row, as in :func:`scipy.linalg.solve_banded`: ``ab[ku + i - j, j] = B[i, j]``.  The places
        outside the matrix must contain finite numbers, which are not used.
    b : (m,) array
    last_cols : (m - q, p) array, optional
    last_rows : (q, n) array, optional
        All the elements of these rows, those in the last columns included.
    dep_tol, res_tol : float, optional
        As in :func:`solve`, but the default ``dep_tol`` is ``1e-10``.

    Returns
    -------
    Solution
        The pair ``(x, rank)``, with ``x`` a basic solution.

    Raises
    ------
    IncompatibleError
        The equations contradict each other.
    NotConvergedError
        Rounding errors were too large.

    Examples
    --------
    A periodic problem, ``3 x[i] - x[i-1] - x[i+1] = 1`` for ``i`` modulo 5:

    >>> import abspack
    >>> ab = [[-1] * 4, [3] * 4, [-1] * 4]
    >>> abspack.banded_solve((1, 1), ab, [1] * 5, [[-1], [0], [0], [-1]], [[-1, 0, 0, -1, 3]]).x.round(6).tolist()
    [1.0, 1.0, 1.0, 1.0, 1.0]
    """
    kl, ku = _widths(bands)
    ab = matrix(ab, "ab")
    if ab.shape[0] != kl + ku + 1:
        raise ValueError(f"ab must have kl + ku + 1 = {kl + ku + 1} rows, not {ab.shape[0]}")
    rows = None if last_rows is None else matrix(last_rows, "last_rows")
    q = 0 if rows is None else rows.shape[0]
    b = vector(b, "b", np.size(b))
    m = b.size
    if q > m:
        raise ValueError(f"last_rows has {q} rows, more than the {m} elements of b")
    cols = None if last_cols is None else matrix(last_cols, "last_cols")
    if cols is not None and cols.shape[0] != m - q:
        raise ValueError(f"last_cols must have {m - q} rows, not {cols.shape[0]}")
    p = 0 if cols is None else cols.shape[1]
    n = ab.shape[1] + p
    if rows is not None and rows.shape[1] != n:
        raise ValueError(f"last_rows must have {n} columns, not {rows.shape[1]}")
    x, rank = output(n), Int()
    status = lib.absp_dbanded_solve(
        m, n, kl, ku, q, p, pointer(ab), kl + ku + 1, None if cols is None else pointer(cols), max(1, m - q),
        None if rows is None else pointer(rows), max(1, q), pointer(b), tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"),
        pointer(x), ctypes.byref(rank),
    )  # fmt: skip
    result = Solution(x, rank.value)
    check(status, None if status == 1 else result)  # incompatible: x is not meaningful
    return result


def banded_rows(
    row: Callable[[int], ArrayLike],
    b: ArrayLike,
    bands: tuple[int, int],
    n: int | None = None,
    *,
    border_rows: int = 0,
    border_cols: int = 0,
    dep_tol: float | None = None,
    res_tol: float | None = None,
) -> Solution:
    """As :func:`banded_solve`, with the rows of ``A`` computed one at a time by a function and never stored.

    It is meant for a matrix full below the diagonal with few diagonals above it, ``bands = (m, ku)``: for example an
    equation with an integral over the past.  Such a matrix has ``n**2 / 2`` elements, but the memory needed is only about
    ``2 n (ku + 1)`` numbers.

    Parameters
    ----------
    row : callable
        ``row(i)`` returns the elements of row ``i`` from column 0 on.  They can be fewer than ``n``: the others are zero.
        Elements outside the band and the border are ignored.  Each row is asked for once, the full ones first.
    b : (m,) array
    bands : (kl, ku)
        Diagonals below and above the main one.  They can be larger than the matrix.
    n : int, optional
        Number of unknowns; the default is ``m``.
    border_rows, border_cols : int
        How many rows and columns at the end are full.
    dep_tol, res_tol : float, optional
        As in :func:`banded_solve`.

    Returns
    -------
    Solution
        The pair ``(x, rank)``.  As each row is seen only once, the solution is not checked at the end.

    Raises
    ------
    IncompatibleError
        The equations contradict each other.
    NotConvergedError
        A row contains NaN or infinity, or a number became too large.

    Examples
    --------
    >>> import abspack
    >>> import numpy as np
    >>> abspack.banded_rows(lambda i: np.ones(i + 1), [1, 2, 3], (3, 0)).x.tolist()
    [1.0, 1.0, 1.0]
    """
    kl, ku = _widths(bands)
    b = vector(b, "b", np.size(b))
    m = b.size
    n = m if n is None else _count(n, "n")
    q, p = _count(border_rows, "border_rows"), _count(border_cols, "border_cols")
    if q > m or p > n:
        raise ValueError("the border is larger than the matrix")

    def call(i, a, _):
        values = np.asarray(row(i), dtype=np.float64)
        if values.ndim != 1 or values.size > n:
            raise ValueError(f"row must return at most {n} numbers, not an array of shape {values.shape}")
        view(a, n)[: values.size] = values

    callback = Callback(Row, call)
    x, rank = output(n), Int()
    status = lib.absp_dbanded_rows(
        m, n, kl, ku, q, p, callback.pointer, None, pointer(b), tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"),
        pointer(x), ctypes.byref(rank),
    )  # fmt: skip
    callback.raise_error()
    check(status, None)
    return Solution(x, rank.value)
