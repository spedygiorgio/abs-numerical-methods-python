"""Nonlinear equations, nonlinear least squares, minimum of a function under linear constraints."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ._capi import (
    Callback,
    Equations,
    Int,
    Objective,
    Residuals,
    check,
    integer_pointer,
    leading,
    lib,
    output,
    pointer,
    vector,
    view,
)
from ._functions import _limit, _pair, _positive
from ._sparse import _rows, choice

_METHODS = {"implicit_lu": 0, "huang": 1, "newton": 2, "quasi_newton": 3}  # ABSP_NL_...
_LS_METHODS = {"predicted": 0, "refreshed": 1, "gauss_newton": 2, "columns": 3}  # ABSP_NLS_...
_HESSIANS = {"explicit": 0, "least_change": 1, "differences": 4}  # ABSP_SECANT_..., ABSP_HESSIAN_DIFFERENCES


class NonlinearSolution(NamedTuple):
    """Result of :func:`nonlinear`."""

    #: the solution
    x: np.ndarray
    #: largest ``|f_i(x)|``
    residual: float
    #: iterations performed
    iterations: int
    #: calls of ``f``
    evaluations: int


class NonlinearLstsqSolution(NamedTuple):
    """Result of :func:`nonlinear_lstsq`."""

    #: the minimiser
    x: np.ndarray
    #: sum of the squares of ``f(x)``
    sum_squares: float
    #: iterations performed
    iterations: int
    #: calls of ``f``
    evaluations: int


class MinimizeSolution(NamedTuple):
    """Result of :func:`minimize`: the multipliers satisfy ``gradient(x) + A'y + C'z = 0``."""

    #: the minimiser
    x: np.ndarray
    #: multipliers of the equations ``A x = b``
    y: np.ndarray
    #: multipliers of the inequalities ``C x <= d``: never negative, zero where ``C x < d``
    z: np.ndarray
    #: ``f(x)``
    value: float
    #: iterations performed
    iterations: int
    #: calls of ``f``
    evaluations: int


class SparseMinimizeSolution(NamedTuple):
    """Result of :func:`sparse_minimize`."""

    #: the minimiser
    x: np.ndarray
    #: ``f(x)``
    value: float
    #: the derivatives at ``x``
    gradient: np.ndarray
    #: iterations performed
    iterations: int
    #: calls of ``f`` and ``gradient``
    evaluations: int


def _values(value, name: str, shape: tuple[int, ...]) -> np.ndarray:
    """What a function of the user returned.  NaN and infinity are allowed: "not defined here"."""
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise TypeError(f"{name} must return real numbers, not {array.dtype}")
    if array.shape != shape:
        raise ValueError(f"{name} must return an array of shape {shape}, not {array.shape}")
    return array


def _start(x0) -> np.ndarray:
    x0 = vector(x0, "x0", np.size(x0))
    if x0.size == 0:
        raise ValueError("x0 is empty")
    return x0


def _objective(f: Callable, gradient: Callable | None, n: int) -> Callback:
    """The C callback for a function of n unknowns and its gradient."""

    def call(x, value, slope, _):
        point = view(x, n)
        value[0] = _values(f(point.copy()), "f", ())
        if slope:  # NULL when only the value is wanted
            # Where f is not defined the library does not use the gradient, and the user's function might fail.
            defined = np.isfinite(value[0])
            view(slope, n)[:] = _values(gradient(point.copy()), "gradient", (n,)) if defined else np.nan

    return Callback(Objective, call)


def nonlinear(
    f: Callable,
    x0: ArrayLike,
    jacobian: Callable | None = None,
    *,
    method: str = "implicit_lu",
    componentwise: bool = False,
    safeguards: bool = True,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> NonlinearSolution:
    """Solve ``f(x) = 0``, n equations in n unknowns, with the nonlinear ABS methods.

    They treat one equation at a time, each at the point that already satisfies the previous ones.

    Parameters
    ----------
    f : callable
        ``f(x)`` returns the n values.  With ``componentwise=True``, ``f(i, x)`` returns the value of equation ``i`` alone,
        counted from 0.
    x0 : (n,) array
        Starting point.  If the method fails, another one may work.
    jacobian : callable, optional
        ``jacobian(x)`` returns the n x n matrix of the derivatives, one row per equation.  With
        ``componentwise=True``, ``jacobian(i, x)`` returns row ``i``.  Without it derivatives are replaced by differences.
    method : {"implicit_lu", "huang", "newton", "quasi_newton"}
        ``"implicit_lu"`` is Brown's method, ``"huang"`` Brent's one; ``"newton"`` is there for comparison.
        ``"quasi_newton"`` computes the derivatives once and then corrects them: the cheapest iterations, but it fails
        more often from a poor starting point.  With ``componentwise=False`` it takes all the equations at the same point
        (Broyden's method).
    componentwise : bool
        See ``f``.  The methods ``"implicit_lu"`` and ``"huang"`` evaluate the equations at different points: if each can be
        computed alone, this saves most of the work.  If they cannot and there is no ``jacobian``, ``"newton"`` needs
        fewer calls of ``f``.
    safeguards : bool
        Orders the equations by nonlinearity and shortens the steps so that ``f`` decreases.  Without them the methods are
        those published, unpredictable far from a solution.
    tol : float
        Largest ``|f_i(x)|`` accepted.  It is an absolute value: write the equations in sensible units.
    max_iter : int

    Returns
    -------
    NonlinearSolution
        ``(x, residual, iterations, evaluations)``.

    Raises
    ------
    NotConvergedError
        ``result`` is the best point found, and the message says why the method stopped.

    An exception raised by ``f`` or ``jacobian`` stops the computation and reaches the caller.  A point where ``f`` is
    not defined can be answered with NaN: with safeguards the step is then shortened.

    Examples
    --------
    >>> import abspack
    >>> def f(x):
    ...     return [x[0] ** 2 + x[1] ** 2 - 5, x[0] * x[1] - 2]
    >>> abspack.nonlinear(f, [3, 0.5]).x.round(6)
    array([2., 1.])
    """
    x0 = _start(x0)
    n = x0.size

    def adapt(function, name, one, everything):
        """The C callback that calls `function`; the arrays have shape `one` or `everything`."""

        def call(i, x, out, _):
            point = view(x, n).copy()
            if componentwise:
                view(out, int(np.prod(one)))[:] = _values(function(i, point), name, one)
            else:
                # Column-major, as everywhere in the library.
                values = _values(function(point), name, everything)
                view(out, values.size)[:] = values.ravel(order="F")

        return Callback(Equations, call)

    callbacks = [adapt(f, "f", (), (n,))]
    if jacobian is not None:
        callbacks.append(adapt(jacobian, "jacobian", (n,), (n, n)))
    x, residual, iterations, evaluations = output(n), ctypes.c_double(), Int(), Int()
    status = lib.absp_dnonlinear(
        choice(method, _METHODS, "method"), n, int(not componentwise), callbacks[0].pointer,
        callbacks[1].pointer if jacobian is not None else Equations(), None,
        pointer(x0), int(bool(safeguards)), _positive(tol), _limit(max_iter),
        pointer(x), ctypes.byref(residual), ctypes.byref(iterations), ctypes.byref(evaluations),
    )  # fmt: skip
    for callback in callbacks:
        callback.raise_error()
    result = NonlinearSolution(x, residual.value, iterations.value, evaluations.value)
    check(status, result)
    return result


def nonlinear_lstsq(
    f: Callable,
    x0: ArrayLike,
    jacobian: Callable | None = None,
    *,
    jvp: Callable | None = None,
    method: str = "predicted",
    tol: float = 1e-10,
    max_iter: int = 200,
) -> NonlinearLstsqSolution:
    """Minimise the sum of the squares of ``f(x)``, m functions of n unknowns.

    The methods are the orthogonally scaled ABS ones, with Levenberg-Marquardt damping.  The point found is stationary,
    usually a *local* minimum.

    Parameters
    ----------
    f : callable
        ``f(x)`` returns the m values, for example the differences between a model and the data.
    x0 : (n,) array
        Starting point.
    jacobian : callable, optional
        ``jacobian(x)`` returns the m x n matrix of the derivatives.
    jvp : callable, optional
        ``jvp(x, d)`` returns the product of that matrix and the vector ``d``, without computing the matrix.  Give at most one of
        the two; with neither, derivatives are replaced by differences.
    method : {"predicted", "refreshed", "columns", "gauss_newton"}
        ``"predicted"`` takes each column of the derivatives at the point already improved by the previous ones, and
        ``"refreshed"`` adds an evaluation per column, for problems with large residuals.
        ``"columns"`` is as ``"predicted"``, but it computes ``f`` too at each of those points (Spedicato and Huang 1992).
        These three therefore call ``jacobian`` n times or more per iteration, while ``"gauss_newton"`` (Levenberg-Marquardt)
        calls it once: if the whole matrix is expensive, use ``jvp`` or ``"gauss_newton"``.
    tol : float
        Stationary when the cosine of the angle between ``f`` and each direction tried is below ``tol``.  The iteration
        also ends when the sum cannot decrease any more in double precision.
    max_iter : int

    Returns
    -------
    NonlinearLstsqSolution
        ``(x, sum_squares, iterations, evaluations)``.

    Raises
    ------
    NotConvergedError
        ``result`` is the best point found.

    Examples
    --------
    >>> import abspack, numpy as np
    >>> t = np.arange(5)
    >>> y = 3 * np.exp(-0.5 * t)
    >>> abspack.nonlinear_lstsq(lambda p: p[0] * np.exp(p[1] * t) - y, [1, 0]).x.round(6)
    array([ 3. , -0.5])
    """
    if jacobian is not None and jvp is not None:
        raise ValueError("give jacobian or jvp, not both")
    x0 = _start(x0)
    n = x0.size
    first = np.asarray(f(x0.copy()))  # only to know m; the value is used for the first evaluation
    if first.ndim != 1 or first.size == 0:
        raise ValueError("f must return a vector, not empty")
    m = first.size
    saved: list = [None, None]  # the latest point where the Jacobian was computed, and the Jacobian

    def call(x, d, out, _):
        nonlocal first
        point = view(x, n).copy()
        if not d:  # NULL: the values are wanted
            value, first = (f(point), None) if first is None else (first, None)
            view(out, m)[:] = _values(value, "f", (m,))
        elif jvp is not None:
            view(out, m)[:] = _values(jvp(point, view(d, n).copy()), "jvp", (m,))
        else:
            if saved[0] is None or not np.array_equal(saved[0], point):
                saved[:] = point.copy(), _values(jacobian(point), "jacobian", (m, n))
            view(out, m)[:] = saved[1] @ view(d, n)

    callback = Callback(Residuals, call)
    x, total, iterations, evaluations = output(n), ctypes.c_double(), Int(), Int()
    status = lib.absp_dnonlinear_lstsq(
        choice(method, _LS_METHODS, "method"), m, n, callback.pointer, int(jacobian is not None or jvp is not None), None,
        pointer(x0), _positive(tol), _limit(max_iter),
        pointer(x), ctypes.byref(total), ctypes.byref(iterations), ctypes.byref(evaluations),
    )  # fmt: skip
    callback.raise_error()
    result = NonlinearLstsqSolution(x, total.value, iterations.value, evaluations.value)
    check(status, result)
    return result


def minimize(
    f: Callable,
    x0: ArrayLike,
    gradient: Callable | None = None,
    A: ArrayLike | None = None,
    b: ArrayLike | None = None,
    C: ArrayLike | None = None,
    d: ArrayLike | None = None,
    *,
    tol: float = 1e-7,
    max_iter: int | None = None,
) -> MinimizeSolution:
    """Minimise a smooth function of n unknowns under linear constraints::

        minimise  f(x)     subject to   A x = b ,   C x <= d

    An active-set method: the directions are given by Xia's form of the ABS matrix, with quasi-Newton (BFGS) updates.  The
    point found is stationary, usually a *local* minimum.  For a quadratic ``f`` use :func:`qp`.

    Parameters
    ----------
    f : callable
        ``f(x)`` returns a number.  Where it is not defined it may return NaN: the step is then shortened.
    x0 : (n,) array
        Starting point.  If it does not satisfy the constraints, the nearest point that does is used.
    gradient : callable, optional
        ``gradient(x)`` returns the n derivatives.  Without it they are replaced by differences, ``2 n + 1`` calls of ``f`` per
        point, which leave the constraints by up to ``1e-5`` of the largest ``|x_j|``.  With it, ``f`` is called only at points
        that satisfy the constraints, apart from rounding errors.
    A, b : (m, n) and (m,) arrays, optional
        The equations.  Give both or neither.  Redundant rows are accepted.
    C, d : (k, n) and (k,) arrays, optional
        The inequalities ``C x <= d``, in the same form.  Write ``a'x >= beta`` as ``-a'x <= -beta``.
    tol : float
        Stationary when the largest element of ``gradient(x) + A'y + C'z`` is below ``tol`` times that of the gradient, or
        when the decrease of ``f`` still expected is below ``tol**2 |f|``.
    max_iter : int, optional
        Default ``200 + 20 (n + k)``.

    Returns
    -------
    MinimizeSolution
        ``(x, y, z, value, iterations, evaluations)``.

    Raises
    ------
    IncompatibleError
        No point satisfies the constraints; :func:`feasible` gives a proof.
    UnboundedError
        ``f`` decreases without limit starting from ``result.x``.
    NotConvergedError
        ``result`` is the last point, and the message says why the method stopped.

    An exception raised by ``f`` or ``gradient`` stops the computation and reaches the caller.

    Examples
    --------
    The largest entropy of three probabilities (at least 1e-9, so that the logarithm exists) with mean 2.5:

    >>> import abspack, numpy as np
    >>> r = abspack.minimize(
    ...     lambda p: p @ np.log(p), [0.2, 0.2, 0.6], lambda p: np.log(p) + 1,
    ...     A=[[1, 1, 1], [1, 2, 3]], b=[1, 2.5], C=-np.eye(3), d=-1e-9 * np.ones(3),
    ... )
    >>> r.x.round(4)
    array([0.1162, 0.2676, 0.6162])
    """
    x0 = _start(x0)
    n = x0.size
    A, b = _pair(A, b, n, "Ab")
    C, d = _pair(C, d, n, "Cd")
    m, k = A.shape[0], C.shape[0]

    callback = _objective(f, gradient, n)
    x, y, z = output(n), output(m), output(k)
    value, iterations, evaluations = ctypes.c_double(), Int(), Int()
    status = lib.absp_dminimize(
        n, m, k, callback.pointer, int(gradient is not None), None,
        pointer(A), leading(m), pointer(b), pointer(C), leading(k), pointer(d),
        pointer(x0), _positive(tol), _limit(max_iter), pointer(x), pointer(y), pointer(z),
        ctypes.byref(value), ctypes.byref(iterations), ctypes.byref(evaluations),
    )  # fmt: skip
    callback.raise_error()
    result = MinimizeSolution(x, y, z, value.value, iterations.value, evaluations.value)
    check(status, None if status == 1 else result)  # without a feasible point there is nothing to return
    return result


def sparse_minimize(
    f: Callable,
    x0: ArrayLike,
    gradient: Callable,
    pattern,
    *,
    method: str = "explicit",
    tol: float = 1e-7,
    max_iter: int | None = None,
) -> SparseMinimizeSolution:
    """Minimise a smooth function of **many** unknowns, without constraints, whose Hessian is sparse.

    A trust-region method.  Each step costs a few products with a sparse matrix, so tens of thousands of unknowns are possible.
    The point found is stationary, usually a *local* minimum.  With few unknowns, or with constraints, use :func:`minimize`.

    Parameters
    ----------
    f : callable
        ``f(x)`` returns a number.  Where it is not defined it may return NaN: the step is then shortened.
    x0 : (n,) array
        Starting point.
    gradient : callable
        ``gradient(x)`` returns the n derivatives.
    pattern : (n, n) sparse matrix or array of SciPy, or an ordinary matrix
        Which elements of the Hessian can be different from zero: those stored in a sparse matrix, or those different from zero in
        an ordinary one.  The values do not matter.  Both triangles must be given; the diagonal is added if missing.
    method : {"explicit", "least_change", "differences"}
        How the Hessian is approximated.  The first two correct it at each iteration as :func:`sparse_secant`, with one gradient.
        ``"differences"`` needs fewer iterations and, at each of them, as many gradients more as the pattern requires (3 if
        tridiagonal): it is convenient when gradients are cheap.
    tol : float
        Stationary when the largest derivative is at most ``tol`` times that at ``x0``, or ``tol`` if the latter is below 1.
    max_iter : int, optional
        Default 1000.

    Returns
    -------
    SparseMinimizeSolution
        ``(x, value, gradient, iterations, evaluations)``.

    Raises
    ------
    NotConvergedError
        ``result`` is the best point found, and the message says why the method stopped.  Also when ``f`` has no minimum.

    An exception raised by ``f`` or ``gradient`` stops the computation and reaches the caller.

    Examples
    --------
    The squares of the differences between neighbours, with the first and the last unknown attracted by 0 and 1:

    >>> import abspack, numpy as np
    >>> n = 1000
    >>> def f(x):
    ...     return x[0] ** 2 + (np.diff(x) ** 2).sum() + (1 - x[-1]) ** 2
    >>> def gradient(x):
    ...     return -2 * np.diff(np.r_[0, x, 1], 2)
    >>> i = np.arange(n)
    >>> pattern = abs(i[:, None] - i) <= 1      # tridiagonal; with SciPy, scipy.sparse.diags uses less memory
    >>> r = abspack.sparse_minimize(f, np.zeros(n), gradient, pattern, method="differences")
    >>> bool(abs(r.gradient).max() <= 1e-7 * 2)
    True
    """
    code = choice(method, _HESSIANS, "method")
    x0 = _start(x0)
    n = x0.size
    shape, row_ptr, col, _ = _rows(pattern, "pattern", canonical=True)
    if shape != (n, n):
        raise ValueError(f"pattern must have shape {(n, n)}, not {shape}")
    callback = _objective(f, gradient, n)
    x, slope = output(n), output(n)
    value, iterations, evaluations = ctypes.c_double(), Int(), Int()
    status = lib.absp_dsparse_minimize(
        code, n, integer_pointer(row_ptr), integer_pointer(col), callback.pointer, None,
        pointer(x0), _positive(tol), _limit(max_iter),
        pointer(x), ctypes.byref(value), pointer(slope), ctypes.byref(iterations), ctypes.byref(evaluations),
    )  # fmt: skip
    callback.raise_error()
    result = SparseMinimizeSolution(x, value.value, slope, iterations.value, evaluations.value)
    check(status, result)
    return result
