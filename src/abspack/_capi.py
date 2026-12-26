"""The compiled library seen from Python: loading, declarations, conversion of arrays and status codes.

This is the only module that knows about ``ctypes`` and about the C header ``abspack.h``.  The rest of the
package calls ``lib.absp_d...`` with arrays prepared by :func:`matrix` and :func:`vector`, and passes the
returned status to :func:`check`.

``ctypes`` releases Python's global lock during every call, so other threads keep running while the library
computes.
"""

from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import numpy as np

from ._errors import (
    DependentRowsError,
    IncompatibleError,
    NoIntegerSolutionError,
    NotConvergedError,
    NotPositiveDefiniteError,
    SingularError,
    UnboundedError,
)

# ---- loading ------------------------------------------------------------------------------------

_NAMES = {"win32": ("abspack.dll", "libabspack.dll"), "darwin": ("libabspack.dylib",)}


def _load() -> ctypes.CDLL:
    folder = Path(__file__).resolve().parent / "_lib"
    for name in _NAMES.get(sys.platform, ("libabspack.so",)):
        if (folder / name).exists():
            # With a full path Windows also searches this folder for the DLLs needed by the library.
            return ctypes.CDLL(str(folder / name))
    raise ImportError(
        f"the compiled library of abspack is not in {folder}. "
        "Python may be importing the source folder: install the package with 'pip install <folder>'."
    )


lib = _load()

# ---- declarations, in the order of abspack.h ----------------------------------------------------

Int = ctypes.c_int64  # absp_int
_int, _dbl, _str = ctypes.c_int, ctypes.c_double, ctypes.c_char_p
_D = ctypes.POINTER(ctypes.c_double)  # const double * and double *
_F = ctypes.POINTER(ctypes.c_float)  # the same for float
_I = ctypes.POINTER(Int)  # absp_int *
_H = ctypes.c_void_p  # absp_dstream *, absp_dqp_sequence * and absp_integers *
_L = ctypes.POINTER(ctypes.c_int64)  # int64_t *, the entries of integer matrices
_HH = ctypes.POINTER(_H)


def _declare(name: str, result, *arguments) -> None:
    function = getattr(lib, name)
    function.restype, function.argtypes = result, arguments


_declare("absp_version", _int)
_declare("absp_blas", _str)
_declare("absp_last_error", _str)
# The same four functions for every type of number.  Complex numbers are pairs of reals, as in NumPy.
_LETTERS = {np.dtype(t): letter for t, letter in ((np.float32, "s"), (np.float64, "d"), (np.complex64, "c"), (np.complex128, "z"))}
for _letter, _P in (("s", _F), ("d", _D), ("c", _F), ("z", _D)):
    _system = (Int, Int, Int, _P, Int, _P, Int)  # m, n, nrhs, A, lda, B, ldb
    _declare(f"absp_{_letter}solve", _int, *_system, _dbl, _dbl, _P, Int, _I)
    _declare(f"absp_{_letter}minnorm", _int, *_system, _dbl, _dbl, _P, Int, _I)
    _declare(f"absp_{_letter}lstsq", _int, *_system, _dbl, _P, Int, _I)
    _declare(f"absp_{_letter}nullspace", _int, Int, Int, _P, Int, _dbl, _P, Int, _I)
_declare("absp_dlstsq_refined", _int, Int, Int, Int, _D, Int, _D, Int, _dbl, _D, Int, _I, _D)
_declare("absp_dkkt", _int, Int, Int, _D, Int, _D, _D, Int, _D, _dbl, _dbl, _D, _D, _I)
_declare("absp_dlp", _int, Int, Int, _D, Int, _D, _D, _D, _dbl, Int, _D, _D, _D, _I)
_constraints = (_D, Int, _D, _D, Int, _D)  # A, lda, b, C, ldc, d
_declare("absp_dqp", _int, Int, Int, Int, _D, Int, _D, *_constraints, _dbl, _dbl, Int, _D, _D, _D, _I)
_declare("absp_dqp_create", _int, Int, Int, Int, _D, Int, _D, Int, _D, Int, _dbl, _dbl, Int, _HH)
_declare("absp_dqp_next", _int, _H, _D, _D, _D, _D, _D, _D, _I)
_declare("absp_dqp_free", None, _H)
_declare("absp_dfeasible", _int, Int, Int, Int, *_constraints, _dbl, _dbl, Int, _D, _D, _D, _D)
_declare("absp_dstochastic", _int, _int, Int, Int, _D, Int, _D, _D, Int, _D, _D, Int, _dbl, _dbl, _dbl,
         _D, _D, Int, _D, Int, _I)
_declare("absp_dstream_create", _int, _int, Int, _dbl, _dbl, _HH)
_declare("absp_dstream_add", _int, _H, _D, Int, _dbl, ctypes.POINTER(_int))
_declare("absp_dstream_solution", _int, _H, _D, _I)
_declare("absp_dstream_nullspace", _int, _H, _D, Int)
_declare("absp_dstream_remove", _int, _H, Int)
_declare("absp_dstream_rank_one", _int, _H, _D, _D, _I)
_declare("absp_dstream_set_rhs", _int, _H, _D)
_declare("absp_dstream_free", None, _H)
_declare("absp_isolve", _int, Int, Int, _L, Int, _L, _int, _HH, _HH, _I, _I)
_declare("absp_ihermite", _int, Int, Int, _L, Int, _int, _HH, _HH, _I, _I)
_declare("absp_iinequalities", _int, Int, Int, _L, Int, _L, _int, Int, _HH, _HH, _HH, ctypes.POINTER(_int))
_declare("absp_ilp", _int, Int, Int, _L, _L, Int, _L, Int, _HH, _HH, _HH, _HH)
_declare("absp_integers_size", _int, _H, _I, _I)
_declare("absp_integers_get", _int, _H, _L, Int)
_declare("absp_integers_text", _int, _H, Int, Int, ctypes.c_char_p, Int, _I)
_declare("absp_integers_free", None, _H)
# Functions of the caller, in the order: absp_dproduct, absp_dequations, absp_dresiduals, absp_dobjective, absp_drow.
Product = ctypes.CFUNCTYPE(_int, _int, _D, _D, _H)  # transposed, x, y, data
Equations = ctypes.CFUNCTYPE(_int, Int, _D, _D, _H)  # i, x, out, data
Residuals = ctypes.CFUNCTYPE(_int, _D, _D, _D, _H)  # x, d, out, data
Objective = ctypes.CFUNCTYPE(_int, _D, _D, _D, _H)  # x, f, gradient, data
Row = ctypes.CFUNCTYPE(_int, Int, _D, _H)  # i, a, data
_rows = (_I, _I, _D)  # row_ptr, col, val
_krylov = (_D, _dbl, Int, Int, _D, _I, _D, _D)  # b, tol, max_iter, restart, x, iterations, residual, history
_declare("absp_dsparse_solve", _int, Int, Int, *_rows, _D, _int, _dbl, _dbl, _D, _I, _I)
_shape = (Int, Int, Int, Int, Int, Int)  # m, n, kl, ku, border_rows, border_cols
_declare("absp_dbanded_solve", _int, *_shape, _D, Int, _D, Int, _D, Int, _D, _dbl, _dbl, _D, _I)
_declare("absp_dbanded_rows", _int, *_shape, Row, _H, _D, _dbl, _dbl, _D, _I)
_declare("absp_dsparse_lstsq", _int, Int, Int, *_rows, _D, _dbl, _D, _D, _I)
_declare("absp_dsparse_minnorm", _int, Int, Int, *_rows, _D, _dbl, _dbl, _D, _D, _I)
_declare("absp_dsparse_krylov", _int, _int, Int, Int, *_rows, *_krylov)
_declare("absp_dkrylov", _int, _int, Int, Int, Product, _H, *_krylov)
_declare("absp_dsparse_kkt", _int, Int, Int, *_rows, _D, *_rows, _D, _dbl, _dbl, Int, _D, _D, _I, _I)
_declare("absp_dnonlinear", _int, _int, Int, _int, Equations, Equations, _H, _D, _int, _dbl, Int, _D, _D, _I, _I)
_declare("absp_dnonlinear_lstsq", _int, _int, Int, Int, Residuals, _int, _H, _D, _dbl, Int, _D, _D, _I, _I)
_declare("absp_dminimize", _int, Int, Int, Int, Objective, _int, _H, *_constraints, _D, _dbl, Int, _D, _D, _D, _D, _I, _I)
_declare("absp_dsparse_secant", _int, _int, Int, Int, *_rows, ctypes.POINTER(_int), _D, _D, _D, _I)
_declare("absp_dsparse_minimize", _int, _int, Int, _I, _I, Objective, _H, _D, _dbl, Int, _D, _D, _D, _I, _I)

if not 20300 <= lib.absp_version() < 30000:
    raise ImportError(f"abspack needs version 2.3 or a later 2.x of the compiled library, found {lib.absp_version()}")

# ---- arrays -------------------------------------------------------------------------------------


def _numbers(value, name: str, ndim: int, dtype: np.dtype) -> np.ndarray:
    """Array of ``dtype`` with ``ndim`` dimensions, stored by columns; a copy is made only if necessary."""
    array = np.asarray(value)
    wanted = "biufc" if dtype.kind == "c" else "biuf"  # booleans, integers, reals: no objects, no texts
    if array.dtype.kind not in wanted:
        raise TypeError(f"{name} must contain {'' if dtype.kind == 'c' else 'real '}numbers, not {array.dtype}")
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension{'s' * (ndim > 1)}, not {array.ndim}")
    with np.errstate(over="ignore"):  # numbers too large for single precision: found just below
        converted = np.require(array, dtype, ["F_CONTIGUOUS", "ALIGNED"])
    # The library checks this as well, but it cannot say the name that the argument has in Python.
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} contains NaN or infinity" + (", or numbers too large for float32" if dtype.char in "fF" else ""))
    return converted


def number_type(dtype, *values) -> np.dtype:
    """The type in which to compute.  Unless the user chooses, double precision: complex if a value is complex."""
    if dtype is None:
        return np.dtype(np.complex128 if any(np.asarray(v).dtype.kind == "c" for v in values) else np.float64)
    dtype = np.dtype(dtype)
    if dtype not in _LETTERS:
        raise ValueError(f"dtype must be float32, float64, complex64 or complex128, not {dtype}")
    return dtype


def typed(operation: str, dtype: np.dtype):
    """The C function for numbers of this type, for example ``absp_zsolve`` for complex128."""
    return getattr(lib, f"absp_{_LETTERS[dtype]}{operation}")


def matrix(
    value, name: str, rows: int | None = None, columns: int | None = None, dtype: np.dtype = np.dtype(np.float64)
) -> np.ndarray:
    """Input matrix, of the given size where one is given."""
    array = _numbers(value, name, 2, dtype)
    for wanted, found, what in ((rows, array.shape[0], "rows"), (columns, array.shape[1], "columns")):
        if wanted is not None and wanted != found:
            raise ValueError(f"{name} must have {wanted} {what}, not {found}")
    return array


def vector(value, name: str, size: int, dtype: np.dtype = np.dtype(np.float64)) -> np.ndarray:
    """Input vector of the given length."""
    array = _numbers(value, name, 1, dtype)
    if array.size != size:
        raise ValueError(f"{name} must have {size} elements, not {array.size}")
    return array


def integers(value, name: str, ndim: int) -> np.ndarray:
    """Array of 64-bit integers stored by columns.

    Real numbers are refused even when they have no decimals: above 2**53 they may already have been rounded,
    and the integer functions promise exact results.
    """
    array = np.asarray(value)
    found = array.dtype
    if array.dtype.kind == "f" and not isinstance(value, np.ndarray):
        array = np.asarray(value, object)  # NumPy makes reals of a list of integers beyond 64 bits
    if array.size == 0:
        array = array.astype(np.int64)  # an empty list becomes an array of reals
    elif array.dtype.kind == "O" and all(isinstance(t, (int, np.integer)) for t in array.flat):
        pass  # Python integers too large for NumPy, or a result of isolve: converted below if they fit
    elif array.dtype.kind not in "biu":
        raise TypeError(f"{name} must contain integers, not {found}")
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension{'s' * (ndim > 1)}, not {array.ndim}")
    if array.dtype.kind in "Ou" and array.size and not -(2**63) <= int(array.min()) <= int(array.max()) < 2**63:
        raise ValueError(f"{name} has entries that do not fit in 64 bits")
    return np.require(array.astype(np.int64, copy=False), np.int64, ["F_CONTIGUOUS", "ALIGNED"])


def integer_pointer(array: np.ndarray):
    """Address of an array of integers for C."""
    return array.ctypes.data_as(_L)


def take_integers(*handles: ctypes.c_void_p) -> list[np.ndarray | None]:
    """The matrices held by some ``absp_integers`` objects, which are all released; ``None`` for a null one."""
    try:
        return [_read_integers(handle) if handle else None for handle in handles]
    finally:
        for handle in handles:
            lib.absp_integers_free(handle)  # does nothing for a null one


def _read_integers(handle: ctypes.c_void_p) -> np.ndarray:
    """Matrix held by an ``absp_integers`` object.

    The array contains 64-bit integers if they are enough, otherwise Python integers (``dtype=object``).
    """
    rows, columns = Int(), Int()
    check(lib.absp_integers_size(handle, ctypes.byref(rows), ctypes.byref(columns)))
    shape = rows.value, columns.value
    small = np.zeros(shape, np.int64, order="F")
    status = lib.absp_integers_get(handle, integer_pointer(small), leading(shape[0]))
    if status != 6:  # ABSP_TOO_LARGE
        check(status)
        return small
    large = np.empty(shape, object, order="F")
    length = Int()
    for i, j in np.ndindex(shape):
        check(lib.absp_integers_text(handle, i, j, None, 0, ctypes.byref(length)))
        text = ctypes.create_string_buffer(length.value + 1)
        check(lib.absp_integers_text(handle, i, j, text, len(text), None))
        large[i, j] = int(text.value)
    return large


def output(*shape: int, dtype: np.dtype = np.dtype(np.float64)) -> np.ndarray:
    """Array for a result.  It starts from NaN: something never written cannot pass for a number."""
    return np.full(shape, np.nan, dtype, order="F")


def pointer(array: np.ndarray | None):
    """Address of an array for C, or NULL.  The pointer keeps the array alive."""
    return None if array is None else array.ctypes.data_as(_F if array.dtype.char in "fF" else _D)


def view(address, size: int) -> np.ndarray:
    """The array that the library passes to a callback.  It exists only during the call."""
    return np.ctypeslib.as_array(address, (size,))


class Callback:
    """A Python function that the library can call.

    An exception cannot cross the compiled code: it is kept here, the library is asked to stop, and
    :meth:`raise_error` raises it again.  This object must stay alive as long as the library may call it.
    """

    def __init__(self, prototype, function):
        self._error: BaseException | None = None

        def safe(*arguments) -> int:
            try:
                function(*arguments)
                return 0
            except BaseException as error:  # KeyboardInterrupt too
                self._error = error
                return 1

        self.pointer = prototype(safe)

    def raise_error(self) -> None:
        if self._error is not None:
            error, self._error = self._error, None
            raise error


def leading(rows: int) -> int:
    """Leading dimension of a matrix stored without gaps; C wants at least 1, even for no rows."""
    return max(1, rows)


def tolerance(value: float | None, name: str) -> float:
    """``None`` is the default of the library, which in C is asked for with a negative number."""
    if value is None:
        return -1.0
    value = float(value)
    if not 0 <= value < math.inf:
        raise ValueError(f"{name} must be a finite number >= 0, or None for the default")
    return value


# ---- status codes -------------------------------------------------------------------------------

_PROBLEM = {
    1: IncompatibleError,
    2: SingularError,
    3: NotConvergedError,
    4: NotPositiveDefiniteError,
    5: NoIntegerSolutionError,
    8: UnboundedError,
    9: DependentRowsError,
}


def last_error() -> str:
    """What the library says about its latest call in this thread."""
    return lib.absp_last_error().decode()


def check(status: int, result=None, message: str | None = None) -> None:
    """Turns a status different from 0 into an exception.  Call it right after the C function.

    ``result`` is what was computed in spite of the problem, stored in the exception.  ``message`` is needed only if the
    library has been called again in the meantime.
    """
    if status == 0:
        return
    if message is None:
        message = last_error()
    if status in _PROBLEM:
        raise _PROBLEM[status](message, result)
    if status == -1000:
        raise MemoryError(message)
    if -1000 < status < 0:
        raise ValueError(message)
    raise RuntimeError(f"abspack, status {status}: {message}")
