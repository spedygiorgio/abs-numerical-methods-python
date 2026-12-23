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

from ._errors import IncompatibleError, NotConvergedError, SingularError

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
_I = ctypes.POINTER(Int)  # absp_int *
_H = ctypes.c_void_p  # absp_dstream *


def _declare(name: str, result, *arguments) -> None:
    function = getattr(lib, name)
    function.restype, function.argtypes = result, arguments


_declare("absp_version", _int)
_declare("absp_blas", _str)
_declare("absp_last_error", _str)
_system = (Int, Int, Int, _D, Int, _D, Int)  # m, n, nrhs, A, lda, B, ldb
_declare("absp_dsolve", _int, *_system, _dbl, _dbl, _D, Int, _I)
_declare("absp_dminnorm", _int, *_system, _dbl, _dbl, _D, Int, _I)
_declare("absp_dlstsq", _int, *_system, _dbl, _D, Int, _I)
_declare("absp_dnullspace", _int, Int, Int, _D, Int, _dbl, _D, Int, _I)
_declare("absp_dkkt", _int, Int, Int, _D, Int, _D, _D, Int, _D, _dbl, _dbl, _D, _D, _I)
_declare("absp_dlp", _int, Int, Int, _D, Int, _D, _D, _D, _dbl, Int, _D, _D, _D, _I)
_declare("absp_dstream_create", _int, _int, Int, _dbl, _dbl, ctypes.POINTER(_H))
_declare("absp_dstream_add", _int, _H, _D, Int, _dbl, ctypes.POINTER(_int))
_declare("absp_dstream_solution", _int, _H, _D, _I)
_declare("absp_dstream_nullspace", _int, _H, _D, Int)
_declare("absp_dstream_free", None, _H)

if lib.absp_version() // 10000 != 2:
    raise ImportError(f"abspack needs version 2 of the compiled library, found {lib.absp_version()}")

# ---- arrays -------------------------------------------------------------------------------------


def _real(value, name: str, ndim: int) -> np.ndarray:
    """Array of doubles with ``ndim`` dimensions, stored by columns; a copy is made only if necessary."""
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":  # booleans, integers, reals: no complex numbers, objects, texts
        raise TypeError(f"{name} must contain real numbers, not {array.dtype}")
    if array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension{'s' * (ndim > 1)}, not {array.ndim}")
    array = np.require(array, np.float64, ["F_CONTIGUOUS", "ALIGNED"])
    # The library checks this as well, but it cannot say the name that the argument has in Python.
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return array


def matrix(value, name: str, rows: int | None = None, columns: int | None = None) -> np.ndarray:
    """Input matrix, of the given size where one is given."""
    array = _real(value, name, 2)
    for wanted, found, what in ((rows, array.shape[0], "rows"), (columns, array.shape[1], "columns")):
        if wanted is not None and wanted != found:
            raise ValueError(f"{name} must have {wanted} {what}, not {found}")
    return array


def vector(value, name: str, size: int) -> np.ndarray:
    """Input vector of the given length."""
    array = _real(value, name, 1)
    if array.size != size:
        raise ValueError(f"{name} must have {size} elements, not {array.size}")
    return array


def output(*shape: int) -> np.ndarray:
    """Array for a result.  It starts from NaN: something never written cannot pass for a number."""
    return np.full(shape, np.nan, order="F")


def pointer(array: np.ndarray | None):
    """Address of an array for C, or NULL.  The pointer keeps the array alive."""
    return None if array is None else array.ctypes.data_as(_D)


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

_PROBLEM = {1: IncompatibleError, 2: SingularError, 3: NotConvergedError}


def check(status: int, result=None) -> None:
    """Turns a status different from 0 into an exception.  Call it right after the C function.

    ``result`` is what was computed in spite of the problem, stored in the exception.
    """
    if status == 0:
        return
    message = lib.absp_last_error().decode()
    if status in _PROBLEM:
        raise _PROBLEM[status](message, result)
    if status == -1000:
        raise MemoryError(message)
    if -1000 < status < 0:
        raise ValueError(message)
    raise RuntimeError(f"abspack, status {status}: {message}")
