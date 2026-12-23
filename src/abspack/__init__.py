"""ABSPACK 2 for Python: the ABS (Abaffy-Broyden-Spedicato) methods.

==============  ==================================================================
``solve``       ``A x = b`` for a matrix of any shape and rank
``minnorm``     the same, choosing the solution of minimum norm
``lstsq``       least squares
``nullspace``   basis of the null space
``rank``        numerical rank
``kkt``         quadratic programming with equality constraints
``lp``          linear programming
``Stream``      equations that arrive one at a time
==============  ==================================================================

The inputs are anything NumPy can turn into an array of real numbers and are never modified.
"""

from importlib.metadata import version as _version

from ._capi import lib as _lib
from ._errors import AbspackError, IncompatibleError, NotConvergedError, SingularError
from ._functions import KktSolution, LpSolution, Solution, kkt, lp, lstsq, minnorm, nullspace, rank, solve
from ._stream import Stream

__version__ = _version("abspack")


def library_info() -> dict[str, str]:
    """Version of the compiled library, and what performs its matrix products.

    ``"blas"`` is ``"external BLAS"`` or, slower on large matrices, ``"built-in"``.
    """
    v = _lib.absp_version()
    return {"version": f"{v // 10000}.{v // 100 % 100}.{v % 100}", "blas": _lib.absp_blas().decode()}


__all__ = [
    "AbspackError",
    "IncompatibleError",
    "KktSolution",
    "LpSolution",
    "NotConvergedError",
    "SingularError",
    "Solution",
    "Stream",
    "kkt",
    "library_info",
    "lp",
    "lstsq",
    "minnorm",
    "nullspace",
    "rank",
    "solve",
]
