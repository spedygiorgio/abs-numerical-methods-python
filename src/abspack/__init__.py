"""ABSPACK 2 for Python: the ABS (Abaffy-Broyden-Spedicato) methods.

===================  ==================================================================
``solve``            ``A x = b`` for a matrix of any shape and rank
``minnorm``          the same, choosing the solution of minimum norm
``lstsq``            least squares
``lstsq_refined``    the same, or a square system, correct to about 15 digits
``nullspace``        basis of the null space
``rank``             numerical rank
``kkt``              quadratic programming with equality constraints
``qp``               quadratic programming with equations and inequalities
``QpSequence``       quadratic programs in sequence: same matrices, other right-hand sides
``feasible``         a point that satisfies equations and inequalities, or a proof that none exists
``lp``               linear programming
``stochastic``       the law of the solution of a system with a random right-hand side
``sparse_solve``     ``A x = b`` for a sparse matrix of any shape and rank
``sparse_lstsq``     least squares for band and staircase matrices
``sparse_minnorm``   minimum norm for the same matrices
``banded_solve``     ``A x = b`` for a band matrix, also with full rows and columns at the end
``banded_rows``      the same, with the rows computed one at a time by a function
``krylov``           iterative methods: CG, GMRES, LSQR, Craig and their ABS forms
``sparse_kkt``       sparse quadratic programming with few equality constraints
``minimize``         minimum of a smooth function under linear constraints
``sparse_minimize``  minimum of a function of many unknowns whose Hessian is sparse
``sparse_secant``    quasi-Newton update of a sparse matrix
``nonlinear``        systems of nonlinear equations
``nonlinear_lstsq``  nonlinear least squares
``isolve``           all the integer solutions of ``A x = b``, exact
``hermite``          Hermite normal form of an integer matrix, exact
``iinequalities``    all the integer solutions of ``A x <= b``, exact, for independent rows
``ilp``              integer linear programming, exact, for independent rows
``Stream``           equations that arrive one at a time, and can be removed or changed
===================  ==================================================================

The inputs are anything NumPy can turn into an array of numbers and are never modified.
"""

from importlib.metadata import version as _version

from ._capi import lib as _lib
from ._banded import banded_rows, banded_solve
from ._errors import (
    AbspackError,
    DependentRowsError,
    IncompatibleError,
    NoIntegerSolutionError,
    NotConvergedError,
    NotPositiveDefiniteError,
    SingularError,
    UnboundedError,
)
from ._functions import (
    Certificate,
    KktSolution,
    LpSolution,
    QpSolution,
    RefinedSolution,
    Solution,
    StochasticSolution,
    feasible,
    kkt,
    lp,
    lstsq,
    lstsq_refined,
    minnorm,
    nullspace,
    qp,
    rank,
    solve,
    stochastic,
)
from ._integers import (
    HermiteForm,
    IlpSolution,
    IntegerInequalities,
    IntegerSolution,
    hermite,
    iinequalities,
    ilp,
    isolve,
)
from ._nonlinear import (
    MinimizeSolution,
    NonlinearLstsqSolution,
    NonlinearSolution,
    SparseMinimizeSolution,
    minimize,
    nonlinear,
    nonlinear_lstsq,
    sparse_minimize,
)
from ._qp_sequence import QpSequence
from ._sparse import (
    KrylovSolution,
    SparseKktSolution,
    SparseLstsqSolution,
    krylov,
    sparse_kkt,
    sparse_lstsq,
    sparse_minnorm,
    sparse_secant,
    sparse_solve,
)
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
    "Certificate",
    "DependentRowsError",
    "HermiteForm",
    "IlpSolution",
    "IncompatibleError",
    "IntegerInequalities",
    "IntegerSolution",
    "KktSolution",
    "KrylovSolution",
    "LpSolution",
    "MinimizeSolution",
    "NonlinearLstsqSolution",
    "NonlinearSolution",
    "NoIntegerSolutionError",
    "NotConvergedError",
    "NotPositiveDefiniteError",
    "QpSequence",
    "QpSolution",
    "RefinedSolution",
    "SingularError",
    "Solution",
    "SparseKktSolution",
    "SparseLstsqSolution",
    "SparseMinimizeSolution",
    "StochasticSolution",
    "Stream",
    "UnboundedError",
    "banded_rows",
    "banded_solve",
    "feasible",
    "hermite",
    "iinequalities",
    "ilp",
    "isolve",
    "kkt",
    "krylov",
    "library_info",
    "lp",
    "lstsq",
    "lstsq_refined",
    "minimize",
    "minnorm",
    "nonlinear",
    "nonlinear_lstsq",
    "nullspace",
    "qp",
    "rank",
    "solve",
    "sparse_kkt",
    "sparse_lstsq",
    "sparse_minimize",
    "sparse_minnorm",
    "sparse_secant",
    "sparse_solve",
    "stochastic",
]
