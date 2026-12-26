# Changes

The version is that of the C library inside the package, whose changes are in the
[changelog of abs-numerical-methods-core](https://github.com/spedygiorgio/abs-numerical-methods-core/blob/main/CHANGELOG.md).

## 2.3.0

* `QpSequence`: quadratic programs in sequence, with the same matrices and other right-hand sides. Each one starts from the constraints
  active at the solution before.
* `lstsq_refined`: when the columns of `A` differ by more than 1e10 in size, a very small unknown could be wrong and the result still be given as
  good, also depending on the processor. Now the result is right, or the exception is `NotConvergedError`.
* `krylov`: two new methods that store no vectors, `"fridman"` for symmetric matrices, also indefinite, and `"bicg"` for any square
  matrix.
* `krylov` with `"abs-craig"`: far more reliable on ill-conditioned systems, thanks to a second projection where rounding errors require
  it (Abaffy 2016, 2017; Abaffy and Moriggia 2024).
* `nonlinear_lstsq`: a solution where the residuals are zero up to rounding, but not below 1e-14 because their terms are large, is now
  reported as converged.
* `banded_solve`: band matrices of any shape and rank, also with some full rows and columns at the end. `banded_rows`: the same with the
  rows computed one at a time by a function and never stored, for matrices full below the diagonal.
* `sparse_lstsq` and `sparse_minnorm`: least squares and minimum norm for band and staircase matrices of any rank.
* `minnorm` and `lstsq`: a matrix whose first rows (or columns) are ill-conditioned all together could be refused as incompatible
  although it is not, or give a wrong solution of minimum norm and a rank too large. Corrected.
* C library 2.3.0.

## 2.2.0

* `sparse_solve`, `krylov` and `sparse_kkt`: sparse matrices, those of SciPy included, and iterative methods. `krylov` also
  accepts a `LinearOperator`. SciPy is not required.
* `nonlinear` and `nonlinear_lstsq`: nonlinear equations and nonlinear least squares, with functions written in Python.
* `minimize`: minimum of a smooth function under linear equations and inequalities.
* `sparse_minimize`: minimum of a function of many unknowns whose Hessian is sparse. `sparse_secant`: quasi-Newton update of a sparse
  matrix (Spedicato and Zhao 1993, and others).
* `iinequalities` and `ilp`: all the integer solutions of `A x <= b`, and integer linear programming, exact, with at most as many
  inequalities as unknowns (Esmaeili, Mahdavi-Amiri and Spedicato 2001). New exception `DependentRowsError`.
* `nonlinear_lstsq`: also the method `"columns"` (Spedicato and Huang 1992).
* `solve`, `minnorm`, `lstsq`, `nullspace` and `rank` accept complex matrices, and compute in single precision with
  `dtype="float32"` or `"complex64"`. Before, complex numbers were a `TypeError`.
* `lp` recognises problems without a solution, and the exception carries the proof: `IncompatibleError` when no point satisfies
  the constraints, the new `UnboundedError` when the objective decreases without limit. Before, both were
  `NotConvergedError`: **programs that catch it for this purpose must be changed**.
* Corrections and speed of the C library, see its changelog. Among them: `feasible` and `qp` gave wrong answers when all the data were
  below about 1e-10.
* C library 2.2.0. With the default `dep_tol`, `solve` and `nullspace` no longer discard an equation whose new
  part is small only because of the units of the unknowns, and check the doubtful equations again at the end: five of the
  151 Harwell-Boeing matrices now have the right rank. `lstsq_refined` no longer reports success when only the scaled unknowns
  have converged. `lp` and `stochastic` no longer fail with an internal error on small integer data; `stochastic` may raise
  `NotConvergedError` when numbers at the limits of double precision spoil a step.

## 2.1.0

* `qp`, `feasible`, `isolve`, `hermite`, and `Stream(n, "editable")` with `remove`, `rank_one` and `set_rhs`.
* `stochastic`.
* `lstsq_refined`: least squares, minimum norm and square systems correct to about 15 digits, by iterative refinement.
* The default `dep_tol` of `Stream` is `1e-10` instead of `1e-11`, and `solve` may return another basic solution when there
  are many: corrections in the C library, see its changelog.
* The package has its own repository. Before, it was the folder `python/` of abs-numerical-methods-core.

## 2.0.0

First version, included in release 2.0.0 of abs-numerical-methods-core.

* All the functions of the C interface on NumPy arrays, with exceptions in place of status codes.
