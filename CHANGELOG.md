# Changes

The first two numbers of the version are those of the C library inside the package, whose changes are in the
[changelog of abs-numerical-methods-core](https://github.com/spedygiorgio/abs-numerical-methods-core/blob/main/CHANGELOG.md).

## 2.2.0 (not released yet)

* `sparse_solve`, `krylov` and `sparse_kkt`: sparse matrices, those of SciPy included, and iterative methods. `krylov` also
  accepts a `LinearOperator`. SciPy is not required.
* `nonlinear` and `nonlinear_lstsq`: nonlinear equations and nonlinear least squares, with functions written in Python.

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
