# abspack

The **ABS (Abaffy-Broyden-Spedicato) methods** for Python: linear systems of any shape and rank, least squares,
null spaces, sparse and iterative methods, nonlinear equations and optimisation, quadratic and linear programming, linear inequalities, integer
systems, and systems whose equations arrive one at a time and can change. The package calls the compiled library ABSPACK 2 through its C interface and needs only NumPy.

```python
import numpy as np
import abspack

x, rank = abspack.solve([[2, 1], [1, -1]], [5, 1])      # x = [2, 1], rank = 2

# One equation in three unknowns: not an error, the rank tells that the solution is not unique
A, b = [[1, 1, 1]], [3]
abspack.solve(A, b).x                                    # [3, 0, 0], a basic solution
abspack.minnorm(A, b).x                                  # [1, 1, 1], the shortest solution
abspack.nullspace(A)                                     # the directions in which x can move

# Equations that arrive one at a time
s = abspack.Stream(3, "minnorm")
s.add([1, 1, 1], 3)                                      # True: a new equation
s.add([2, 2, 2], 6)                                      # False: already implied
s.x, s.rank                                              # [1, 1, 1], 1

# The point nearest to (2, 1) with x + y <= 1
abspack.qp(np.eye(2), [2, 1], C=[[1, 1]], d=[1]).x       # [1, 0]

# All the integer solutions of 6 x + 10 y = 4
x, N, rank = abspack.isolve([[6, 10]], [4])              # x + N @ q for every integer q

# Nonlinear equations: x^2 + y^2 = 5, x y = 2, starting from (3, 0.5)
abspack.nonlinear(lambda x: [x[0]**2 + x[1]**2 - 5, x[0]*x[1] - 2], [3, 0.5]).x    # [2, 1]
```

## Installation

```
pip install abspack
```

The development version needs git and a C++17 compiler (pip fetches CMake if it is missing):

```
pip install "git+https://github.com/spedygiorgio/abs-numerical-methods-python"
```

Python 3.10 or later, on Linux, macOS and Windows.

## Functions

| Function | Problem | Result |
|---|---|---|
| `solve(A, b)` | `A x = b`, any shape and rank, a basic solution | `x, rank` |
| `minnorm(A, b)` | the same, the solution of minimum norm | `x, rank` |
| `lstsq(A, b)` | least squares, any shape and rank, minimum norm | `x, rank` |
| `lstsq_refined(A, b)` | the same for full rank, also square systems, correct to about 15 digits | `x, rank, change` |
| `nullspace(A)`, `rank(A)` | `A Z = 0`; numerical rank | `Z`; `rank` |
| `kkt(G, g, C, c)` | minimise `1/2 x'G x - g'x` with `C x = c` (note the minus) | `x, multipliers, rank` |
| `stochastic(A, b, b_cov)` | mean and covariance of the solution when `b` is random; also `x1` random, or conditioning of a normal law on `A x = b` | `x, cov, G, rank` |
| `qp(G, g, A, b, C, d)` | minimise `1/2 x'G x - g'x` with `A x = b`, `C x <= d`, `G` positive definite | `x, y, z, iterations` |
| `QpSequence(G, A, C)` | many programs `qp` with the same matrices: `.solve(g, b, d)` starts from the solution before | `x, y, z, iterations` |
| `feasible(A, b, C, d)` | a point with `A x = b`, `C x <= d`, or a proof that none exists | `x` |
| `lp(A, b, c, upper)` | minimise `c'x` with `A x = b`, `0 <= x <= upper` | `x, y, objective, iterations` |
| `sparse_solve(A, b)` | `A x = b`, sparse `A` (SciPy or array) of any shape and rank | `x, rank` |
| `sparse_lstsq(A, b)` | least squares for a sparse `A` whose nonzeros are close together (bands, splines), any rank | `x, rank, residual` |
| `sparse_minnorm(A, b)` | minimum norm, for the same matrices | `x, rank` |
| `banded_solve((kl, ku), ab, b, last_cols, last_rows)` | `A x = b`, `A` a band, stored as in `scipy.linalg.solve_banded`, optionally with full columns and rows at the end; any shape and rank | `x, rank` |
| `banded_rows(row, b, (kl, ku))` | the same, with the rows computed by a function and not stored | `x, rank` |
| `krylov(A, b, method)` | iterative: `"cg"`, `"gmres"`, `"lsqr"`, `"craig"` and the ABS forms `"abs-cg"`...; `"fridman"` for symmetric indefinite matrices, `"bicg"`; `A` may be a `LinearOperator` | `x, iterations, residual, history` |
| `sparse_kkt(G, g, C, c)` | as `kkt`, for sparse matrices and few constraints | `x, multipliers, rank, iterations` |
| `minimize(f, x0, gradient, A, b, C, d)` | minimise a smooth `f(x)` with `A x = b`, `C x <= d`; gradient optional | `x, y, z, value, iterations, evaluations` |
| `sparse_minimize(f, x0, gradient, pattern)` | minimise a smooth `f(x)` of many unknowns, without constraints, whose Hessian has the given pattern | `x, value, gradient, iterations, evaluations` |
| `sparse_secant(B, d, y)` | quasi-Newton update: a matrix `B1` with the pattern of `B` and `B1 d = y`; symmetric, definite or general | `B1` |
| `nonlinear(f, x0, jacobian)` | `f(x) = 0`, n equations in n unknowns; derivatives optional | `x, residual, iterations, evaluations` |
| `nonlinear_lstsq(f, x0, jacobian)` | minimise the sum of the squares of `f(x)` | `x, sum_squares, iterations, evaluations` |
| `isolve(A, b)` | all the integer solutions of `A x = b`, exact | `x, nullspace, rank` |
| `hermite(A)` | Hermite normal form `A U = [L 0]`, exact | `L, U, rank, pivot_rows` |
| `iinequalities(A, b)` | all the integer solutions of `A x <= b`, exact, when the rows of `A` are independent | `points, steps, nullspace, complete` |
| `ilp(A, b, c)` | minimise `c'x` with `A x <= b`, `x` integer, exact, when the rows of `A` are independent | `x, value, bound, ray` |
| `Stream(n, kind)` | equations one at a time: `.add(a, beta)`, `.x`, `.rank`, `.nullspace()` | |
| `Stream(n, "editable")` | also `.remove(i)`, `.rank_one(u, v)` for `A + u v'`, `.set_rhs(b)` | |

`help(abspack.solve)` and the other docstrings describe every argument.

* **Results** are named tuples: `x, rank = solve(A, b)` and `solve(A, b).x` both work.
* **A singular or rectangular matrix is not an error.** If you expect one solution, check that `rank` equals the
  number of unknowns.
* **Errors.** `IncompatibleError`, `NoIntegerSolutionError`, `UnboundedError`, `SingularError`, `NotPositiveDefiniteError`, `DependentRowsError` and
  `NotConvergedError` are all `numpy.linalg.LinAlgError`. Their attribute `result` holds what was computed, when it is of
  use: after `feasible` and `lp`, the proof that there is no solution. Wrong arguments give `ValueError` or `TypeError`.
* **Types of number.** `solve`, `minnorm`, `lstsq`, `nullspace` and `rank` accept complex matrices, the other functions real ones.
  Everything is computed in double precision, unless those five are asked for single with `dtype="float32"` or `"complex64"`:
  half the memory, about 6 digits at best, and only for condition numbers below about 1e4.
* **Arrays.** Inputs are never modified. An array stored by
  columns (`order="F"`) is passed without a copy.
* **Integers.** `isolve`, `hermite`, `iinequalities` and `ilp` want integer arrays and are exact. Results too large for 64 bits are arrays of Python
  integers (`dtype=object`).
* **Threads.** Other Python threads run during the computation, and a `Stream` may be shared.

* **Your functions.** An exception raised inside the `f` given to `nonlinear` or `minimize`, or inside a `LinearOperator`, stops the computation and
  reaches you unchanged.

## When to use it

For one dense square system, `numpy.linalg.solve` is as accurate and faster. `abspack` is convenient when the matrix
is rectangular or singular, sparse ones included, when you need the rank or the null space together with the solution, and above all when
equations arrive one at a time.

Seconds, from `examples/benchmark.py` on a 4-core cloud machine, both packages with OpenBLAS:

| | `solve` | `minnorm` | `numpy.linalg.solve` | `lstsq`, 2n x n | `numpy.linalg.lstsq`, 2n x n |
|---|---|---|---|---|---|
| n = 1000, 1 thread | 0.030 | 0.12 | 0.021 | 0.23 | 0.37 |
| n = 2000, 1 thread | 0.17 | 0.89 | 0.13 | 1.6 | 2.9 |
| n = 2000, 4 threads | 0.14 | 0.39 | 0.055 | 0.65 | 1.6 |

`numpy.linalg.lstsq` uses singular values, which cost more and judge the rank better. LAPACK's QR least squares
(`dgels`, not in NumPy) is about twice as fast as `lstsq` here.

**Ill-conditioned matrices with exact data.** The error of `numpy.linalg.solve`, `numpy.linalg.lstsq` and of the other
functions here grows with the condition number. `lstsq_refined` removes this error up to a condition number of about 1e14.
The result is exact for the numbers given: if `A` and `b` are measurements with a few correct digits, `lstsq` is enough.

One more equation when 500 are already there, in 1000 unknowns, one thread: `Stream` takes 0.8 ms, `minnorm` from
scratch 37 ms and `numpy.linalg.lstsq` 54 ms, with the same solution to 1e-15. Replacing one of 300 equations in 400
unknowns takes an editable `Stream` 0.4 ms, `solve` from scratch 2.8 ms.

**Quadratic programs in sequence.** When only `g`, `b` and `d` change, as in predictive control, `QpSequence` starts each program from the
constraints active at the solution before. In C++ this is 1.6 to 5.2 times faster than starting again. If speed is what you
need there, DAQP is still 2 to 3.4 times faster ([comparison](https://github.com/spedygiorgio/abs-numerical-methods-core/blob/main/docs/QP_SOLVERS.md)
with quadprog, DAQP and qpOASES).

**Rank and tolerance.** An equation counts as dependent when its new part is below `dep_tol = 1e-11` times its norm
(`1e-10` in `Stream`, `stochastic`, `qp` and `feasible`, which must take the equations in the order given). If you
know that a very ill-conditioned matrix (condition number above about 1e12) has full rank, pass `dep_tol=1e-14`,
otherwise some equations may be discarded; the `rank` in the result tells you.

## Building

The C++ library is in another repository,
[abs-numerical-methods-core](https://github.com/spedygiorgio/abs-numerical-methods-core), which also explains the methods, on its [web site](https://spedygiorgio.github.io/abs-numerical-methods-core/) too.
Here it is the git submodule `core/`, fixed at one commit. The "Download ZIP" of GitHub leaves it out: use git.

```
git clone --recurse-submodules https://github.com/spedygiorgio/abs-numerical-methods-python
```

In a clone made without that option: `git submodule update --init`.

| Command | Result |
|---|---|
| `pip install ".[test]"`, then `pytest` | installs and tests |
| `python -m build` | source distribution (with a copy of the C++ library) and wheel, in `dist/` |
| `ABSPACK_BUNDLE_OPENBLAS=1 python -m build --wheel` | wheel that contains OpenBLAS (Linux, Windows) |
| `cibuildwheel` | wheels to be distributed |

The wheel does not depend on the version of Python, so one per operating system is enough.
Without that variable the library uses the BLAS it finds on the computer, otherwise its own matrix product.
`abspack.library_info()` says which. To force one: `pip install . -C cmake.define.ABSPACK_BLAS=OFF`.

**Moving to a newer version of the C++ library**, for example 2.3.0:

```
git -C core fetch --tags
git -C core checkout 2.3.0
git add core
```

Then run the tests and commit. A release has the same `version` in `pyproject.toml`, and the same tag, as the C++ library and the R package.
To try a library that is not committed yet: `pip install . -C cmake.define.ABSPACK_CORE_DIR=/path/to/cpp`.

## Licence

Apache 2.0. The wheels that contain OpenBLAS include its licence, in `abspack/_lib/LICENSE-OpenBLAS.txt`.
