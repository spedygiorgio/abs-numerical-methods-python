"""Speed and accuracy of abspack against NumPy (that is, LAPACK).

Run it with one thread, or with as many as you like:   OPENBLAS_NUM_THREADS=1 python benchmark.py
The comparison is fair only if abspack uses an optimised BLAS: see the first line of the output.
"""

import time

import numpy as np

import abspack


def seconds(function, *arguments, repeat=3):
    """Best time of a few runs, and the last result."""
    best = np.inf
    for _ in range(repeat):
        start = time.perf_counter()
        result = function(*arguments)
        best = min(best, time.perf_counter() - start)
    return best, result


print(f"abspack {abspack.__version__}, matrix products: {abspack.library_info()['blas']}; NumPy {np.__version__}")
rng = np.random.default_rng(0)

print("\nSquare systems n x n, and least squares 2n x n: seconds")
print("     n    solve  minnorm | np.solve ||    lstsq | np.lstsq")
for n in (100, 500, 1000, 2000):
    A, b, T, c = rng.standard_normal((n, n)), rng.standard_normal(n), rng.standard_normal((2 * n, n)), rng.standard_normal(2 * n)
    times = [
        seconds(abspack.solve, A, b)[0],
        seconds(abspack.minnorm, A, b)[0],
        seconds(np.linalg.solve, A, b)[0],
        seconds(abspack.lstsq, T, c)[0],
        seconds(lambda: np.linalg.lstsq(T, c, rcond=None))[0],
    ]
    print("%6d %8.4f %8.4f | %8.4f || %8.4f | %8.4f" % (n, *times))

print("\nOne more equation when there are already n/2, in n unknowns: seconds")
print("     n  Stream.add + x | minnorm from scratch | np.lstsq from scratch")
for n in (200, 1000):
    m = n // 2
    A, b = rng.standard_normal((m + 3, n)), rng.standard_normal(m + 3)
    stream = abspack.Stream(n, "minnorm")
    for i in range(m):
        stream.add(A[i], b[i])
    rows = iter(range(m, m + 3))  # a new equation at every repetition

    def one_more():
        i = next(rows)
        stream.add(A[i], b[i])
        return stream.x

    t, x = seconds(one_more)
    t1, x1 = seconds(abspack.minnorm, A, b)
    t2, _ = seconds(lambda: np.linalg.lstsq(A, b, rcond=None))
    print("%6d %15.5f | %20.4f | %21.4f    (difference %.0e)" % (n, t, t1, t2, np.linalg.norm(x - x1.x)))
