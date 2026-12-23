"""Nonlinear equations and nonlinear least squares."""

import numpy as np
import pytest

import abspack

METHODS = ["implicit_lu", "huang", "newton", "quasi_newton"]


def f(x):
    """Broyden's tridiagonal function."""
    return (3 - 2 * x) * x + 1 - np.r_[0, x[:-1]] - 2 * np.r_[x[1:], 0]


def jacobian(x):
    n = x.size
    return np.diag(3 - 4 * x) - np.eye(n, k=-1) - 2 * np.eye(n, k=1)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("derivatives", [None, jacobian])
@pytest.mark.parametrize("safeguards", [True, False])
def test_nonlinear(method, derivatives, safeguards):
    calls = 0

    def counted(x):
        nonlocal calls
        calls += 1
        return f(x)

    r = abspack.nonlinear(counted, -np.ones(8), derivatives, method=method, safeguards=safeguards)
    assert np.abs(f(r.x)).max() == pytest.approx(r.residual, abs=1e-14) and r.residual <= 1e-10
    assert r.evaluations == calls and r.iterations > 0


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("derivatives", [False, True])
def test_componentwise(method, derivatives):
    """The same points, whichever way the functions are given."""
    whole = abspack.nonlinear(f, -np.ones(8), jacobian if derivatives else None, method=method)
    single = abspack.nonlinear(
        lambda i, x: f(x)[i],
        -np.ones(8),
        (lambda i, x: jacobian(x)[i]) if derivatives else None,
        method=method,
        componentwise=True,
    )
    np.testing.assert_array_equal(whole.x, single.x)
    assert whole.iterations == single.iterations


def test_nonsymmetric_jacobian():
    """Rows and columns are not exchanged: Newton with the right matrix solves a linear system in one step."""
    A = np.array([[1.0, 2, 0], [0, 1, 5], [3, 0, 1]])
    r = abspack.nonlinear(lambda x: A @ x - [3, 6, 4], [0, 0, 0], lambda x: A, method="newton")
    np.testing.assert_allclose(r.x, 1)
    assert r.iterations == 1


def test_nonlinear_not_solved():
    # No solution: the smallest value is at 0. Which rule stops the method there depends on the rounding of the
    # approximate derivatives, so the message is not checked.
    with pytest.raises(abspack.NotConvergedError) as caught:
        abspack.nonlinear(lambda x: x**2 + 1, [1.0])
    assert abs(caught.value.result.x[0]) < 1e-3 and caught.value.result.residual == pytest.approx(1)


def test_undefined_points():
    """log is NaN beyond 0: the step is shortened."""
    with np.errstate(invalid="ignore"):
        assert abspack.nonlinear(np.log, [10.0]).x[0] == pytest.approx(1)


def test_nonlinear_errors():
    def broken(x):
        raise ZeroDivisionError("mine")

    with pytest.raises(ZeroDivisionError, match="mine"):
        abspack.nonlinear(broken, [1, 2])
    with pytest.raises(ZeroDivisionError, match="mine"):
        abspack.nonlinear(f, [1, 2], broken)
    with pytest.raises(ValueError, match=r"f must return an array of shape \(2,\)"):
        abspack.nonlinear(lambda x: [1, 2, 3], [1, 2])
    with pytest.raises(TypeError, match="real numbers"):
        abspack.nonlinear(lambda x: x * 1j, [1, 2])
    with pytest.raises(ValueError, match="method must be one of"):
        abspack.nonlinear(f, [1, 2], method="brown")
    with pytest.raises(ValueError, match="empty"):
        abspack.nonlinear(f, [])


def test_nested():
    """A function that calls the library again."""
    A = np.array([[2.0, 1], [1, 3]])
    r = abspack.nonlinear(lambda x: abspack.solve(A, x**3).x - abspack.solve(A, [8, 27]).x, [1.5, 2.5])
    np.testing.assert_allclose(r.x, [2, 3])


T = np.linspace(0, 2, 12)
Y = 2 * np.exp(1.1 * T) + 0.3 * np.cos(9 * T)  # does not fit exactly


def residuals(p):
    return p[0] * np.exp(p[1] * T) - Y


def derivatives(p):
    e = np.exp(p[1] * T)
    return np.column_stack([e, p[0] * T * e])


@pytest.mark.parametrize("method", ["predicted", "refreshed", "gauss_newton"])
@pytest.mark.parametrize("given", [{}, {"jacobian": derivatives}, {"jvp": lambda p, d: derivatives(p) @ d}])
def test_least_squares(method, given):
    r = abspack.nonlinear_lstsq(residuals, [1, 1], **given, method=method)
    assert r.sum_squares == pytest.approx(np.sum(residuals(r.x) ** 2))
    assert np.abs(derivatives(r.x).T @ residuals(r.x)).max() < 1e-5
    best = abspack.nonlinear_lstsq(residuals, [1, 1], derivatives, method="gauss_newton")
    np.testing.assert_allclose(r.x, best.x, rtol=1e-6)


def test_least_squares_errors():
    with pytest.raises(ValueError, match="not both"):
        abspack.nonlinear_lstsq(residuals, [1, 1], derivatives, jvp=derivatives)
    with pytest.raises(ValueError, match=r"jacobian must return an array of shape \(12, 2\)"):
        abspack.nonlinear_lstsq(residuals, [1, 1], lambda p: derivatives(p).T)
    with pytest.raises(abspack.NotConvergedError) as caught:
        abspack.nonlinear_lstsq(residuals, [1, 0], max_iter=1)
    assert caught.value.result.x.shape == (2,)
    with pytest.raises(ValueError, match="must return a vector"):
        abspack.nonlinear_lstsq(lambda p: 1.0, [1, 1])
