"""Exceptions.  Wrong arguments give the usual ``ValueError`` and ``TypeError``; those below say that the
arguments are fine and the *problem* is not."""

from __future__ import annotations

import numpy as np


class AbspackError(np.linalg.LinAlgError):
    """Base class.  It is a ``LinAlgError``, so code written for NumPy catches it too.

    ``result`` is what the function would have returned, when it is still of use, otherwise ``None``.
    """

    def __init__(self, message: str, result=None):
        super().__init__(message)
        self.result = result

    def __reduce__(self):  # keeps `result` when the exception travels between processes
        return type(self), (self.args[0], self.result)


class IncompatibleError(AbspackError):
    """The equations contradict each other: no exact solution exists."""


class SingularError(AbspackError):
    """The minimiser does not exist or is not unique."""


class UnboundedError(AbspackError):
    """The objective decreases without limit: there is no minimum."""


class NotPositiveDefiniteError(AbspackError):
    """The matrix of the quadratic form is not positive definite."""


class NoIntegerSolutionError(IncompatibleError):
    """The equations have real solutions, but no integer one."""


class DependentRowsError(AbspackError):
    """The rows of the matrix are linearly dependent, or more than its columns: the method does not apply."""


class NotConvergedError(AbspackError):
    """The iteration stopped before reaching the tolerance; ``result`` is the best point found."""
