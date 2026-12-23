"""Equations that arrive one at a time."""

from __future__ import annotations

import ctypes
import operator
import threading
import weakref

import numpy as np
from numpy.typing import ArrayLike

from ._capi import Int, check, leading, lib, output, pointer, tolerance, vector

_KINDS = {"basic": 0, "minnorm": 1}  # ABSP_STREAM_BASIC, ABSP_STREAM_MINNORM


class Stream:
    """A linear system in ``n`` unknowns to which equations are added one at a time.

    After each equation the solution is up to date, at a cost of the order of ``n * rank`` or ``n * n``
    operations instead of those of a new solution from scratch.  Before the first equation ``x`` is zero.

    Parameters
    ----------
    n : int
        Number of unknowns.
    kind : {"basic", "minnorm"}
        The solution to keep when there are many: a basic one, as :func:`solve`, or the one of minimum norm, as
        :func:`minnorm`.
    dep_tol, res_tol : float, optional
        As in :func:`solve`.

    Examples
    --------
    >>> import abspack
    >>> s = abspack.Stream(2, "minnorm")
    >>> s.add([1, 1], 2)
    True
    >>> s.x
    array([1., 1.])
    >>> s.add([2, 2], 4)         # nothing new
    False
    """

    def __init__(self, n: int, kind: str = "basic", *, dep_tol: float | None = None, res_tol: float | None = None):
        self._n = operator.index(n)
        if self._n < 1:
            raise ValueError("n must be at least 1")
        if kind not in _KINDS:
            raise ValueError(f"kind must be 'basic' or 'minnorm', not {kind!r}")
        self._kind = kind
        # One stream must not be used by two threads at once, and ctypes lets other threads run during a
        # call: the lock makes them wait for each other.
        self._lock = threading.Lock()
        handle = ctypes.c_void_p()
        check(
            lib.absp_dstream_create(
                _KINDS[kind], self._n, tolerance(dep_tol, "dep_tol"), tolerance(res_tol, "res_tol"), ctypes.byref(handle)
            )
        )
        self._handle = handle
        # Releases the memory of the C object when this one disappears, or at the end of the program.
        weakref.finalize(self, lib.absp_dstream_free, handle)

    def add(self, a: ArrayLike, beta: float) -> bool:
        """Add the equation ``a'x = beta``.

        Returns ``True`` if the equation is new, ``False`` if the previous ones already imply it.

        Raises
        ------
        IncompatibleError
            The equation contradicts the previous ones.  It is ignored and the stream can still be used.
        """
        a, added = vector(a, "a", self._n), ctypes.c_int()
        beta = float(beta)
        if not np.isfinite(beta):
            raise ValueError("beta is NaN or infinity")
        with self._lock:
            check(lib.absp_dstream_add(self._handle, pointer(a), 1, beta, ctypes.byref(added)))
        return bool(added.value)

    def _solution(self) -> tuple[np.ndarray, int]:
        x, rank = output(self._n), Int()
        with self._lock:
            check(lib.absp_dstream_solution(self._handle, pointer(x), ctypes.byref(rank)))
        return x, rank.value

    @property
    def x(self) -> np.ndarray:
        """The current solution (a new array every time)."""
        return self._solution()[0]

    @property
    def rank(self) -> int:
        """Number of independent equations so far."""
        return self._solution()[1]

    @property
    def n(self) -> int:
        """Number of unknowns."""
        return self._n

    @property
    def kind(self) -> str:
        """``"basic"`` or ``"minnorm"``."""
        return self._kind

    def nullspace(self) -> np.ndarray:
        """Basis of the null space of the equations so far, as in :func:`nullspace`."""
        Z, rank = output(self._n, self._n), Int()
        x = output(self._n)
        with self._lock:  # one lock for the two calls: the rank must be that of this basis
            check(lib.absp_dstream_solution(self._handle, pointer(x), ctypes.byref(rank)))
            check(lib.absp_dstream_nullspace(self._handle, pointer(Z), leading(self._n)))
        return Z[:, : self._n - rank.value].copy(order="F")

    def __repr__(self) -> str:
        return f"<abspack.Stream {self._kind}, {self.rank} independent equations in {self._n} unknowns>"
