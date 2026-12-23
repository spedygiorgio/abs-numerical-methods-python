"""Equations that arrive one at a time."""

from __future__ import annotations

import ctypes
import operator
import threading
import weakref

import numpy as np
from numpy.typing import ArrayLike

from ._capi import Int, check, leading, lib, output, pointer, tolerance, vector

_KINDS = {"basic": 0, "minnorm": 1, "editable": 2}  # ABSP_STREAM_BASIC, _MINNORM, _EDITABLE


class Stream:
    """A linear system in ``n`` unknowns to which equations are added one at a time.

    After each equation the solution is up to date, at a cost of the order of ``n * rank`` or ``n * n``
    operations instead of those of a new solution from scratch.  Before the first equation ``x`` is zero.

    Parameters
    ----------
    n : int
        Number of unknowns.
    kind : {"basic", "minnorm", "editable"}
        The solution to keep when there are many: a basic one, as :func:`solve`, or the one of minimum norm, as
        :func:`minnorm`.  ``"editable"`` keeps a basic one and also allows :meth:`remove`, :meth:`rank_one` and
        :meth:`set_rhs`, with three times the memory of ``"basic"``.
    dep_tol, res_tol : float, optional
        As in :func:`solve`, but the default ``dep_tol`` is ``1e-10``.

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
            raise ValueError(f"kind must be 'basic', 'minnorm' or 'editable', not {kind!r}")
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

    def _need_editable(self) -> None:
        if self._kind != "editable":
            raise TypeError(f"a stream of kind {self._kind!r} cannot be changed: create it with kind='editable'")

    def remove(self, i: int) -> None:
        """Remove an equation (``kind="editable"`` only).

        The stream holds only the equations for which :meth:`add` returned ``True``, numbered from 0 in the order
        in which they arrived; those after ``i`` move back by one place.  The redundant ones were never
        held: if some of them become independent because of the removal, add them again.
        """
        self._need_editable()
        i = operator.index(i)
        with self._lock:
            status = lib.absp_dstream_remove(self._handle, i)
            if status != -2:
                check(status)
        if status == -2:
            raise IndexError(f"there is no equation {i}")

    def rank_one(self, u: ArrayLike, v: ArrayLike) -> int | None:
        """Change the matrix of the equations from ``A`` to ``A + u v'`` (``kind="editable"`` only).

        The right-hand sides stay the same.  ``u`` has one element per equation held (see :meth:`remove`), ``v`` one
        per unknown.  To replace row ``i``: ``u`` is zero except ``u[i] = 1``, and ``v = new - old``.  To replace column
        ``j``: ``u = new - old``, and ``v`` is zero except ``v[j] = 1``.

        Returns ``None``, or the number of an equation that has become a combination of the others and was
        therefore removed.

        Raises
        ------
        IncompatibleError
            The new equations would contradict each other.  Nothing is changed.

        Examples
        --------
        >>> import abspack
        >>> s = abspack.Stream(2, "editable")
        >>> s.add([1, 0], 1), s.add([0, 1], 2)
        (True, True)
        >>> s.rank_one([0, 1], [1, 0])           # the second equation becomes x + y = 2
        >>> s.x
        array([1., 1.])
        """
        self._need_editable()
        v, removed = vector(v, "v", self._n), Int()
        with self._lock:  # the number of equations must not change between the check of u and the call
            u = vector(u, "u", self._rank())
            check(lib.absp_dstream_rank_one(self._handle, pointer(u), pointer(v), ctypes.byref(removed)))
        return None if removed.value < 0 else removed.value

    def set_rhs(self, b: ArrayLike) -> None:
        """Replace the right-hand sides, one per equation held (``kind="editable"`` only)."""
        self._need_editable()
        with self._lock:
            check(lib.absp_dstream_set_rhs(self._handle, pointer(vector(b, "b", self._rank()))))

    def _rank(self) -> int:
        """Number of equations held.  To be called with the lock taken."""
        x, rank = output(self._n), Int()
        check(lib.absp_dstream_solution(self._handle, pointer(x), ctypes.byref(rank)))
        return rank.value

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
