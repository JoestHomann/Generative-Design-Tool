"""Sparse symmetric positive definite solves: PARDISO if installed, SuperLU otherwise."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

try:
    import pypardiso
    from pypardiso.pardiso_wrapper import PyPardisoError
except (ImportError, OSError):  # OSError: the MKL library could not be loaded
    pypardiso = None
    PyPardisoError = RuntimeError

NAME = ("sparse direct Cholesky (Intel MKL PARDISO)" if pypardiso is not None
        else "sparse direct LU (SciPy SuperLU)")

_SPD = 2
_ANALYSE, _FACTOR_AND_SOLVE, _RELEASE = 11, 23, -1


class SpdSolver:
    """Solves A x = b for matrices that share one sparsity pattern (upper triangle, CSR).

    The symbolic analysis is done once and reused, which matters in the optimizer, where
    only the values change. Raises RuntimeError if A is not positive definite.
    """

    def __init__(self) -> None:
        self._pardiso: Any = None

    def solve(self, upper: sp.csr_matrix, rhs: FloatArray) -> FloatArray:
        if pypardiso is None:
            full = (upper + sp.triu(upper, 1).T).tocsc()
            lu = spla.splu(full, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                           options={"SymmetricMode": True})
            out: FloatArray = lu.solve(rhs)
            return out
        b = np.asfortranarray(rhs)
        try:
            if self._pardiso is None:
                self._pardiso = pypardiso.PyPardisoSolver(mtype=_SPD)
                # finding the library takes half a second, so remember where it is
                os.environ.setdefault("PYPARDISO_MKL_RT", self._pardiso.libmkl._name)
                self._call(_ANALYSE, upper, np.zeros_like(b))
            return self._call(_FACTOR_AND_SOLVE, upper, b)
        except PyPardisoError as exc:
            raise RuntimeError(f"stiffness matrix is not positive definite ({exc})") from None

    def _call(self, phase: int, a: sp.csr_matrix, b: FloatArray) -> FloatArray:
        self._pardiso.set_phase(phase)
        out: FloatArray = self._pardiso._call_pardiso(a, b)
        return out

    def __del__(self) -> None:
        if self._pardiso is not None:
            try:
                self._pardiso.free_memory(everything=True)
            except Exception:  # interpreter shutdown
                pass


def symmetric_product(upper: sp.csr_matrix, x: FloatArray) -> FloatArray:
    out: FloatArray = upper @ x + upper.T @ x - (upper.diagonal() * x.T).T
    return out
