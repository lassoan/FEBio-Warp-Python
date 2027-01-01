"""A sparse direct solve on the CPU of a Mac with Apple's Accelerate framework.

FEBio counterpart: AccelerateSparseSolver in NumCore (AccelerateSparseSolver.cpp,
registered as "accelerate" in NumCore.cpp and FEBio's default on macOS where
Pardiso is not built in), read on FEBio's develop branch and not at this
repository's pinned commit. Both use Accelerate's Sparse Solvers,
a supernodal Cholesky and LDL^T that run on all cores, and both try Cholesky
first for a symmetric matrix. FEBio's has more (LU and QR for a matrix that
is not symmetric, iterative methods, scaling); this one has what step 2
below adds, and gives a matrix that is not symmetric to SciPy.

It is not a method of the package yet. `enable()` adds it by the name
"accelerate" with `warp_linear.register`, so a run asks for it with
`linear_solver="accelerate"` in a process that has called `enable()`; "auto"
never stands for it. It is for runs on a Mac, which has no CUDA device and
so no cuDSS, where the other direct solve is SciPy's SuperLU on one core
("direct").

What it does with a matrix A (BSR, 3x3 blocks):

1. A goes to the host as scalar CSR. Accelerate factors a symmetric matrix
   from one triangle, so A is compared with its transpose first
   (`SYMMETRY_TOLERANCE`). A matrix that is not symmetric (the open device
   and dilation models, and the tangent of FEBio's edge-to-surface sliding
   contact, give one) is solved by SciPy's sparse LU as "direct" does, and
   `STATS["unsymmetric"]` counts it.
2. The symbolic factorization (the ordering, by METIS, and the elimination
   tree) is kept for the pattern and serves every matrix inside it, as
   "cudss-padded" keeps its analysis (cudss_reuse.py). The pattern only
   grows: a matrix with entries outside it is analysed on the union, and the
   places it does not use are zeros. The ordering costs three to four
   numeric factorizations at 270,000 unknowns, which is why it is kept.
3. Cholesky is tried first. A tangent that is not positive definite (it
   happens away from the solution, with contact) is factored as LDL^T, and
   Cholesky is then left out for a growing number of factorizations. A matrix
   that LDL^T cannot factor either is a failed step (SolveError). Accelerate's
   LDL^T does not always report a singular matrix (one with an empty row
   passes), so every solution from LDL^T factors is put back in A x = b, and
   a backward error above `BACKWARD_ERROR` is a failed step too.

The C functions are in _accelerate.c beside this file, compiled on first use
with the system's C compiler (`cc`, from Xcode's command line tools) into
Warp's kernel cache folder. There is no prebuilt library: the package has no
build step of its own.

Verification: tests/test_accelerate.py, against a dense solve of small
matrices, on macOS only. FP64 throughout; no refinement.
"""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import warp as wp

from ...assembly.system import SolveError
from . import warp_linear

#: The name `enable` registers.
NAME = "accelerate"
#: A is taken as symmetric where max|A - A^T| is at most this times max|A|. Assembly sums the two triangles in
#: different orders, so they differ by round-off; what is factored is the upper triangle.
SYMMETRY_TOLERANCE = 1e-12
#: The most of max|A x - b| / (max row sum of |A| * max|x| + max|b|) for a solution from LDL^T factors: well above
#: the round-off of a stable solve (1e-16), well below what a singular matrix leaves (of order 1).
BACKWARD_ERROR = 1e-10
#: Kinds of factorization and orderings, by the numbers _accelerate.c takes.
CHOLESKY, LDLT, LDLT_PIVOTED = 0, 1, 2
AMD, METIS = 1, 2
#: After a Cholesky that failed, it is left out for this many factorizations at first, then twice as many, to this most.
SKIP_FIRST, SKIP_MOST = 4, 64
#: A kept pattern is dropped where a matrix uses less than this part of it: another model of the same size.
KEEP_PART = 0.5

STATS = {"factorizations": 0, "analyses": 0, "grown": 0, "ldlt": 0, "unsymmetric": 0}

_SOURCE = pathlib.Path(__file__).with_name("_accelerate.c")
#: The compiled C functions, once loaded (`_load`): a list so that it is filled in place.
_LIBRARY: list = []
#: Unknowns -> the pattern kept for matrices of that size.
_patterns: dict = {}


class AccelerateUnavailable(ImportError):
    """The Accelerate solver cannot be used here: not macOS, or no C compiler to build its C functions with."""


def reset_stats() -> None:
    for key in STATS:
        STATS[key] = 0


def available() -> bool:
    """Whether the solver can run here: macOS, with SciPy and a C compiler or the library already built."""
    try:
        _load()
    except AccelerateUnavailable:
        return False
    return True


def enable() -> None:
    """Add the solver by the name "accelerate" (`warp_linear.register`); a second call does nothing.

    Raises:
        AccelerateUnavailable: not macOS, SciPy is not installed, or the C functions cannot be built.
    """
    _load()
    if not warp_linear.is_registered(NAME):
        warp_linear.register(NAME, AccelerateFactors)


def drop() -> None:
    """Forget every kept pattern and its symbolic factorization."""
    _patterns.clear()


def _load():
    """The compiled C functions, built on first use."""
    if _LIBRARY:
        return _LIBRARY[0]
    if sys.platform != "darwin":
        raise AccelerateUnavailable('linear solver "accelerate" is Apple\'s Accelerate framework: macOS only')
    try:
        import scipy.sparse  # noqa: F401  (the matrix goes through it)
    except ImportError as err:
        raise AccelerateUnavailable('linear solver "accelerate" needs SciPy: install the "warp" extra') from err
    wp.init()
    source = _SOURCE.read_bytes()
    built = (
        pathlib.Path(wp.config.kernel_cache_dir)
        / f"febio_warp_accelerate_{hashlib.sha256(source).hexdigest()[:16]}.dylib"
    )
    if not built.exists():
        compiler = shutil.which("cc")
        if compiler is None:
            raise AccelerateUnavailable(
                'linear solver "accelerate" compiles its C functions on first use and found no C compiler (cc): '
                "install Xcode's command line tools (xcode-select --install)"
            )
        built.parent.mkdir(parents=True, exist_ok=True)
        # Built beside its final name and moved there: another process may be building the same file.
        partial = built.with_suffix(f".{id(source)}.partial")
        done = subprocess.run(
            [compiler, "-O2", "-shared", "-o", str(partial), str(_SOURCE), "-framework", "Accelerate"],
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            raise AccelerateUnavailable(
                f'linear solver "accelerate": {compiler} could not build {_SOURCE.name}:\n{done.stderr}'
            )
        partial.replace(built)
    library = ctypes.CDLL(str(built))
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    library.febio_warp_accelerate_symbolic.restype = pointer
    library.febio_warp_accelerate_symbolic.argtypes = [
        integer,
        pointer,
        pointer,
        integer,
        integer,
        ctypes.POINTER(integer),
    ]
    library.febio_warp_accelerate_numeric.restype = pointer
    library.febio_warp_accelerate_numeric.argtypes = [
        pointer,
        integer,
        pointer,
        pointer,
        pointer,
        ctypes.POINTER(integer),
    ]
    library.febio_warp_accelerate_solve.restype = None
    library.febio_warp_accelerate_solve.argtypes = [pointer, integer, integer, pointer]
    library.febio_warp_accelerate_free_numeric.restype = None
    library.febio_warp_accelerate_free_numeric.argtypes = [pointer]
    library.febio_warp_accelerate_free_symbolic.restype = None
    library.febio_warp_accelerate_free_symbolic.argtypes = [pointer]
    _LIBRARY.append(library)
    return library


class _Symbolic:
    """The symbolic factorization of a pattern: the upper triangle of a symmetric matrix by rows (starts, columns)."""

    def __init__(self, n: int, starts: np.ndarray, columns: np.ndarray, kind: int, order: int):
        self.n, self.starts, self.columns = n, starts, columns  # kept: Accelerate reads them at every factorization
        self.library = _load()
        status = ctypes.c_int(0)
        self.handle = self.library.febio_warp_accelerate_symbolic(
            n, starts.ctypes.data, columns.ctypes.data, kind, order, ctypes.byref(status)
        )
        if not self.handle:
            raise SolveError(f"Accelerate could not analyse the matrix (status {status.value})")
        STATS["analyses"] += 1

    def factor(self, values: np.ndarray):
        """The numeric factorization of `values` on the pattern; None where it fails."""
        status = ctypes.c_int(0)
        handle = self.library.febio_warp_accelerate_numeric(
            self.handle,
            self.n,
            self.starts.ctypes.data,
            self.columns.ctypes.data,
            values.ctypes.data,
            ctypes.byref(status),
        )
        return _Numeric(self, handle) if handle else None

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.febio_warp_accelerate_free_symbolic(self.handle)
            self.handle = None


class _Numeric:
    def __init__(self, symbolic: _Symbolic, handle):
        self.symbolic, self.handle = symbolic, handle  # the symbolic part must outlive its factors

    def solve(self, b: np.ndarray) -> np.ndarray:
        """x with A x = b; for a two-dimensional b, one right-hand side per row."""
        x = np.array(b, dtype=np.float64, order="C")
        n = self.symbolic.n
        self.symbolic.library.febio_warp_accelerate_solve(self.handle, n, x.size // n, x.ctypes.data)
        return x

    def __del__(self):
        if getattr(self, "handle", None):
            self.symbolic.library.febio_warp_accelerate_free_numeric(self.handle)
            self.handle = None


class _Pattern:
    """The pattern kept for matrices of one size, with its symbolic factorizations (step 2 of the module text)."""

    def __init__(self, n: int):
        self.n = n
        self.keys = np.zeros(0, dtype=np.int64)  # row * n + column of the upper triangle, sorted
        self.starts = self.columns = None
        self.symbolic: dict = {}  # kind -> _Symbolic
        self.skip = self.wait = 0

    def place(self, upper) -> np.ndarray:
        """The values of `upper` (CSR, sorted, the upper triangle) on the kept pattern, which grows to hold them."""
        n = self.n
        keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(upper.indptr)) * n + upper.indices
        if len(keys) == len(self.keys) and np.array_equal(keys, self.keys):
            return np.ascontiguousarray(upper.data, dtype=np.float64)
        at = np.searchsorted(self.keys, keys)
        inside = at < len(self.keys)
        inside[inside] = self.keys[at[inside]] == keys[inside]
        if not inside.all():
            if len(self.keys):
                STATS["grown"] += 1
            self.keys = np.insert(self.keys, at[~inside], keys[~inside])
            self.columns = np.ascontiguousarray(self.keys % n, dtype=np.int32)
            self.starts = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(np.bincount(self.keys // n, minlength=n), out=self.starts[1:])
            self.symbolic = {}
            at = np.searchsorted(self.keys, keys)
        values = np.zeros(len(self.keys))
        values[at] = upper.data
        return values

    def analysed(self, kind: int, order: int = METIS) -> _Symbolic:
        if kind not in self.symbolic:
            self.symbolic[kind] = _Symbolic(self.n, self.starts, self.columns, kind, order)
        return self.symbolic[kind]

    def factor(self, values: np.ndarray) -> tuple:
        """Step 3 of the module text. Returns (factors, whether they are Cholesky's)."""
        numeric = None
        if self.skip:
            self.skip -= 1
        else:
            numeric = self.analysed(CHOLESKY).factor(values)
            self.wait = 0 if numeric is not None else min(SKIP_MOST, max(SKIP_FIRST, 2 * self.wait))
            self.skip = self.wait
        if numeric is not None:
            return numeric, True
        STATS["ldlt"] += 1
        numeric = self.analysed(LDLT).factor(values)
        if numeric is None:
            # Pivoting across supernodes; its own analysis, with AMD, is made for this matrix alone.
            numeric = _Symbolic(self.n, self.starts, self.columns, LDLT_PIVOTED, AMD).factor(values)
        if numeric is None:
            raise SolveError("the sparse direct solve failed: Accelerate could not factor the matrix (singular)")
        return numeric, False


class AccelerateFactors(warp_linear.Factors):
    """The factors of one matrix by Accelerate, or by SciPy's sparse LU where the matrix is not symmetric.

    The factory that `enable` registers: `AccelerateFactors(A, columns)`; `columns` is not read.
    """

    factor_dtype = "float64"
    refine = 0

    def __init__(self, A, columns: int = 0):
        import scipy.sparse

        _load()
        n, nnz = A.nrow, A.nnz_sync()
        matrix = scipy.sparse.bsr_matrix(
            (A.values.numpy()[:nnz], A.columns.numpy()[:nnz], A.offsets.numpy()[: n + 1]), shape=(3 * n, 3 * A.ncol)
        ).tocsr()
        STATS["factorizations"] += 1
        self.numeric = self.lu = self.check = None
        difference = abs(matrix - matrix.T)
        largest = abs(matrix).max() if matrix.nnz else 0.0
        if matrix.shape[0] != matrix.shape[1] or (difference.nnz and difference.max() > SYMMETRY_TOLERANCE * largest):
            STATS["unsymmetric"] += 1
            try:
                self.lu = warp_linear.sparse_host_factor(A, NAME)
            except RuntimeError as err:  # SuperLU: exactly singular
                raise SolveError(f"the sparse direct solve failed: {err}") from err
            return
        upper = scipy.sparse.triu(matrix, format="csr")
        upper.sort_indices()
        pattern = _patterns.get(upper.shape[0])
        if pattern is None or upper.nnz < KEEP_PART * len(pattern.keys):
            pattern = _patterns[upper.shape[0]] = _Pattern(upper.shape[0])
        self.numeric, positive_definite = pattern.factor(pattern.place(upper))
        if not positive_definite:
            self.check = (matrix, abs(matrix).sum(axis=1).max())

    def _solve(self, b: np.ndarray) -> np.ndarray:
        """Rows of b are right-hand sides."""
        x = self.numeric.solve(b) if self.numeric is not None else self.lu.solve(np.asfortranarray(b.T)).T
        if not np.isfinite(x).all():
            raise SolveError("the sparse direct solve returned a non-finite solution")
        if self.check is not None:
            matrix, norm = self.check
            for row, right in zip(x, b, strict=True):
                if abs(matrix @ row - right).max() > BACKWARD_ERROR * (norm * abs(row).max() + abs(right).max()):
                    raise SolveError(
                        "the sparse direct solve failed: the LDL^T factors do not solve the system (singular)"
                    )
        return x

    def _back_solve(self, b):
        x = self._solve(b.numpy().reshape(1, -1))
        return wp.array(np.ascontiguousarray(x).reshape(-1, 3), dtype=wp.vec3d, device=b.device)

    def _back_solve_many(self, B):
        k = B.shape[0]
        X = self._solve(B.numpy().reshape(k, -1))
        return wp.array(np.ascontiguousarray(X).reshape(k, -1, 3), dtype=wp.vec3d, device=B.device)
