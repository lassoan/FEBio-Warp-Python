// The calls of accelerate.py into Apple's Accelerate framework (Sparse Solvers), as plain C functions for ctypes.
// The framework's own interface passes structures by value and is partly inline in its headers, which ctypes
// cannot call. The symbolic factorization (ordering and elimination tree of a pattern) is kept apart from the
// numeric one, so that matrices of one pattern share it.
//
// A matrix is symmetric and given by its lower triangle by columns, which is its upper triangle by rows.
#include <Accelerate/Accelerate.h>
#include <stdlib.h>

typedef struct { SparseOpaqueSymbolicFactorization factorization; } FebioWarpSymbolic;
typedef struct { SparseOpaqueFactorization_Double factorization; } FebioWarpNumeric;

static SparseMatrixStructure structure(int n, long *column_starts, int *row_indices) {
  SparseAttributes_t attributes = {0};
  attributes.triangle = SparseLowerTriangle;
  attributes.kind = SparseSymmetric;
  SparseMatrixStructure s = {.rowCount = n, .columnCount = n, .columnStarts = column_starts, .rowIndices = row_indices,
                             .attributes = attributes, .blockSize = 1};
  return s;
}

// Accelerate's default handler prints and aborts the process; a failure is returned as a status instead.
static void quiet(const char *message) { (void)message; }

// kind: 0 Cholesky, 1 LDL^T, 2 LDL^T with threshold partial pivoting. order: 0 Accelerate's default, 1 AMD, 2 METIS.
// Returns NULL, and the framework's status in *status, where the analysis fails.
void *febio_warp_accelerate_symbolic(int n, long *column_starts, int *row_indices, int kind, int order, int *status) {
  SparseSymbolicFactorOptions options = {
      .control = SparseDefaultControl,
      .orderMethod = order == 1 ? SparseOrderAMD : order == 2 ? SparseOrderMetis : SparseOrderDefault,
      .order = NULL, .ignoreRowsAndColumns = NULL, .malloc = malloc, .free = free, .reportError = quiet};
  SparseFactorization_t type =
      kind == 0 ? SparseFactorizationCholesky : kind == 1 ? SparseFactorizationLDLT : SparseFactorizationLDLTTPP;
  FebioWarpSymbolic *handle = malloc(sizeof(FebioWarpSymbolic));
  handle->factorization = SparseFactor(type, structure(n, column_starts, row_indices), options);
  *status = (int)handle->factorization.status;
  if (handle->factorization.status != SparseStatusOK) {
    SparseCleanup(handle->factorization);
    free(handle);
    return NULL;
  }
  return handle;
}

// The numeric factorization of `values` on the pattern of `symbolic`. NULL where it fails: for Cholesky, a matrix
// that is not positive definite; for any kind, a singular one.
void *febio_warp_accelerate_numeric(void *symbolic, int n, long *column_starts, int *row_indices, double *values,
                                    int *status) {
  SparseMatrix_Double A = {.structure = structure(n, column_starts, row_indices), .data = values};
  FebioWarpNumeric *handle = malloc(sizeof(FebioWarpNumeric));
  handle->factorization = SparseFactor(((FebioWarpSymbolic *)symbolic)->factorization, A);
  *status = (int)handle->factorization.status;
  if (handle->factorization.status != SparseStatusOK) {
    SparseCleanup(handle->factorization);
    free(handle);
    return NULL;
  }
  return handle;
}

// x := A^-1 x, for `count` right-hand sides of n entries each, one after the other in x.
void febio_warp_accelerate_solve(void *numeric, int n, int count, double *x) {
  for (int j = 0; j < count; j++) {
    DenseVector_Double v = {.count = n, .data = x + (size_t)j * n};
    SparseSolve(((FebioWarpNumeric *)numeric)->factorization, v);
  }
}

void febio_warp_accelerate_free_numeric(void *handle) {
  if (handle) {
    SparseCleanup(((FebioWarpNumeric *)handle)->factorization);
    free(handle);
  }
}

void febio_warp_accelerate_free_symbolic(void *handle) {
  if (handle) {
    SparseCleanup(((FebioWarpSymbolic *)handle)->factorization);
    free(handle);
  }
}
