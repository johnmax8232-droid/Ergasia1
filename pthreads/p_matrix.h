#ifndef P_MATRIX_H
#define P_MATRIX_H
#include <stdint.h>

// Symmetric sparse matrix in compressed form (rows == columns because W is symmetric).
// Column indices must be sorted inside each row.
typedef struct {
    int64_t n;
    const int64_t *rowptr;   // n + 1
    const int64_t *col;      // nnz
    const double *val;       // nnz
} csr_t;

// beta[n] and Pval[nnz] (same pattern as W) are filled by the caller's buffers.
void compute_P(const csr_t *W, int u, double *beta, double *Pval);

#endif
