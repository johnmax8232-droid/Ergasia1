// Phase 2: attraction = sparse (n x n) times dense (n x 2), entries of A computed on the fly.
#include "attraction.h"

void attraction(const csr_t *W, const double *Pval, const double *Y, double *F) {
    // Rows are independent and each writes only F[2i], F[2i+1]: this is the loop you parallelize.
    // The cost of row i is proportional to its degree, so use dynamic scheduling.
    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < W->n; i++) {
        double xi = Y[2 * i], yi = Y[2 * i + 1];
        double fx = 0, fy = 0;
        for (int64_t e = W->rowptr[i]; e < W->rowptr[i + 1]; e++) {
            int64_t j = W->col[e];
            double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];
            double q = Pval[e] / (1.0 + dx * dx + dy * dy);   // A_ij = p_ij (1 + d_ij^2)^-1
            fx += q * dx;
            fy += q * dy;
        }
        F[2 * i] = fx;
        F[2 * i + 1] = fy;
    }
}
