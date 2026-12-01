// Phase 2 (Pthreads): attraction = sparse (n x n) times dense (n x 2), entries of A computed on the fly.
#include "attraction.h"
#include "pt.h"

typedef struct { const csr_t *W; const double *Pval, *Y; double *F; } ctx_t;

// Rows are independent and each writes only F[2i], F[2i+1]. Row cost ~ degree -> dynamic chunks.
static void body(int tid, int64_t lo, int64_t hi, void *a) {
    (void)tid;
    ctx_t *c = a;
    for (int64_t i = lo; i < hi; i++) {
        double xi = c->Y[2 * i], yi = c->Y[2 * i + 1];
        double fx = 0, fy = 0;
        for (int64_t e = c->W->rowptr[i]; e < c->W->rowptr[i + 1]; e++) {
            int64_t j = c->W->col[e];
            double dx = xi - c->Y[2 * j], dy = yi - c->Y[2 * j + 1];
            double q = c->Pval[e] / (1.0 + dx * dx + dy * dy);   // A_ij = p_ij (1 + d_ij^2)^-1
            fx += q * dx;
            fy += q * dy;
        }
        c->F[2 * i] = fx;
        c->F[2 * i + 1] = fy;
    }
}

void attraction(const csr_t *W, const double *Pval, const double *Y, double *F) {
    ctx_t c = {W, Pval, Y, F};
    pt_parallel_for(W->n, 256, body, &c);
}
