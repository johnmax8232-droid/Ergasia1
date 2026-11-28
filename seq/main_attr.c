// Phases 1+2 driver: P, then F_attr at Y0, checked against the reference.
// Usage: ./main_attr data/k49_norm_10NN
#define _POSIX_C_SOURCE 200809L
#include "attraction.h"
#include "data.h"
#include "p_matrix.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s data/<graph>\n", argv[0]); return 1; }
    graph_t W; state_t S; ref_t R;
    if (read_graph(argv[1], &W) || read_state(argv[1], &S) || read_ref(argv[1], &R)) return 1;

    csr_t A = {W.n, W.colptr, W.row, W.val};   // symmetric: CSC arrays = CSR arrays
    int64_t n = W.n;
    double *beta = malloc(n * sizeof(double));
    double *P = malloc(W.nnz * sizeof(double));
    double *F = malloc(2 * n * sizeof(double));

    double t0 = now();
    compute_P(&A, (int)S.u, beta, P);
    double t1 = now();
    attraction(&A, P, S.Y0, F);
    double t2 = now();

    double maxdiff = 0, maxref = 0;
    int64_t worst = 0;
    for (int64_t k = 0; k < 2 * n; k++) {
        double diff = fabs(F[k] - R.Fattr[k]);
        if (diff > maxdiff) { maxdiff = diff; worst = k / 2; }
        if (fabs(R.Fattr[k]) > maxref) maxref = fabs(R.Fattr[k]);
    }

    printf("P phase: %.3f s, attraction: %.3f s\n", t1 - t0, t2 - t1);
    printf("Fattr_1 = (%.6g, %.6g), ref (%.6g, %.6g)\n", F[0], F[1], R.Fattr[0], R.Fattr[1]);
    printf("max |F - ref| = %.3g at node %lld, max|ref| = %.3g, relative error = %.3g\n",
           maxdiff, (long long)worst, maxref, maxdiff / maxref);

    free(beta); free(P); free(F);
    free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
    return 0;
}
