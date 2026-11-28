// Phase 1 driver: read a graph, compute beta and P, compare beta with the reference.
// Usage: ./main_p data/k49_norm_10NN
#define _POSIX_C_SOURCE 200809L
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

    // W is symmetric: its CSC arrays are also its CSR arrays, no copy needed.
    csr_t A = {W.n, W.colptr, W.row, W.val};
    for (int64_t i = 0; i < A.n; i++)
        for (int64_t e = A.rowptr[i] + 1; e < A.rowptr[i + 1]; e++)
            if (A.col[e - 1] >= A.col[e]) { fprintf(stderr, "columns not sorted in row %lld\n", (long long)i); return 1; }

    double *beta = malloc(W.n * sizeof(double));
    double *P = malloc(W.nnz * sizeof(double));

    double t0 = now();
    compute_P(&A, (int)S.u, beta, P);
    double t1 = now();

    double maxdiff = 0, sumP = 0;
    int64_t worst = 0;
    for (int64_t i = 0; i < W.n; i++) {
        double diff = fabs(beta[i] - R.beta[i]);
        if (diff > maxdiff) { maxdiff = diff; worst = i; }
    }
    for (int64_t e = 0; e < W.nnz; e++) sumP += P[e];

    // How many rows of the reference are non-uniform, and how many betas differ at all.
    int64_t nz = 0, ndiff = 0;
    for (int64_t i = 0; i < W.n; i++) {
        if (R.beta[i] > 0) nz++;
        if (beta[i] != R.beta[i]) ndiff++;
    }

    // Independent check: recompute each row's entropy from our beta, compare with the target.
    double worstH = 0;
    for (int64_t i = 0; i < W.n; i++) {
        int64_t s = A.rowptr[i], d = A.rowptr[i + 1] - s;
        if (d == 0 || beta[i] == 0) continue;            // uniform rows: skip
        double wmax = 0, sum = 0, H = 0;
        for (int64_t k = 0; k < d; k++) if (A.val[s + k] > wmax) wmax = A.val[s + k];
        for (int64_t k = 0; k < d; k++) sum += pow(A.val[s + k] / wmax, beta[i]);
        for (int64_t k = 0; k < d; k++) {
            double p = pow(A.val[s + k] / wmax, beta[i]) / sum;
            if (p > 0) H -= p * log(p);
        }
        double err = fabs(H - log(fmin(S.u, (double)d)));
        if (err > worstH) worstH = err;
    }

    printf("P phase: %.3f s\n", t1 - t0);
    printf("nodes with beta>0 in ref: %lld, nodes where beta differs: %lld\n",
           (long long)nz, (long long)ndiff);
    printf("worst |H - log min(u,d)| = %.3g (tolerance 1e-5)\n", worstH);
    printf("sum(P) = %.10f (should be 1)\n", sumP);
    printf("beta_1 = %.6g (ref %.6g)\n", beta[0], R.beta[0]);
    printf("max |beta - ref| = %.3g at node %lld (beta %.6g, ref %.6g)\n",
           maxdiff, (long long)worst, beta[worst], R.beta[worst]);

    free(beta); free(P);
    free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
    return 0;
}