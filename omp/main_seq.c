// Sequential t-SNE gradient at Y0: P, attraction, quadtree, Barnes-Hut repulsion, gradient.
// Usage: ./main_seq data/<graph> [L]      (default L = 7)
// Saves results/<graph>-seq.bin: int64 n, double Z, then beta[n], Fattr[2n], Frep[2n], grad[2n].
#define _POSIX_C_SOURCE 200809L
#include "attraction.h"
#include "bh.h"
#include "data.h"
#include "p_matrix.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

// max |a - b| / max |b|
static double rel_err(const double *a, const double *b, int64_t m) {
    double md = 0, mb = 0;
    for (int64_t k = 0; k < m; k++) {
        if (fabs(a[k] - b[k]) > md) md = fabs(a[k] - b[k]);
        if (fabs(b[k]) > mb) mb = fabs(b[k]);
    }
    return mb > 0 ? md / mb : md;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s data/<graph> [L]\n", argv[0]); return 1; }
    int L = argc > 2 ? atoi(argv[2]) : 7;
    graph_t W; state_t S; ref_t R;
    if (read_graph(argv[1], &W) || read_state(argv[1], &S) || read_ref(argv[1], &R)) return 1;

    csr_t A = {W.n, W.colptr, W.row, W.val};   // symmetric: CSC arrays = CSR arrays
    int64_t n = W.n;
    double *beta = malloc(n * sizeof(double));
    double *P = malloc(W.nnz * sizeof(double));
    double *Fa = malloc(2 * n * sizeof(double));
    double *Fr = malloc(2 * n * sizeof(double));
    double *G = malloc(2 * n * sizeof(double));
    double Z;
    qtree T;

    //Parameters
    int u = (int)S.u;
    double theta = S.theta;

    double t0 = now();
    compute_P(&A, u, beta, P);
    double t1 = now();
    attraction(&A, P, S.Y0, Fa);
    double t2 = now();
    if (qt_build(&T, S.Y0, n, L)) { fprintf(stderr, "bad depth L=%d (1..%d)\n", L, QT_MAXL); return 1; }
    double t3 = now();
    qt_masses(&T);
    double t4 = now();
    repulsion(&T, theta, Fr, &Z);
    double t5 = now();
    for (int64_t k = 0; k < 2 * n; k++) G[k] = 4.0 * (Fa[k] - Fr[k]);
    double t6 = now();

#ifdef _OPENMP
    printf("OpenMP threads: %d\n", omp_get_max_threads());
#endif
    printf("%s: n = %lld, nnz = %lld, u = %g, theta = %g, L = %d\n", argv[1],
           (long long)n, (long long)W.nnz, (double)u, (double)theta, L);
    printf("P: %.6f  attraction: %.6f  build: %.6f  masses: %.6f  walk: %.6f  gradient: %.6f  total: %.6f s\n",
           t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t6 - t0);
    printf("beta:  rel err = %.3g\n", rel_err(beta, R.beta, n));
    printf("Fattr: rel err = %.3g\n", rel_err(Fa, R.Fattr, 2 * n));
    printf("Frep:  rel err = %.3g\n", rel_err(Fr, R.Frep, 2 * n));
    printf("Z = %.10g (ref %.10g), rel err = %.3g\n", Z, R.Z, fabs(Z - R.Z) / R.Z);

    // save the results
    const char *base = strrchr(argv[1], '/');
    base = base ? base + 1 : argv[1];
    char path[512];
    mkdir("results", 0755);
    snprintf(path, sizeof path, "results/%s-seq.bin", base);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    fwrite(&n, sizeof n, 1, f);
    fwrite(&Z, sizeof Z, 1, f);
    fwrite(beta, sizeof(double), n, f);
    fwrite(Fa, sizeof(double), 2 * n, f);
    fwrite(Fr, sizeof(double), 2 * n, f);
    fwrite(G, sizeof(double), 2 * n, f);
    fclose(f);
    printf("saved %s\n", path);

    qt_free(&T); free(beta); free(P); free(Fa); free(Fr); free(G);
    free_graph(&W); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
    return 0;
}
