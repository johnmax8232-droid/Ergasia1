// Optional picture: iterate the t-SNE optimizer from Y0 (or from a random start) and save the points.
// Usage: ./embed data/<graph> [--tag seq] [--iters 300] [--u 10] [--theta 0.5] [--L 7] [--random]
// Works with whichever implementation of the phases it is linked with (seq, OpenMP, ...).
// Saves results/<graph>-<tag>-u<u>-th<theta>.bin :
//   int64 n, int64 iters, double u, double theta, double Y[2n], int64 label[n]
// Update (README): v <- 0.8 v - 200 gain g ; y <- y + v ; one gain per point:
//   gain + 0.2 if g.v < 0, else 0.8 gain, never below 0.01.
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

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void usage(const char *p) {
    fprintf(stderr, "usage: %s data/<graph> [--tag name] [--iters N] [--u U] [--theta T] [--L L] [--random]\n", p);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 2) usage(argv[0]);
    const char *tag = "seq";
    int iters = 300, L = 7, random_init = 0;
    double u = -1, theta = -1;
    for (int a = 2; a < argc; a++) {
        if (!strcmp(argv[a], "--tag") && a + 1 < argc) tag = argv[++a];
        else if (!strcmp(argv[a], "--iters") && a + 1 < argc) iters = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--u") && a + 1 < argc) u = atof(argv[++a]);
        else if (!strcmp(argv[a], "--theta") && a + 1 < argc) theta = atof(argv[++a]);
        else if (!strcmp(argv[a], "--L") && a + 1 < argc) L = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--random")) random_init = 1;
        else usage(argv[0]);
    }
    graph_t W; state_t S;
    if (read_graph(argv[1], &W) || read_state(argv[1], &S)) return 1;
    if (u < 0) u = S.u;
    if (theta < 0) theta = S.theta;
    int64_t n = W.n;
    if (n <= 0) { fprintf(stderr, "empty graph\n"); return 1; }
    csr_t A = {n, W.colptr, W.row, W.val};   // symmetric: CSC arrays = CSR arrays

    double *beta = malloc(n * sizeof(double));
    double *P = malloc(W.nnz * sizeof(double));
    compute_P(&A, (int)u, beta, P);          // depends on u only, computed once
    double sumplogp = 0;
    for (int64_t e = 0; e < W.nnz; e++) if (P[e] > 0) sumplogp += P[e] * log(P[e]);

    double *Y = malloc(2 * n * sizeof(double));
    if (random_init) {                        // small Gaussian blob, fixed seed
        srand(12345);
        for (int64_t k = 0; k < 2 * n; k++) {
            double r1 = (rand() + 1.0) / (RAND_MAX + 2.0), r2 = (rand() + 1.0) / (RAND_MAX + 2.0);
            Y[k] = 1e-4 * sqrt(-2.0 * log(r1)) * cos(6.283185307179586 * r2);
        }
    } else {
        memcpy(Y, S.Y0, 2 * n * sizeof(double));
    }
    double *V = calloc((size_t)n, 2 * sizeof(double));
    double *gain = malloc(n * sizeof(double));
    for (int64_t i = 0; i < n; i++) gain[i] = 1.0;
    double *Fa = malloc(2 * n * sizeof(double)), *Fr = malloc(2 * n * sizeof(double));

    printf("%s: n = %lld, u = %g, theta = %g, L = %d, %d iterations, start: %s\n", argv[1],
           (long long)n, u, theta, L, iters, random_init ? "random (early exaggeration 12 for 250 its)" : "Y0");
    double t0 = now();
    for (int it = 0; it < iters; it++) {
        double alpha = (random_init && it < 250) ? 12.0 : 1.0;   // early exaggeration = P scaled by alpha
        double Z;
        qtree T;
        attraction(&A, P, Y, Fa);
        qt_build(&T, Y, n, L);
        qt_masses(&T);
        repulsion(&T, theta, Fr, &Z);
        qt_free(&T);

        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            double gx = 4.0 * (alpha * Fa[2 * i] - Fr[2 * i]);
            double gy = 4.0 * (alpha * Fa[2 * i + 1] - Fr[2 * i + 1]);
            double gn = (gx * V[2 * i] + gy * V[2 * i + 1] < 0) ? gain[i] + 0.2 : gain[i] * 0.8;
            if (gn < 0.01) gn = 0.01;
            gain[i] = gn;
            V[2 * i] = 0.8 * V[2 * i] - 200.0 * gn * gx;
            V[2 * i + 1] = 0.8 * V[2 * i + 1] - 200.0 * gn * gy;
            Y[2 * i] += V[2 * i];
            Y[2 * i + 1] += V[2 * i + 1];
        }
        double mx = 0, my = 0;                // keep the cloud centered
        #pragma omp parallel for reduction(+ : mx, my)
        for (int64_t i = 0; i < n; i++) { mx += Y[2 * i]; my += Y[2 * i + 1]; }
        mx /= n; my /= n;
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; i++) { Y[2 * i] -= mx; Y[2 * i + 1] -= my; }

        if (it % 50 == 0 || it == iters - 1) {   // KL(P||Q) = sum p log p + sum p log(1+d^2) + log Z
            double s = 0;
            #pragma omp parallel for schedule(static) reduction(+ : s)
            for (int64_t i = 0; i < n; i++)
                for (int64_t e = A.rowptr[i]; e < A.rowptr[i + 1]; e++) {
                    int64_t j = A.col[e];
                    double dx = Y[2 * i] - Y[2 * j], dy = Y[2 * i + 1] - Y[2 * j + 1];
                    s += P[e] * log(1.0 + dx * dx + dy * dy);
                }
            printf("iteration %4d  KL = %.4f  (%.1f s)\n", it, sumplogp + s + log(Z), now() - t0);
        }
    }

    const char *base = strrchr(argv[1], '/');
    base = base ? base + 1 : argv[1];
    char path[512];
    mkdir("results", 0755);
    snprintf(path, sizeof path, "results/%s-%s-u%g-th%g.bin", base, tag, u, theta);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 1; }
    int64_t it64 = iters;
    fwrite(&n, 8, 1, f); fwrite(&it64, 8, 1, f); fwrite(&u, 8, 1, f); fwrite(&theta, 8, 1, f);
    fwrite(Y, sizeof(double), 2 * n, f);
    if (W.label) fwrite(W.label, sizeof(int64_t), n, f);
    else { int64_t *z = calloc(n, sizeof(int64_t)); fwrite(z, sizeof(int64_t), n, f); free(z); }
    fclose(f);
    printf("saved %s\n", path);

    free(beta); free(P); free(Y); free(V); free(gain); free(Fa); free(Fr);
    free_graph(&W); free(S.Y0);
    return 0;
}
