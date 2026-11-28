// Phase 3 driver: quadtree + Barnes-Hut repulsion at Y0, checked against the reference.
// Usage: ./main_rep data/k49_norm_10NN [L] [direct]
#define _POSIX_C_SOURCE 200809L
#include "bh.h"
#include "data.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

// max |a - b| / max |b| over 2n entries
static double rel_err(const double *a, const double *b, int64_t m) {
    double md = 0, mb = 0;
    for (int64_t k = 0; k < m; k++) {
        if (fabs(a[k] - b[k]) > md) md = fabs(a[k] - b[k]);
        if (fabs(b[k]) > mb) mb = fabs(b[k]);
    }
    return md / mb;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s data/<graph> [L] [direct]\n", argv[0]); return 1; }
    int L = argc > 2 ? atoi(argv[2]) : 7;
    int do_direct = argc > 3 && strcmp(argv[3], "direct") == 0;
    state_t S; ref_t R;
    if (read_state(argv[1], &S) || read_ref(argv[1], &R)) return 1;
    int64_t n = S.n;
    double *F = malloc(2 * n * sizeof(double));
    double Z;
    qtree T;

    double t0 = now();
    if (qt_build(&T, S.Y0, n, L)) { fprintf(stderr, "bad depth L=%d (1..%d)\n", L, QT_MAXL); return 1; }
    double t1 = now();
    qt_masses(&T);
    double t2 = now();
    repulsion(&T, S.theta, F, &Z);
    double t3 = now();

    printf("L = %d (%lld x %lld leaves), theta = %g\n", L, 1LL << L, 1LL << L, S.theta);
    printf("build: %.3f s, centers of mass: %.3f s, walk: %.3f s\n", t1 - t0, t2 - t1, t3 - t2);
    printf("Z = %.10g (ref %.10g), relative error = %.3g\n", Z, R.Z, fabs(Z - R.Z) / R.Z);
    printf("Frep_1 = (%.6g, %.6g), ref (%.6g, %.6g)\n", F[0], F[1], R.Frep[0], R.Frep[1]);
    printf("Frep relative error = max|F - ref| / max|ref| = %.3g\n", rel_err(F, R.Frep, 2 * n));

    if (do_direct) {
        double *Fd = malloc(2 * n * sizeof(double)), Zd;
        double t4 = now();
        repulsion_direct(S.Y0, n, Fd, &Zd);
        double t5 = now();
        printf("direct O(n^2): %.3f s (Barnes-Hut walk: %.3f s)\n", t5 - t4, t3 - t2);
        printf("direct vs ref: Z rel %.3g, Frep rel %.3g\n", fabs(Zd - R.Z) / R.Z, rel_err(Fd, R.Frep, 2 * n));
        printf("BH vs direct:  Z rel %.3g, Frep rel %.3g\n", fabs(Z - Zd) / Zd, rel_err(F, Fd, 2 * n));
        free(Fd);
    }
    qt_free(&T); free(F); free(S.Y0); free(R.beta); free(R.Fattr); free(R.Frep);
    return 0;
}
