// Direct O(n^2) sum against Barnes-Hut: below what n is the direct sum faster?
// Uses the first n points of Y0 for a list of n. Link it with the bh.c of the version to test
// (sequential, OpenMP, Pthreads or Cilk): the direct sum and the walk are parallel in the parallel ones.
// Usage: ./crossover data/<graph> [tag] [reps]      prints CSV and writes results/crossover-<tag>.csv
// For every n, L = round(log4(n / 8)) (about 8 points per leaf), clamped to 1..QT_MAXL.
// Times are the minimum over reps (at most 3 reps for n > 12000, where the direct sum is slow).
#define _POSIX_C_SOURCE 200809L
#include "bh.h"
#include "data.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s data/<graph> [tag] [reps]\n", argv[0]); return 1; }
    const char *tag = argc > 2 ? argv[2] : "seq";
    int reps = argc > 3 ? atoi(argv[3]) : 5;
    state_t S;
    if (read_state(argv[1], &S)) return 1;
    int64_t list[] = {100, 200, 400, 800, 1000, 1500, 2000, 3000, 5000, 8000, 12000, 20000, 0};
    size_t cnt = sizeof list / sizeof *list;
    if (S.n <= 40000) list[cnt - 1] = S.n;   // last row: the whole graph, if the direct sum is affordable
    else cnt--;
    mkdir("results", 0755);
    char path[256];
    snprintf(path, sizeof path, "results/crossover-%s.csv", tag);
    FILE *f = fopen(path, "w");
    const char *hdr = "n,L,direct_s,bh_build_s,bh_masses_s,bh_walk_s,bh_total_s,bh_faster";
    printf("%s\n", hdr);
    if (f) fprintf(f, "%s\n", hdr);
    {   // untimed warm-up: the first parallel region starts the thread team, keep that out of the timings
        int64_t w = S.n < 2000 ? S.n : 2000;
        double *F = malloc(2 * w * sizeof(double)), Z;
        qtree T;
        repulsion_direct(S.Y0, w, F, &Z);
        qt_build(&T, S.Y0, w, 3);
        qt_masses(&T);
        repulsion(&T, S.theta, F, &Z);
        qt_free(&T);
        free(F);
    }
    for (size_t k = 0; k < cnt; k++) {
        int64_t n = list[k];
        if (n > S.n) continue;
        int L = (int)lround(log((double)n / 8.0) / log(4.0));
        if (L < 1) L = 1;
        if (L > QT_MAXL) L = QT_MAXL;
        int r = n > 12000 ? (reps > 3 ? 3 : reps) : reps;
        double *F = malloc(2 * n * sizeof(double)), Z;
        double bd = 1e30, bb = 1e30, bm = 1e30, bw = 1e30, bt = 1e30;
        for (int i = 0; i < r; i++) {
            double t0 = now();
            repulsion_direct(S.Y0, n, F, &Z);
            double d = now() - t0;
            qtree T;
            double t1 = now();
            qt_build(&T, S.Y0, n, L);
            double t2 = now();
            qt_masses(&T);
            double t3 = now();
            repulsion(&T, S.theta, F, &Z);
            double t4 = now();
            qt_free(&T);
            if (d < bd) bd = d;
            if (t2 - t1 < bb) bb = t2 - t1;
            if (t3 - t2 < bm) bm = t3 - t2;
            if (t4 - t3 < bw) bw = t4 - t3;
            if (t4 - t1 < bt) bt = t4 - t1;
        }
        char line[256];
        snprintf(line, sizeof line, "%lld,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%s", (long long)n, L, bd, bb, bm, bw, bt,
                 bt < bd ? "yes" : "no");
        printf("%s\n", line);
        if (f) fprintf(f, "%s\n", line);
        free(F);
    }
    if (f) { fclose(f); printf("wrote %s\n", path); }
    free(S.Y0);
    return 0;
}
