// Compare two result files written by main_seq: ./cmpbin a.bin b.bin
// Exit code 0 if every array agrees to a relative 1e-9 (parallel sums change the order of additions).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static double *rd(FILE *f, int64_t m) {
    double *a = malloc(m * sizeof(double));
    if (fread(a, sizeof(double), m, f) != (size_t)m) { fprintf(stderr, "short read\n"); exit(1); }
    return a;
}
static double rel(const double *a, const double *b, int64_t m) {
    double md = 0, mb = 0;
    for (int64_t k = 0; k < m; k++) {
        if (fabs(a[k] - b[k]) > md) md = fabs(a[k] - b[k]);
        if (fabs(b[k]) > mb) mb = fabs(b[k]);
    }
    return mb > 0 ? md / mb : md;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s a.bin b.bin\n", argv[0]); return 1; }
    FILE *fa = fopen(argv[1], "rb"), *fb = fopen(argv[2], "rb");
    if (!fa || !fb) { fprintf(stderr, "cannot open input\n"); return 1; }
    int64_t na, nb; double Za, Zb;
    if (fread(&na, 8, 1, fa) != 1 || fread(&Za, 8, 1, fa) != 1 ||
        fread(&nb, 8, 1, fb) != 1 || fread(&Zb, 8, 1, fb) != 1) { fprintf(stderr, "bad header\n"); return 1; }
    if (na != nb) { fprintf(stderr, "different n\n"); return 1; }
    const char *name[4] = {"beta", "Fattr", "Frep", "grad"};
    int64_t len[4] = {na, 2 * na, 2 * na, 2 * na};
    double worst = fabs(Za - Zb) / Zb;
    printf("Z: rel diff %.3g\n", worst);
    for (int a = 0; a < 4; a++) {
        double *x = rd(fa, len[a]), *y = rd(fb, len[a]);
        double r = rel(x, y, len[a]);
        printf("%s: rel diff %.3g\n", name[a], r);
        if (r > worst) worst = r;
        free(x); free(y);
    }
    printf(worst < 1e-9 ? "AGREE\n" : "DIFFER\n");
    return worst < 1e-9 ? 0 : 2;
}
