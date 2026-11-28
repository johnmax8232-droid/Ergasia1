// Phase 3: fixed-depth quadtree and Barnes-Hut walk for the repulsion F_rep and the normalization Z.
#include "bh.h"
#include <math.h>
#include <stdlib.h>

int qt_build(qtree *T, const double *Y, int64_t n, int L) {
    if (L < 1 || L > QT_MAXL) return 1;
    T->L = L; T->n = n;
    int64_t G = 1LL << L, cells = G * G;

    // bounding square
    double minx = Y[0], maxx = Y[0], miny = Y[1], maxy = Y[1];
    #pragma omp parallel for reduction(min : minx, miny) reduction(max : maxx, maxy)
    for (int64_t i = 1; i < n; i++) {
        double x = Y[2 * i], y = Y[2 * i + 1];
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
    }
    T->x0 = minx; T->y0 = miny;
    T->side = fmax(maxx - minx, maxy - miny);
    if (T->side <= 0) T->side = 1.0;

    // counting sort of the points by leaf
    T->start = calloc(cells + 1, sizeof(int64_t));
    T->perm = malloc(n * sizeof(int64_t));
    T->sy = malloc(2 * n * sizeof(double));
    int32_t *lid = malloc(n * sizeof(int32_t));
    double inv = G / T->side;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        int64_t gx = (int64_t)((Y[2 * i] - T->x0) * inv);
        int64_t gy = (int64_t)((Y[2 * i + 1] - T->y0) * inv);
        if (gx >= G) gx = G - 1;
        if (gy >= G) gy = G - 1;
        lid[i] = (int32_t)(gy * G + gx);
    }
    // The histogram and the scatter below stay sequential for now (cheap compared with the walk).
    for (int64_t i = 0; i < n; i++) T->start[lid[i] + 1]++;
    for (int64_t c = 0; c < cells; c++) T->start[c + 1] += T->start[c];   // start[c] = first slot of c
    for (int64_t i = 0; i < n; i++) {
        int64_t p = T->start[lid[i]]++;                                    // start[c] now = end of c
        T->perm[p] = i;
        T->sy[2 * p] = Y[2 * i];
        T->sy[2 * p + 1] = Y[2 * i + 1];
    }
    for (int64_t c = cells; c > 0; c--) T->start[c] = T->start[c - 1];     // shift back to begin of c
    T->start[0] = 0;
    free(lid);

    for (int l = 0; l <= L; l++) {
        int64_t m = 1LL << (2 * l);
        T->cnt[l] = calloc(m, sizeof(int64_t));
        T->cx[l] = calloc(m, sizeof(double));
        T->cy[l] = calloc(m, sizeof(double));
    }
    return 0;
}

void qt_masses(qtree *T) {
    int L = T->L;
    int64_t G = 1LL << L, cells = G * G;
    // leaves: sums over their points (leaves are independent)
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < cells; c++) {
        double sx = 0, sy = 0;
        for (int64_t s = T->start[c]; s < T->start[c + 1]; s++) { sx += T->sy[2 * s]; sy += T->sy[2 * s + 1]; }
        T->cnt[L][c] = T->start[c + 1] - T->start[c];
        T->cx[L][c] = sx; T->cy[L][c] = sy;
    }
    // parents: sum of the four children, level by level (cells of one level are independent)
    for (int l = L - 1; l >= 0; l--) {
        int64_t Gl = 1LL << l, Gc = 2 * Gl;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int64_t py = 0; py < Gl; py++)
            for (int64_t px = 0; px < Gl; px++) {
                int64_t p = py * Gl + px, n = 0;
                double sx = 0, sy = 0;
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++) {
                        int64_t c = (2 * py + dy) * Gc + (2 * px + dx);
                        n += T->cnt[l + 1][c]; sx += T->cx[l + 1][c]; sy += T->cy[l + 1][c];
                    }
                T->cnt[l][p] = n; T->cx[l][p] = sx; T->cy[l][p] = sy;
            }
    }
    // sums -> centers of mass
    for (int l = 0; l <= L; l++) {
        int64_t m = 1LL << (2 * l);
        #pragma omp parallel for schedule(static)
        for (int64_t c = 0; c < m; c++)
            if (T->cnt[l][c] > 0) { T->cx[l][c] /= T->cnt[l][c]; T->cy[l][c] /= T->cnt[l][c]; }
    }
}

void qt_free(qtree *T) {
    free(T->start); free(T->perm); free(T->sy);
    for (int l = 0; l <= T->L; l++) { free(T->cnt[l]); free(T->cx[l]); free(T->cy[l]); }
}

typedef struct { int l; int64_t c; } item_t;

void repulsion(const qtree *T, double theta, double *Frep, double *Zout) {
    int L = T->L;
    int64_t n = T->n;
    double th2 = theta * theta;
    // squared cell diagonal per level: (side * sqrt2 / 2^l)^2
    double r2[QT_MAXL + 1];
    for (int l = 0; l <= L; l++) r2[l] = 2.0 * T->side * T->side / (double)(1LL << (2 * l));

    double Z = 0;
    // LOOP: points are independent (walk in leaf order for locality). Each iteration has its own
    // stack; Z is a reduction. Cost per point varies -> dynamic scheduling.
    #pragma omp parallel for schedule(dynamic, 64) reduction(+ : Z)
    for (int64_t k = 0; k < n; k++) {
        double xi = T->sy[2 * k], yi = T->sy[2 * k + 1];
        double fx = 0, fy = 0, z = 0;
        item_t st[4 * (QT_MAXL + 1) + 4];
        int sp = 0;
        st[sp++] = (item_t){0, 0};
        while (sp > 0) {
            item_t it = st[--sp];
            int64_t N = T->cnt[it.l][it.c];
            if (N == 0) continue;
            double dx = xi - T->cx[it.l][it.c], dy = yi - T->cy[it.l][it.c];
            double d2 = dx * dx + dy * dy;
            if (r2[it.l] < th2 * d2) {                       // r_cell / d < theta: far enough, one blob
                double q = 1.0 / (1.0 + d2);
                z += N * q;
                double f = N * q * q;
                fx += f * dx; fy += f * dy;
            } else if (it.l == L) {                          // leaf: its points one by one
                for (int64_t s = T->start[it.c]; s < T->start[it.c + 1]; s++) {
                    if (s == k) continue;                    // not itself
                    double ex = xi - T->sy[2 * s], ey = yi - T->sy[2 * s + 1];
                    double q = 1.0 / (1.0 + ex * ex + ey * ey);
                    z += q;
                    fx += q * q * ex; fy += q * q * ey;
                }
            } else {                                         // open the cell: visit the four children
                int64_t Gl = 1LL << it.l, Gc = 2 * Gl;
                int64_t px = it.c & (Gl - 1), py = it.c >> it.l;
                for (int dy2 = 0; dy2 < 2; dy2++)
                    for (int dx2 = 0; dx2 < 2; dx2++)
                        st[sp++] = (item_t){it.l + 1, (2 * py + dy2) * Gc + (2 * px + dx2)};
            }
        }
        int64_t i = T->perm[k];
        Frep[2 * i] = fx; Frep[2 * i + 1] = fy;              // not divided by Z yet
        Z += z;
    }
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < 2 * n; i++) Frep[i] /= Z;
    *Zout = Z;
}

void repulsion_direct(const double *Y, int64_t n, double *Frep, double *Zout) {
    double Z = 0;
    #pragma omp parallel for schedule(static) reduction(+ : Z)
    for (int64_t i = 0; i < n; i++) {
        double fx = 0, fy = 0, z = 0;
        for (int64_t j = 0; j < n; j++) {
            if (j == i) continue;
            double dx = Y[2 * i] - Y[2 * j], dy = Y[2 * i + 1] - Y[2 * j + 1];
            double q = 1.0 / (1.0 + dx * dx + dy * dy);
            z += q;
            fx += q * q * dx; fy += q * q * dy;
        }
        Frep[2 * i] = fx; Frep[2 * i + 1] = fy;
        Z += z;
    }
    for (int64_t i = 0; i < 2 * n; i++) Frep[i] /= Z;
    *Zout = Z;
}
