// Phase 3 (OpenCilk): fixed-depth quadtree and Barnes-Hut walk for the repulsion F_rep and the normalization Z.
// Reductions (bounding box, Z) are done with one partial result per chunk of iterations, combined in
// order afterwards, so the sums are the same in every run.
#include "bh.h"
#include <cilk/cilk.h>
#include <math.h>
#include <stdlib.h>

typedef struct { double mnx, mny, mxx, mxy; } box_t;

// ---------------------------------------------------------------- build
#define BCHUNK 8192

int qt_build(qtree *T, const double *Y, int64_t n, int L) {
    if (L < 1 || L > QT_MAXL) return 1;
    T->L = L; T->n = n;
    int64_t G = 1LL << L, cells = G * G;

    // bounding square: partial box per chunk, then combined
    int64_t nch = (n + BCHUNK - 1) / BCHUNK;
    box_t *bx = malloc(nch * sizeof(box_t));
    #pragma cilk grainsize 1
    cilk_for (int64_t c = 0; c < nch; c++) {
        int64_t lo = c * BCHUNK, hi = lo + BCHUNK < n ? lo + BCHUNK : n;
        box_t b = {Y[2 * lo], Y[2 * lo + 1], Y[2 * lo], Y[2 * lo + 1]};
        for (int64_t i = lo + 1; i < hi; i++) {
            double x = Y[2 * i], y = Y[2 * i + 1];
            if (x < b.mnx) b.mnx = x;
            if (y < b.mny) b.mny = y;
            if (x > b.mxx) b.mxx = x;
            if (y > b.mxy) b.mxy = y;
        }
        bx[c] = b;
    }
    double minx = bx[0].mnx, miny = bx[0].mny, maxx = bx[0].mxx, maxy = bx[0].mxy;
    for (int64_t c = 1; c < nch; c++) {
        if (bx[c].mnx < minx) minx = bx[c].mnx;
        if (bx[c].mny < miny) miny = bx[c].mny;
        if (bx[c].mxx > maxx) maxx = bx[c].mxx;
        if (bx[c].mxy > maxy) maxy = bx[c].mxy;
    }
    free(bx);
    T->x0 = minx; T->y0 = miny;
    T->side = fmax(maxx - minx, maxy - miny);
    if (T->side <= 0) T->side = 1.0;

    T->start = calloc(cells + 1, sizeof(int64_t));
    T->perm = malloc(n * sizeof(int64_t));
    T->sy = malloc(2 * n * sizeof(double));
    int32_t *lid = malloc(n * sizeof(int32_t));
    double inv = G / T->side, x0 = T->x0, y0 = T->y0;
    #pragma cilk grainsize 8192
    cilk_for (int64_t i = 0; i < n; i++) {          // leaf of every point
        int64_t gx = (int64_t)((Y[2 * i] - x0) * inv);
        int64_t gy = (int64_t)((Y[2 * i + 1] - y0) * inv);
        if (gx >= G) gx = G - 1;
        if (gy >= G) gy = G - 1;
        lid[i] = (int32_t)(gy * G + gx);
    }

    // The histogram and the scatter of the counting sort stay sequential (cheap next to the walk).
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

// ---------------------------------------------------------------- centers of mass
// Every loop is written as an outer cilk_for over chunks of cells (one task per chunk) with a plain
// inner loop, the same shape as the P-row and walk loops. A level with at most MCHUNK cells is one
// chunk, so the small levels of the tree run serially.
#define MCHUNK 1024
#define CCHUNK 4096

void qt_masses(qtree *T) {
    int L = T->L;
    int64_t cells = 1LL << (2 * L);
    int64_t nch = (cells + MCHUNK - 1) / MCHUNK;
    // leaves are independent
    #pragma cilk grainsize 1
    cilk_for (int64_t ch = 0; ch < nch; ch++) {
        int64_t lo = ch * MCHUNK, hi = lo + MCHUNK < cells ? lo + MCHUNK : cells;
        for (int64_t c = lo; c < hi; c++) {
            double sx = 0, sy = 0;
            for (int64_t s = T->start[c]; s < T->start[c + 1]; s++) { sx += T->sy[2 * s]; sy += T->sy[2 * s + 1]; }
            T->cnt[L][c] = T->start[c + 1] - T->start[c];
            T->cx[L][c] = sx; T->cy[L][c] = sy;
        }
    }
    // parents: sum of the four children, level by level (cells of one level are independent)
    for (int l = L - 1; l >= 0; l--) {
        int64_t Gl = 1LL << l, Gc = 2 * Gl, m = 1LL << (2 * l);
        int64_t nchl = (m + MCHUNK - 1) / MCHUNK;
        #pragma cilk grainsize 1
        cilk_for (int64_t ch = 0; ch < nchl; ch++) {
            int64_t lo = ch * MCHUNK, hi = lo + MCHUNK < m ? lo + MCHUNK : m;
            for (int64_t p = lo; p < hi; p++) {
                int64_t px = p & (Gl - 1), py = p >> l, n = 0;
                double sx = 0, sy = 0;
                for (int dy = 0; dy < 2; dy++)
                    for (int dx = 0; dx < 2; dx++) {
                        int64_t c = (2 * py + dy) * Gc + (2 * px + dx);
                        n += T->cnt[l + 1][c]; sx += T->cx[l + 1][c]; sy += T->cy[l + 1][c];
                    }
                T->cnt[l][p] = n; T->cx[l][p] = sx; T->cy[l][p] = sy;
            }
        }
    }
    // sums -> centers of mass
    for (int l = 0; l <= L; l++) {
        int64_t m = 1LL << (2 * l);
        int64_t nchl = (m + CCHUNK - 1) / CCHUNK;
        #pragma cilk grainsize 1
        cilk_for (int64_t ch = 0; ch < nchl; ch++) {
            int64_t lo = ch * CCHUNK, hi = lo + CCHUNK < m ? lo + CCHUNK : m;
            for (int64_t c = lo; c < hi; c++)
                if (T->cnt[l][c] > 0) { T->cx[l][c] /= T->cnt[l][c]; T->cy[l][c] /= T->cnt[l][c]; }
        }
    }
}

void qt_free(qtree *T) {
    free(T->start); free(T->perm); free(T->sy);
    for (int l = 0; l <= T->L; l++) { free(T->cnt[l]); free(T->cx[l]); free(T->cy[l]); }
}

// ---------------------------------------------------------------- walk
typedef struct { int l; int64_t c; } item_t;

#define WCHUNK 64   // points per task

void repulsion(const qtree *T, double theta, double *Frep, double *Zout) {
    int L = T->L;
    int64_t n = T->n;
    double th2 = theta * theta;
    double r2[QT_MAXL + 1];                       // squared cell diagonal per level
    for (int l = 0; l <= L; l++) r2[l] = 2.0 * T->side * T->side / (double)(1LL << (2 * l));

    int64_t nch = (n + WCHUNK - 1) / WCHUNK;
    double *zpart = calloc(nch, sizeof(double));  // partial Z of every chunk

    // Points are independent (walk in leaf order for locality). The cost per point varies, so chunks
    // are small and the work-stealing scheduler balances them. Each iteration has its own stack.
    #pragma cilk grainsize 1
    cilk_for (int64_t ch = 0; ch < nch; ch++) {
        int64_t lo = ch * WCHUNK, hi = lo + WCHUNK < n ? lo + WCHUNK : n;
        double zsum = 0;
        for (int64_t k = lo; k < hi; k++) {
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
                if (r2[it.l] < th2 * d2) {                       // far enough: one blob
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
                } else {                                         // open the cell
                    int64_t Gl = 1LL << it.l, Gc = 2 * Gl;
                    int64_t px = it.c & (Gl - 1), py = it.c >> it.l;
                    for (int dy2 = 0; dy2 < 2; dy2++)
                        for (int dx2 = 0; dx2 < 2; dx2++)
                            st[sp++] = (item_t){it.l + 1, (2 * py + dy2) * Gc + (2 * px + dx2)};
                }
            }
            int64_t i = T->perm[k];
            Frep[2 * i] = fx; Frep[2 * i + 1] = fy;              // not divided by Z yet
            zsum += z;
        }
        zpart[ch] = zsum;
    }
    double Z = 0;
    for (int64_t ch = 0; ch < nch; ch++) Z += zpart[ch];
    free(zpart);

    #pragma cilk grainsize 8192
    cilk_for (int64_t k = 0; k < 2 * n; k++) Frep[k] /= Z;
    *Zout = Z;
}

// ---------------------------------------------------------------- exact sum
#define DCHUNK 16   // rows per task

void repulsion_direct(const double *Y, int64_t n, double *Frep, double *Zout) {
    int64_t nch = (n + DCHUNK - 1) / DCHUNK;
    double *zpart = calloc(nch, sizeof(double));
    #pragma cilk grainsize 1
    cilk_for (int64_t ch = 0; ch < nch; ch++) {
        int64_t lo = ch * DCHUNK, hi = lo + DCHUNK < n ? lo + DCHUNK : n;
        double zsum = 0;
        for (int64_t i = lo; i < hi; i++) {
            double fx = 0, fy = 0, z = 0;
            for (int64_t j = 0; j < n; j++) {
                if (j == i) continue;
                double dx = Y[2 * i] - Y[2 * j], dy = Y[2 * i + 1] - Y[2 * j + 1];
                double q = 1.0 / (1.0 + dx * dx + dy * dy);
                z += q;
                fx += q * q * dx; fy += q * q * dy;
            }
            Frep[2 * i] = fx; Frep[2 * i + 1] = fy;
            zsum += z;
        }
        zpart[ch] = zsum;
    }
    double Z = 0;
    for (int64_t ch = 0; ch < nch; ch++) Z += zpart[ch];
    free(zpart);
    #pragma cilk grainsize 8192
    cilk_for (int64_t k = 0; k < 2 * n; k++) Frep[k] /= Z;
    *Zout = Z;
}
