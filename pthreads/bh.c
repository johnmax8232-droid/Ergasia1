// Phase 3 (Pthreads): fixed-depth quadtree and Barnes-Hut walk for the repulsion F_rep and the normalization Z.
#include "bh.h"
#include "pt.h"
#include <math.h>
#include <stdlib.h>

// Per-thread partial results, padded to a cache line so that threads do not share one.
typedef struct { double a, b, c, d; double pad[4]; } part4_t;
typedef struct { double z; double pad[7]; } partz_t;

// ---------------------------------------------------------------- build
typedef struct {
    const double *Y;
    int64_t G;
    double x0, y0, inv;
    int32_t *lid;
    part4_t *bb;                     // per-thread min x, min y, max x, max y
} build_t;

static void bbox_body(int tid, int64_t lo, int64_t hi, void *a) {
    build_t *b = a;
    part4_t *p = &b->bb[tid];
    for (int64_t i = lo; i < hi; i++) {
        double x = b->Y[2 * i], y = b->Y[2 * i + 1];
        if (x < p->a) p->a = x;
        if (y < p->b) p->b = y;
        if (x > p->c) p->c = x;
        if (y > p->d) p->d = y;
    }
}

static void lid_body(int tid, int64_t lo, int64_t hi, void *a) {
    (void)tid;
    build_t *b = a;
    for (int64_t i = lo; i < hi; i++) {
        int64_t gx = (int64_t)((b->Y[2 * i] - b->x0) * b->inv);
        int64_t gy = (int64_t)((b->Y[2 * i + 1] - b->y0) * b->inv);
        if (gx >= b->G) gx = b->G - 1;
        if (gy >= b->G) gy = b->G - 1;
        b->lid[i] = (int32_t)(gy * b->G + gx);
    }
}

int qt_build(qtree *T, const double *Y, int64_t n, int L) {
    if (L < 1 || L > QT_MAXL) return 1;
    T->L = L; T->n = n;
    int64_t G = 1LL << L, cells = G * G;
    int nt = pt_nthreads();

    // bounding square: every thread keeps its own min/max, then they are combined
    part4_t *bb = malloc(nt * sizeof(part4_t));
    for (int t = 0; t < nt; t++) bb[t] = (part4_t){Y[0], Y[1], Y[0], Y[1], {0}};
    build_t b = {Y, G, 0, 0, 0, NULL, bb};
    pt_parallel_for(n, 8192, bbox_body, &b);
    double minx = bb[0].a, miny = bb[0].b, maxx = bb[0].c, maxy = bb[0].d;
    for (int t = 1; t < nt; t++) {
        if (bb[t].a < minx) minx = bb[t].a;
        if (bb[t].b < miny) miny = bb[t].b;
        if (bb[t].c > maxx) maxx = bb[t].c;
        if (bb[t].d > maxy) maxy = bb[t].d;
    }
    free(bb);
    T->x0 = minx; T->y0 = miny;
    T->side = fmax(maxx - minx, maxy - miny);
    if (T->side <= 0) T->side = 1.0;

    T->start = calloc(cells + 1, sizeof(int64_t));
    T->perm = malloc(n * sizeof(int64_t));
    T->sy = malloc(2 * n * sizeof(double));
    int32_t *lid = malloc(n * sizeof(int32_t));
    b.x0 = T->x0; b.y0 = T->y0; b.inv = G / T->side; b.lid = lid; b.bb = NULL;
    pt_parallel_for(n, 8192, lid_body, &b);        // leaf of every point, in parallel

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
typedef struct { qtree *T; int l; } mass_t;

static void leaf_body(int tid, int64_t lo, int64_t hi, void *a) {
    (void)tid;
    qtree *T = ((mass_t *)a)->T;
    int L = T->L;
    for (int64_t c = lo; c < hi; c++) {
        double sx = 0, sy = 0;
        for (int64_t s = T->start[c]; s < T->start[c + 1]; s++) { sx += T->sy[2 * s]; sy += T->sy[2 * s + 1]; }
        T->cnt[L][c] = T->start[c + 1] - T->start[c];
        T->cx[L][c] = sx; T->cy[L][c] = sy;
    }
}

static void parent_body(int tid, int64_t lo, int64_t hi, void *a) {
    (void)tid;
    mass_t *m = a;
    qtree *T = m->T;
    int l = m->l;
    int64_t Gl = 1LL << l, Gc = 2 * Gl;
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

static void com_body(int tid, int64_t lo, int64_t hi, void *a) {
    (void)tid;
    mass_t *m = a;
    qtree *T = m->T;
    int l = m->l;
    for (int64_t c = lo; c < hi; c++)
        if (T->cnt[l][c] > 0) { T->cx[l][c] /= T->cnt[l][c]; T->cy[l][c] /= T->cnt[l][c]; }
}

void qt_masses(qtree *T) {
    int L = T->L;
    int64_t cells = 1LL << (2 * L);
    mass_t m = {T, L};
    pt_parallel_for(cells, 1024, leaf_body, &m);               // leaves are independent
    for (int l = L - 1; l >= 0; l--) {                          // level by level, bottom-up
        m.l = l;
        pt_parallel_for(1LL << (2 * l), 1024, parent_body, &m); // small levels run on one thread
    }
    for (int l = 0; l <= L; l++) {                              // sums -> centers of mass
        m.l = l;
        pt_parallel_for(1LL << (2 * l), 4096, com_body, &m);
    }
}

void qt_free(qtree *T) {
    free(T->start); free(T->perm); free(T->sy);
    for (int l = 0; l <= T->L; l++) { free(T->cnt[l]); free(T->cx[l]); free(T->cy[l]); }
}

// ---------------------------------------------------------------- walk
typedef struct { int l; int64_t c; } item_t;

typedef struct {
    const qtree *T;
    double th2;
    double r2[QT_MAXL + 1];          // squared cell diagonal per level
    double *Frep;
    partz_t *zp;                     // per-thread partial Z
} walk_t;

static void walk_body(int tid, int64_t lo, int64_t hi, void *a) {
    walk_t *w = a;
    const qtree *T = w->T;
    int L = T->L;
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
            if (w->r2[it.l] < w->th2 * d2) {                 // far enough: one blob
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
        w->Frep[2 * i] = fx; w->Frep[2 * i + 1] = fy;        // not divided by Z yet
        zsum += z;
    }
    w->zp[tid].z += zsum;
}

typedef struct { double *F; double Z; int64_t n; } norm_t;

static void norm_body(int tid, int64_t lo, int64_t hi, void *a) {
    (void)tid;
    norm_t *c = a;
    for (int64_t k = lo; k < hi; k++) c->F[k] /= c->Z;
}

void repulsion(const qtree *T, double theta, double *Frep, double *Zout) {
    int L = T->L;
    int64_t n = T->n;
    int nt = pt_nthreads();
    walk_t w;
    w.T = T; w.th2 = theta * theta; w.Frep = Frep;
    for (int l = 0; l <= L; l++) w.r2[l] = 2.0 * T->side * T->side / (double)(1LL << (2 * l));
    w.zp = calloc(nt, sizeof(partz_t));

    // Points are independent (walk in leaf order for locality). Cost per point varies -> dynamic chunks.
    pt_parallel_for(n, 64, walk_body, &w);

    double Z = 0;
    for (int t = 0; t < nt; t++) Z += w.zp[t].z;
    free(w.zp);
    norm_t c = {Frep, Z, n};
    pt_parallel_for(2 * n, 8192, norm_body, &c);
    *Zout = Z;
}

// ---------------------------------------------------------------- exact sum
typedef struct { const double *Y; int64_t n; double *F; partz_t *zp; } direct_t;

static void direct_body(int tid, int64_t lo, int64_t hi, void *a) {
    direct_t *d = a;
    const double *Y = d->Y;
    double zsum = 0;
    for (int64_t i = lo; i < hi; i++) {
        double fx = 0, fy = 0, z = 0;
        for (int64_t j = 0; j < d->n; j++) {
            if (j == i) continue;
            double dx = Y[2 * i] - Y[2 * j], dy = Y[2 * i + 1] - Y[2 * j + 1];
            double q = 1.0 / (1.0 + dx * dx + dy * dy);
            z += q;
            fx += q * q * dx; fy += q * q * dy;
        }
        d->F[2 * i] = fx; d->F[2 * i + 1] = fy;
        zsum += z;
    }
    d->zp[tid].z += zsum;
}

void repulsion_direct(const double *Y, int64_t n, double *Frep, double *Zout) {
    int nt = pt_nthreads();
    direct_t d = {Y, n, Frep, calloc(nt, sizeof(partz_t))};
    pt_parallel_for(n, 16, direct_body, &d);
    double Z = 0;
    for (int t = 0; t < nt; t++) Z += d.zp[t].z;
    free(d.zp);
    norm_t c = {Frep, Z, n};
    pt_parallel_for(2 * n, 8192, norm_body, &c);
    *Zout = Z;
}
