#ifndef BH_H
#define BH_H
#include <stdint.h>

#define QT_MAXL 12   // 4^12 = 16.7M leaf cells at most

// Fixed-depth quadtree: level l is a dense (2^l x 2^l) array, cell (cx,cy) is at index cy*2^l + cx.
typedef struct {
    int L;                       // depth: leaves form a 2^L x 2^L grid
    int64_t n;
    double x0, y0, side;         // bounding square [x0, x0+side] x [y0, y0+side]
    int64_t *start;              // 4^L + 1: leaf c holds sorted points start[c] .. start[c+1]-1
    int64_t *perm;               // n: sorted position -> original point index
    double *sy;                  // 2 x n: coordinates in sorted order (leaf by leaf)
    int64_t *cnt[QT_MAXL + 1];   // points per cell, per level
    double *cx[QT_MAXL + 1];     // center of mass x (sum of x before qt_masses finishes)
    double *cy[QT_MAXL + 1];     // center of mass y
} qtree;

// Phase "tree construction": bounding square + counting sort of the points by leaf.
int  qt_build(qtree *T, const double *Y, int64_t n, int L);
// Phase "centers of mass": counts and centers of mass of every cell, bottom-up.
void qt_masses(qtree *T);
void qt_free(qtree *T);

// Phase "walk": F_rep (normalized, already divided by Z) and Z, opening angle theta.
// Y order is the original one: Frep[2*i], Frep[2*i+1] belong to point i.
void repulsion(const qtree *T, double theta, double *Frep, double *Z);

// Exact O(n^2) sum, for checking.
void repulsion_direct(const double *Y, int64_t n, double *Frep, double *Z);

#endif
