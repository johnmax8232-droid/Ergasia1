#ifndef ATTRACTION_H
#define ATTRACTION_H
#include "p_matrix.h"

// F_attr[i] = sum_{j : (i,j) in E} p_ij / (1 + |y_i - y_j|^2) * (y_i - y_j)
// Y and F are 2 x n, point i is (Y[2*i], Y[2*i+1]). Pval has the pattern of W.
void attraction(const csr_t *W, const double *Pval, const double *Y, double *F);

#endif
