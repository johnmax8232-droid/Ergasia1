// Phase 1 only: from the sparse affinity matrix W to the symmetric sparse P.
// Sequential reference; the two marked loops are the ones you parallelize.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

typedef struct {
    int n;
    int *rowptr;   // n+1
    int *col;      // nnz, sorted inside each row
    double *val;   // nnz
} csr_t;

// Entropy of one row for a given beta, exactly as in the README:
// p_k = ratio_k^beta / sum, H = -sum p_k log p_k, with ratio_k = w_k / wmax.
// Leaves the probabilities in p.
static double entropy(const double *ratio, int d, double beta, double *p) {
    double sum = 0;
    for (int k = 0; k < d; k++) { p[k] = pow(ratio[k], beta); sum += p[k]; }
    double H = 0;
    for (int k = 0; k < d; k++) {
        p[k] /= sum;
        if (p[k] > 0) H -= p[k] * log(p[k]);
    }
    return H;
}

// One row: weights w[0..d) -> conditional probabilities p[0..d). Returns beta.
static double row_probs(const double *w, int d, int u, double *p, double *ratio) {
    if (d == 0) return 0.0;
    double wmax = w[0], wmin = w[0];
    for (int k = 1; k < d; k++) {
        if (w[k] > wmax) wmax = w[k];
        if (w[k] < wmin) wmin = w[k];
    }
    if (u >= d || wmin == wmax) {          // uniform row, beta reported as 0
        for (int k = 0; k < d; k++) p[k] = 1.0 / d;
        return 0.0;
    }
    double target = log((double)u);        // here u < d, so min(u, d) = u
    for (int k = 0; k < d; k++) ratio[k] = w[k] / wmax;   // in (0, 1], so pow cannot overflow

    // H(0) = log d > target and H decreases with beta: bracket, then bisect.
    double lo = 0.0, hi = 1.0;
    while (entropy(ratio, d, hi, p) > target && hi < 1e7) { lo = hi; hi *= 2; }

    double beta = 0.5 * (lo + hi);
    for (int it = 0; it < 100; it++) {
        beta = 0.5 * (lo + hi);
        double H = entropy(ratio, d, beta, p);
        if (fabs(H - target) < 1e-5) break;
        if (H > target) lo = beta; else hi = beta;   // too flat -> sharpen
    }
    entropy(ratio, d, beta, p);               // make p match the final beta
    return beta;
}

// Pval has the pattern of W. beta[n] is filled for checking against the reference.
void compute_P(const csr_t *W, int u, double *beta, double *Pval) {
    int n = W->n, nnz = W->rowptr[n];
    int maxdeg = 0;
    for (int i = 0; i < n; i++) {
        int d = W->rowptr[i + 1] - W->rowptr[i];
        if (d > maxdeg) maxdeg = d;
    }
    double *cond = malloc(nnz * sizeof(double));   // p_{j|i}
    double *ratio = malloc((maxdeg ? maxdeg : 1) * sizeof(double));  // per-thread scratch when parallel

    // LOOP 1: rows are independent. Cost ~ degree * iterations -> dynamic scheduling.
    for (int i = 0; i < n; i++) {
        int s = W->rowptr[i], d = W->rowptr[i + 1] - s;
        beta[i] = row_probs(W->val + s, d, u, cond + s, ratio);
    }

    // LOOP 2: p_ij = (p_{j|i} + p_{i|j}) / 2n. Find entry (j,i) by binary search in row j.
    for (int i = 0; i < n; i++) {
        for (int e = W->rowptr[i]; e < W->rowptr[i + 1]; e++) {
            int j = W->col[e], a = W->rowptr[j], b = W->rowptr[j + 1] - 1;
            while (a < b) {
                int m = (a + b) / 2;
                if (W->col[m] < i) a = m + 1; else b = m;
            }
            Pval[e] = (cond[e] + cond[a]) / (2.0 * n);   // symmetric W => (j,i) exists
        }
    }
    free(cond); free(ratio);
}

int main(void) {
    double Wd[6][6] = {
        {0, 1, 2, 3, 4, 5}, {1, 0, 4, 5, 6, 7}, {2, 4, 0, 6, 7, 8},
        {3, 5, 6, 0, 8, 9}, {4, 6, 7, 8, 0, 10}, {5, 7, 8, 9, 10, 0}};
    int n = 6, nnz = 0;
    csr_t W = {n, malloc((n + 1) * sizeof(int)), malloc(36 * sizeof(int)), malloc(36 * sizeof(double))};
    W.rowptr[0] = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            if (Wd[i][j] != 0) { W.col[nnz] = j; W.val[nnz++] = Wd[i][j]; }
        W.rowptr[i + 1] = nnz;
    }
    double beta[6], *P = malloc(nnz * sizeof(double));
    compute_P(&W, 2, beta, P);

    double sum = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0, e = W.rowptr[i]; j < n; j++)
            printf("%f ", (e < W.rowptr[i + 1] && W.col[e] == j) ? P[e++] : 0.0);
        printf("\n");
    }
    for (int e = 0; e < nnz; e++) sum += P[e];
    printf("\nsum(P) = %f\n", sum);
    return 0;
}