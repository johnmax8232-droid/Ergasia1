// Phase 1: from the sparse affinity matrix W to the symmetric sparse P.
// Sequential reference; the two marked loops are the ones you parallelize.
#include "p_matrix.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>

// Entropy of one row for a given beta, exactly as in the README:
// p_k = ratio_k^beta / sum, H = -sum p_k log p_k, with ratio_k = w_k / wmax.
// Leaves the probabilities in p.
static double entropy(const double *ratio, int64_t d, double beta, double *p) {
    double sum = 0;
    for (int64_t k = 0; k < d; k++) { p[k] = pow(ratio[k], beta); sum += p[k]; }
    double H = 0;
    for (int64_t k = 0; k < d; k++) {
        p[k] /= sum;
        if (p[k] > 0) H -= p[k] * log(p[k]);
    }
    return H;
}

// One row: weights w[0..d) -> conditional probabilities p[0..d). Returns beta.
static double row_probs(const double *w, int64_t d, int u, double *p, double *ratio) {
    if (d == 0) return 0.0;
    double wmax = w[0], wmin = w[0];
    for (int64_t k = 1; k < d; k++) {
        if (w[k] > wmax) wmax = w[k];
        if (w[k] < wmin) wmin = w[k];
    }
    if (u >= d || wmin == wmax) {          // uniform row, beta reported as 0
        for (int64_t k = 0; k < d; k++) p[k] = 1.0 / d;
        return 0.0;
    }
    double target = log((double)u);        // here u < d, so min(u, d) = u
    for (int64_t k = 0; k < d; k++) ratio[k] = w[k] / wmax;   // in (0, 1], pow cannot overflow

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
    entropy(ratio, d, beta, p);            // make p match the final beta
    return beta;
}

void compute_P(const csr_t *W, int u, double *beta, double *Pval) {
    int64_t n = W->n, nnz = W->rowptr[n];
    int64_t maxdeg = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t d = W->rowptr[i + 1] - W->rowptr[i];
        if (d > maxdeg) maxdeg = d;
    }
    double *cond = malloc(nnz * sizeof(double));                  // p_{j|i}

    // LOOP 1: rows are independent. Cost ~ degree * iterations -> dynamic scheduling.
    // Each thread has its own scratch buffer.
    #pragma omp parallel
    {
        double *ratio = malloc((maxdeg ? maxdeg : 1) * sizeof(double));
        #pragma omp for schedule(dynamic, 256)
        for (int64_t i = 0; i < n; i++) {
            int64_t s = W->rowptr[i], d = W->rowptr[i + 1] - s;
            beta[i] = row_probs(W->val + s, d, u, cond + s, ratio);
        }
        free(ratio);
    }

    // LOOP 2: p_ij = (p_{j|i} + p_{i|j}) / 2n. Find entry (j,i) by binary search in row j.
    // Reads cond, writes only Pval[e]: no races.
    #pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < n; i++) {
        for (int64_t e = W->rowptr[i]; e < W->rowptr[i + 1]; e++) {
            int64_t j = W->col[e], a = W->rowptr[j], b = W->rowptr[j + 1] - 1;
            while (a < b) {
                int64_t m = (a + b) / 2;
                if (W->col[m] < i) a = m + 1; else b = m;
            }
            assert(W->col[a] == i);        // symmetric W => (j,i) exists
            Pval[e] = (cond[e] + cond[a]) / (2.0 * n);
        }
    }
    free(cond);
}
