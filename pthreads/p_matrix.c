// Phase 1 (Pthreads): from the sparse affinity matrix W to the symmetric sparse P.
#include "p_matrix.h"
#include "pt.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>

// Entropy of one row for a given beta, exactly as in the README:
// p_k = ratio_k^beta / sum, H = -sum p_k log p_k, with ratio_k = w_k / wmax.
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

    double lo = 0.0, hi = 1.0;
    while (entropy(ratio, d, hi, p) > target && hi < 1e7) { lo = hi; hi *= 2; }

    double beta = 0.5 * (lo + hi);
    for (int it = 0; it < 100; it++) {
        beta = 0.5 * (lo + hi);
        double H = entropy(ratio, d, beta, p);
        if (fabs(H - target) < 1e-5) break;
        if (H > target) lo = beta; else hi = beta;
    }
    entropy(ratio, d, beta, p);            // make p match the final beta
    return beta;
}

typedef struct {
    const csr_t *W;
    int u;
    double *beta, *cond, *Pval;
    double **scratch;                      // one buffer per thread
} ctx_t;

// LOOP 1: rows are independent. Each thread uses its own scratch buffer.
static void rows_body(int tid, int64_t lo, int64_t hi, void *a) {
    ctx_t *c = a;
    for (int64_t i = lo; i < hi; i++) {
        int64_t s = c->W->rowptr[i], d = c->W->rowptr[i + 1] - s;
        c->beta[i] = row_probs(c->W->val + s, d, c->u, c->cond + s, c->scratch[tid]);
    }
}

// LOOP 2: p_ij = (p_{j|i} + p_{i|j}) / 2n. Reads cond, writes only Pval[e]: no races.
static void sym_body(int tid, int64_t lo, int64_t hi, void *a) {
    (void)tid;
    ctx_t *c = a;
    const csr_t *W = c->W;
    double n = (double)W->n;
    for (int64_t i = lo; i < hi; i++)
        for (int64_t e = W->rowptr[i]; e < W->rowptr[i + 1]; e++) {
            int64_t j = W->col[e], x = W->rowptr[j], y = W->rowptr[j + 1] - 1;
            while (x < y) {                // binary search for column i in row j
                int64_t m = (x + y) / 2;
                if (W->col[m] < i) x = m + 1; else y = m;
            }
            assert(W->col[x] == i);        // symmetric W => (j,i) exists
            c->Pval[e] = (c->cond[e] + c->cond[x]) / (2.0 * n);
        }
}

void compute_P(const csr_t *W, int u, double *beta, double *Pval) {
    int64_t n = W->n, nnz = W->rowptr[n];
    int64_t maxdeg = 0;
    for (int64_t i = 0; i < n; i++) {
        int64_t d = W->rowptr[i + 1] - W->rowptr[i];
        if (d > maxdeg) maxdeg = d;
    }
    int nt = pt_nthreads();
    ctx_t c = {W, u, beta, malloc(nnz * sizeof(double)), Pval, malloc(nt * sizeof(double *))};
    for (int t = 0; t < nt; t++) c.scratch[t] = malloc((maxdeg ? maxdeg : 1) * sizeof(double));

    pt_parallel_for(n, 256, rows_body, &c);   // dynamic: row cost ~ degree * iterations
    pt_parallel_for(n, 256, sym_body, &c);

    for (int t = 0; t < nt; t++) free(c.scratch[t]);
    free(c.scratch);
    free(c.cond);
}
