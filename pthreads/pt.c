#include "pt.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int pt_nthreads(void) {
    static int nt = 0;
    if (nt == 0) {
        const char *e = getenv("PT_NUM_THREADS");
        nt = e ? atoi(e) : 0;
        if (nt <= 0) nt = (int)sysconf(_SC_NPROCESSORS_ONLN);
        if (nt > PT_MAXT) nt = PT_MAXT;
        if (nt < 1) nt = 1;
        printf("Pthreads threads: %d\n", nt);
    }
    return nt;
}

typedef struct {
    int tid;
    int64_t n, chunk;
    _Atomic int64_t *next;
    pt_body body;
    void *arg;
} worker_t;

static void *worker(void *p) {
    worker_t *w = p;
    for (;;) {
        int64_t lo = atomic_fetch_add(w->next, w->chunk);   // take the next chunk
        if (lo >= w->n) break;
        int64_t hi = lo + w->chunk;
        if (hi > w->n) hi = w->n;
        w->body(w->tid, lo, hi, w->arg);
    }
    return NULL;
}

void pt_parallel_for(int64_t n, int64_t chunk, pt_body body, void *arg) {
    if (n <= 0) return;
    if (chunk < 1) chunk = 1;
    int nt = pt_nthreads();
    int64_t nchunks = (n + chunk - 1) / chunk;
    if (nt > nchunks) nt = (int)nchunks;     // never more threads than chunks
    if (nt <= 1) { body(0, 0, n, arg); return; }

    _Atomic int64_t next = 0;
    worker_t w[PT_MAXT];
    pthread_t th[PT_MAXT];
    for (int t = 0; t < nt; t++) w[t] = (worker_t){t, n, chunk, &next, body, arg};
    for (int t = 1; t < nt; t++) pthread_create(&th[t], NULL, worker, &w[t]);
    worker(&w[0]);                            // the calling thread is worker 0
    for (int t = 1; t < nt; t++) pthread_join(th[t], NULL);
}
