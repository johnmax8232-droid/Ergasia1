#ifndef PT_H
#define PT_H
#include <stdint.h>

#define PT_MAXT 256

// Number of threads: environment variable PT_NUM_THREADS, else all online hardware threads.
int pt_nthreads(void);

// Parallel for over [0, n) with dynamic scheduling: the iterations are cut into chunks of `chunk`
// and every thread takes the next chunk from a shared atomic counter until none is left.
// body(tid, lo, hi, arg) handles iterations lo .. hi-1; tid is in [0, pt_nthreads()).
// The calling thread works as tid 0. If there is only one chunk, nothing is spawned.
typedef void (*pt_body)(int tid, int64_t lo, int64_t hi, void *arg);
void pt_parallel_for(int64_t n, int64_t chunk, pt_body body, void *arg);

#endif
