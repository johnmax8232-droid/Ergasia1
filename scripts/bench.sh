#!/usr/bin/env bash
# Benchmark all four versions on all graphs and write results/timings.csv.
# Run from the repository root:   bash scripts/bench.sh [reps]        (default 5 repetitions)
# Optional overrides:  THREADS="1 2 4 8 12"   GRAPHS="k49_norm_10NN:6 com-Amazon:8 coPapersDBLP:8"   OUT=results/other.csv
# (graph:L pairs). Needs the binaries built as in the README of this repository:
#   seq/main_seq  omp/main_omp  pthreads/main_pt  cilk/main_cilk  and omp/cmpbin.c
# Order of the loops: repetition > version > threads, so slow drifts of the machine (temperature,
# background load) hit all configurations alike. Every configuration is checked against the
# sequential result in its first repetition (column "agree").
set -u
REPS=${1:-5}
THREADS=${THREADS:-"1 2 4 8 12"}
GRAPHS=${GRAPHS:-"k49_norm_10NN:6 com-Amazon:8 coPapersDBLP:8"}
OUT=${OUT:-results/timings.csv}
mkdir -p results
gcc -O2 -o results/cmpbin omp/cmpbin.c -lm || exit 1
echo "graph,n,nnz,L,version,threads,rep,P,attraction,build,masses,walk,gradient,total,agree" > "$OUT"

# one run: version threads graph L rep ; appends one CSV line
run() {
  local ver=$1 p=$2 g=$3 L=$4 rep=$5 cmd envs
  case $ver in
    seq)      cmd=./seq/main_seq;       envs="X=1" ;;
    omp)      cmd=./omp/main_omp;       envs="OMP_NUM_THREADS=$p" ;;
    pthreads) cmd=./pthreads/main_pt;   envs="PT_NUM_THREADS=$p" ;;
    cilk)     cmd=./cilk/main_cilk;     envs="CILK_NWORKERS=$p" ;;
  esac
  local txt
  txt=$(env "$envs" "$cmd" "data/$g" "$L" 2>&1) || { echo "FAILED: $ver p=$p $g" >&2; return; }
  local n nnz times agree="-"
  n=$(echo "$txt" | sed -n 's/.*: n = \([0-9]*\), nnz = \([0-9]*\).*/\1/p' | head -1)
  nnz=$(echo "$txt" | sed -n 's/.*: n = \([0-9]*\), nnz = \([0-9]*\).*/\2/p' | head -1)
  times=$(echo "$txt" | awk '/^P: /{print $2","$4","$6","$8","$10","$12","$14}')
  if [ "$rep" = 1 ]; then
    if results/cmpbin "results/$g-sequential.bin" "results/$g-seq.bin" > /dev/null 2>&1; then agree=AGREE; else agree=DIFFER; fi
  fi
  echo "$g,$n,$nnz,$L,$ver,$p,$rep,$times,$agree" >> "$OUT"
  echo "$g $ver p=$p rep=$rep: $(echo "$times" | awk -F, '{print "total " $7 " s"}') $agree"
}

# sequential reference result of every graph (also kept in the repository)
for gl in $GRAPHS; do
  g=${gl%%:*}; L=${gl##*:}
  ./seq/main_seq "data/$g" "$L" > /dev/null || exit 1
  mv "results/$g-seq.bin" "results/$g-sequential.bin"
done

for rep in $(seq 1 "$REPS"); do
  for gl in $GRAPHS; do
    g=${gl%%:*}; L=${gl##*:}
    run seq 1 "$g" "$L" "$rep"
    for ver in omp pthreads cilk; do
      for p in $THREADS; do run "$ver" "$p" "$g" "$L" "$rep"; done
    done
  done
done
echo "done: $OUT"
