#!/usr/bin/env bash
# Choice of the tree depth L: run one version for a range of L on every graph.
# Usage (repository root):  bash scripts/sweep_L.sh [reps]
# Optional: BIN=./omp/main_omp  ENVS="OMP_NUM_THREADS=12"  LS="4 5 6 7 8 9 10"
#           GRAPHS="k49_norm_10NN com-Amazon coPapersDBLP"
# Writes results/L_sweep.csv (one row per run) and prints the median per (graph, L).
set -u
REPS=${1:-3}
BIN=${BIN:-./omp/main_omp}
ENVS=${ENVS:-OMP_NUM_THREADS=12}
LS=${LS:-"4 5 6 7 8 9 10"}
GRAPHS=${GRAPHS:-"k49_norm_10NN com-Amazon coPapersDBLP"}
OUT=results/L_sweep.csv
mkdir -p results
echo "graph,L,rep,build,masses,walk,tree_total,frep_err,z_err" > "$OUT"
for rep in $(seq 1 "$REPS"); do
  for g in $GRAPHS; do
    for L in $LS; do
      txt=$(env "$ENVS" "$BIN" "data/$g" "$L" 2>&1) || { echo "FAILED $g L=$L" >&2; continue; }
      row=$(echo "$txt" | awk -v g="$g" -v L="$L" -v rep="$rep" '
        /^P: /      { b=$6; m=$8; w=$10 }
        /^Frep: /   { fe=$5 }
        /^Z = /     { ze=$NF }
        END         { printf "%s,%s,%s,%s,%s,%s,%.6f,%s,%s\n", g, L, rep, b, m, w, b+m+w, fe, ze }')
      echo "$row" >> "$OUT"
      echo "$row"
    done
  done
done
python3 - <<'PY'
import csv
from collections import defaultdict
import statistics as st
d = defaultdict(list)
for r in csv.DictReader(open("results/L_sweep.csv")):
    d[(r["graph"], int(r["L"]))].append(r)
print("\nmedians over repetitions (tree_total = build + masses + walk, seconds):")
print(f"{'graph':16s} {'L':>3s} {'build':>9s} {'masses':>9s} {'walk':>9s} {'tree_total':>10s} {'Frep err':>10s} {'Z err':>10s}")
best = {}
for (g, L), rs in sorted(d.items()):
    f = lambda k: st.median(float(r[k]) for r in rs)
    t = f("tree_total")
    print(f"{g:16s} {L:3d} {f('build'):9.5f} {f('masses'):9.5f} {f('walk'):9.5f} {t:10.5f} {f('frep_err'):10.3g} {f('z_err'):10.3g}")
    if g not in best or t < best[g][1]:
        best[g] = (L, t)
print("\nfastest L per graph:", {g: v[0] for g, v in best.items()})
PY
