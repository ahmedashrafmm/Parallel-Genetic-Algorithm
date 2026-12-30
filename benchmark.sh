#!/usr/bin/env bash
# Builds both programs, runs every setup several times and prints a table of median times.
# Usage: ./benchmark.sh [rounds]      (needs g++ and an MPI installation)
set -euo pipefail
cd "$(dirname "$0")"
rounds=${1:-3}
setups="1x1 1x2 1x4 1x8 2x4 4x2 8x1"   # islands x threads

mkdir -p build
g++ -O2 -std=c++17 sequential.cpp -o build/sequential
mpicxx -O2 -std=c++17 -fopenmp hybrid_mpi_openmp.cpp -o build/hybrid
results=$(mktemp); trap 'rm -f "$results"' EXIT

record() { awk -v s="$1" '/^Final Best Distance/{d=$4} /^Execution Time/{t=$3} /^Valid Route: NO/{bad=1} END{ if (bad || !t) exit 1; print s, t, d }' >> "$results"; }
for ((r = 1; r <= rounds; r++)); do      # one round of everything at a time, so a busy moment affects all setups
    echo "round $r of $rounds" >&2
    ./build/sequential | record sequential
    for s in $setups; do OMP_NUM_THREADS=${s#*x} mpiexec -n "${s%x*}" ./build/hybrid | record "$s"; done
done

median() { awk -v s="$1" '$1==s{print $2}' "$results" | sort -n | awk '{a[NR]=$1} END{print NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2}'; }
base=$(median sequential)
echo "| Islands x threads | Workers | Time (s) | Speedup | Efficiency | Best distance |"
echo "|---|---|---|---|---|---|"
printf '| Sequential | 1 | %.2f | 1.0x | 100%% | %s |\n' "$base" "$(awk '$1=="sequential"{print int($3+.5); exit}' "$results")"
for s in $setups; do
    n=$(( ${s%x*} * ${s#*x} ))
    awk -v s="$s" -v n="$n" -v b="$base" -v t="$(median "$s")" -v d="$(awk -v s="$s" '$1==s{print int($3+.5); exit}' "$results")" \
        'BEGIN{sub("x"," x ",s); printf "| %s | %d | %.2f | %.1fx | %.0f%% | %s |\n", s, n, t, b/t, 100*b/t/n, d}'
done
