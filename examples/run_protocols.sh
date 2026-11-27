#!/usr/bin/env bash
# Example auto_cure_hpc commands to generate the four curing protocols
# (2.8/2.8, 3.1/2.8, 3.1/3.1, 2.8/3.1) across five uncured precursors (P1-P5).
#
# Place each uncured precursor as <work_dir>/data/data.0 before running.
# Remove --dry-run (add --submit) once the generated decks and batch scripts are verified.

set -euo pipefail

PROTOCOLS=(
  "2p8_2p8 2.8 2.8"
  "3p1_2p8 3.1 2.8"
  "3p1_3p1 3.1 3.1"
  "2p8_3p1 2.8 3.1"
)

for entry in "${PROTOCOLS[@]}"; do
  read -r label r1 r2 <<< "$entry"
  for p in P1 P2 P3 P4 P5; do
    auto-cure run \
      --cycles 25 \
      --tag "${label}_${p}" \
      --r-primary "$r1" \
      --r-secondary "$r2" \
      --target-reactions 200 \
      --max-steps 2000000 \
      --target-cure 0.90 \
      --anneal-threshold 10800 \
      --scheduler slurm \
      --nodes 1 \
      --ntasks-per-node 72 \
      --walltime 23:00:00 \
      --work-dir "./runs/${label}/${p}"
  done
done
