#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_name="${1:-baseline}"
if (( $# > 1 )) || [[ ! "$run_name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]]; then
    echo 'Usage: bash scripts/submit_assignment.sh [run-name]' >&2
    exit 2
fi

if [[ ! -f .env.slurm ]]; then
    echo 'Copy slurm.env.example to .env.slurm and fill in your Slurm settings.' >&2
    exit 1
fi
source ./.env.slurm

options=()
[[ -z "${account:-}" ]] || options+=(--account="$account")
[[ -z "${partition:-}" ]] || options+=(--partition="$partition")
[[ -z "${gres:-}" ]] || options+=(--gres="$gres")
[[ -z "${cpus_per_task:-}" ]] || options+=(--cpus-per-task="$cpus_per_task")
[[ -z "${mem:-}" ]] || options+=(--mem="$mem")
[[ -z "${time_limit:-}" ]] || options+=(--time="$time_limit")

mkdir -p .cache/slurm
exec sbatch "${options[@]}" scripts/run_assignment.sbatch "$run_name"
