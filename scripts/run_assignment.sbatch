#!/bin/bash
#SBATCH --job-name=crossfeed_assignment
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=140G
#SBATCH --time=06:00:00
#SBATCH --output=.cache/slurm/%x-%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
run_name="${1:-baseline}"
env_dir=".envs/crossfeed"
python="$env_dir/bin/python"

if [[ ! -f assignment/experiment.toml ]]; then
    echo "Submit this script from the special_project directory." >&2
    exit 1
fi
if [[ ! -x "$python" ]]; then
    echo "Create the assignment environment first with bash scripts/setup_env.sh." >&2
    exit 1
fi

export PATH="$env_dir/bin:$PATH"
export CONDA_PREFIX="$env_dir"
export LD_LIBRARY_PATH="$env_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

printf 'Run %s | job %s | partition %s\n' "$run_name" \
    "${SLURM_JOB_ID:-local}" "${SLURM_JOB_PARTITION:-unknown}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$python" -m assignment prepare --name "$run_name"
"$python" -m assignment train --name "$run_name"
"$python" -m assignment evaluate --name "$run_name"
