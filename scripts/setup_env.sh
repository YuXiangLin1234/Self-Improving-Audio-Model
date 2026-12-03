#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV="$ROOT/.envs/crossfeed"

if ! command -v conda >/dev/null 2>&1; then
  echo "Conda is missing. On a cluster with Miniconda, run 'module load miniconda3' first." >&2
  exit 1
fi
source "$ROOT/config.sh"

export CONDA_REGISTER_ENVS=false
if [[ ! -x "$ENV/bin/python" || ! -x "$ENV/bin/ffmpeg" || ! -x "$ENV/bin/sox" ]]; then
  conda create -y --override-channels -p "$ENV" -c conda-forge python=3.13 pip ffmpeg=7 sox
fi
export PYTHONUSERBASE="$ENV"
mkdir -p "$ROOT/.cache/wheels"
"$ENV/bin/python" -m pip install --only-binary vllm --find-links "$ROOT/.cache/wheels" \
  -r "$ROOT/requirements.txt"

PLUGINS="$(mktemp -d)"
trap 'rm -rf "$PLUGINS"' EXIT
"$ENV/bin/hf" download nvidia/Nemotron-Labs-Audex-2B --revision 77b7e1a4de899769f22c1bc074db666601c28907 \
  --include "nemotron_dense_vllm_plugin/*" "inference_scripts_vllm/audioqa_scripts/*" --local-dir "$PLUGINS"
"$ENV/bin/python" -m pip install --no-deps -r "$ROOT/requirements-nodeps.txt" \
  "$PLUGINS/nemotron_dense_vllm_plugin" "$PLUGINS/inference_scripts_vllm/audioqa_scripts"
echo "From the assignment directory, run: conda activate ./.envs/crossfeed"
