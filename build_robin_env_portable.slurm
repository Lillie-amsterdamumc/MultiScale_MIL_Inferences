#!/usr/bin/env bash
#SBATCH --job-name=robin_env
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=robin_env_%j.out
#SBATCH --error=robin_env_%j.err

set -eo pipefail
project_dir="${ROBIN_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ ! -f "$project_dir/install.sh" ]]; then
    echo "Submit from the Robin repository root or set ROBIN_PROJECT to its absolute path." >&2
    exit 1
fi
exec bash "$project_dir/install.sh"
