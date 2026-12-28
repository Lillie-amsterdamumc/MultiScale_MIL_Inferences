#!/usr/bin/env bash
#SBATCH --job-name=robin
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=robin_%j.out
#SBATCH --error=robin_%j.err

set -eo pipefail
project_dir="${ROBIN_PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ ! -f "$project_dir/run_robin.sh" ]]; then
    echo "Submit from the Robin folder or set ROBIN_PROJECT to its absolute path." >&2
    exit 2
fi
exec bash "$project_dir/run_robin.sh" "$@"
