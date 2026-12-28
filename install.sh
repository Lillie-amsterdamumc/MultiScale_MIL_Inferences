#!/usr/bin/env bash
set -eo pipefail

PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
echo "Project folder: $PROJECT"

ENV_PREFIX="${ENV_PREFIX:-$PROJECT/env}"
mkdir -p "$PROJECT/build_records"
BUILD_ROOT="${BUILD_ROOT:-$(mktemp -d "$PROJECT/build_records/${SLURM_JOB_ID:-local}.XXXXXX")}"
CACHE_DIR="${CACHE_DIR:-$PROJECT/.pip_cache}"
TORCH_FLAVOR="${TORCH_FLAVOR:-default}"
case "$TORCH_FLAVOR" in
    cpu|default) ;;
    *) echo "TORCH_FLAVOR must be cpu or default." >&2; exit 2 ;;
esac
ENV_PREFIX="$(realpath -m -- "$ENV_PREFIX")"
SRC="$BUILD_ROOT/wsi-patching-pipeline"
mkdir -p "$BUILD_ROOT" "$CACHE_DIR"
command -v git >/dev/null || { echo "Git is required." >&2; exit 1; }
BUILD_ROOT="$(realpath -m -- "$BUILD_ROOT")"
export PIP_CACHE_DIR="$CACHE_DIR"
export PIP_DISABLE_PIP_VERSION_CHECK=1

# ---------- find Python 3.11 ----------
PYTHON_MODULE="${PYTHON_MODULE:-}"
if [[ -n "$PYTHON_MODULE" ]]; then
    if ! command -v module >/dev/null 2>&1; then
        echo "Initialize your cluster's module command before setting PYTHON_MODULE." >&2
        exit 1
    fi
    module load "$PYTHON_MODULE"
elif ! command -v python3.11 >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
    # best effort: load the first module whose name looks like python 3.11
    CAND=$(module -t avail 2>&1 | tr -d ' ' | grep -iE '^python[-/]?3\.11|^python/3\.11|python3\.11' | head -1 || true)
    CAND=${CAND%\(*}
    if [[ -n "$CAND" ]]; then
        echo "Auto-loading module: $CAND"
        module load "$CAND"
    fi
fi

PY=$(command -v python3.11 || true)
if [[ -z "$PY" ]]; then
    PYV=$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || true)
    if [[ "$PYV" == "3.11" ]]; then PY=$(command -v python3); fi
fi
if [[ -z "$PY" ]]; then
    echo "ERROR: Python 3.11 not found." >&2
    echo "  Find a module with:  module spider python   then rerun with  PYTHON_MODULE=\"<name>\"" >&2
    exit 1
fi
"$PY" --version

if [[ -e "$ENV_PREFIX" ]]; then
    echo "ERROR: $ENV_PREFIX already exists. Nothing was overwritten." >&2
    echo "  Delete it yourself (rm -rf) to rebuild, or set ENV_PREFIX to a new path." >&2
    exit 1
fi

echo "========== 1. CREATE ENVIRONMENT =========="
if [[ "${TORCH_FLAVOR}" == cpu ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
else
    TORCH_INDEX="https://pypi.org/simple"
fi
mkdir -p "$(dirname -- "$ENV_PREFIX")"
if ! mkdir -- "$ENV_PREFIX"; then
    echo "ERROR: Cannot reserve environment path $ENV_PREFIX." >&2
    exit 1
fi
"$PY" -m venv "$ENV_PREFIX"
# shellcheck disable=SC1091
source "$ENV_PREFIX/bin/activate"
python -m pip install --upgrade pip
which python

echo "========== 2. PREPARE WSI PATCHING SOURCE =========="
git clone --branch v0.5.2 https://github.com/amspath/wsi-patching-pipeline.git "$SRC"
git -C "$SRC" checkout --detach e62286dc8e532f0f173c8e8465b95d82abfa37f6

python - "$SRC/pyproject.toml" <<'PYEOF'
import sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.read_text()
old = "fastslide==0.5.2"
if s.count(old) != 1:
    raise SystemExit("Expected exactly one original FastSlide pin; inspect pyproject.toml")
p.write_text(s.replace(old, "fastslide==0.6.0"))
PYEOF
git -C "$SRC" diff -- pyproject.toml | tee "$BUILD_ROOT/wsi-patching-fastslide.patch"

echo "========== 3. INSTALL DEPENDENCIES =========="
python -m pip install --index-url "$TORCH_INDEX" "torch==2.10.0" "torchvision==0.25.0"
python -m pip install --index-url https://pypi.org/simple \
    "fastslide==0.6.0" "$SRC" \
    "torch==2.10.0" "torchvision==0.25.0" \
    "timm==1.0.25" "h5py==3.15.1" tqdm huggingface-hub

echo "========== 4. VALIDATE ENVIRONMENT =========="
python -m pip check
python - <<'PYEOF'
import fastslide, wsi_patching, torch, torchvision, timm, h5py, numpy, cv2, PIL
from importlib.metadata import version
from wsi_patching.core.wsi_grid import WSIGrid
from wsi_patching.core.chunking_and_batching import PatchExtractor
from wsi_patching.writers.stream_writers.numpy_stream_writer import NumpyStreamWriter
from wsi_patching.transforms import ReinhardNormalizer
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.utils.meta_typing import PipelineContext
assert hasattr(fastslide.FastSlide, "from_file_path")
for pkg in ("fastslide", "wsi-patching", "torch", "torchvision", "timm", "h5py"):
    print(f"{pkg}=={version(pkg)}")
print("CUDA available on this node:", torch.cuda.is_available(), "(False is fine on a CPU node)")
print("ALL IMPORTS SUCCESSFUL")
PYEOF

echo "========== 5. SAVE ENVIRONMENT RECORD =========="
python -m pip list --format=freeze > "$BUILD_ROOT/requirements_resolved.txt"
git -C "$SRC" rev-parse HEAD > "$BUILD_ROOT/wsi-patching-commit.txt"

echo "========== 6. CHECK PROJECT SCRIPTS =========="
cd "$PROJECT"
for script in extract_multiscale_patches.py extract_features.py predict.py; do
    if ! python "$script" --help >"$BUILD_ROOT/help_$script.txt" 2>"$BUILD_ROOT/help_$script.err"; then
        cat "$BUILD_ROOT/help_$script.err" >&2
        exit 1
    fi
    echo "OK $script --help"
done

# The one-command runner verifies that the installer finished successfully.
touch "$ENV_PREFIX/.robin-ready"
echo "ENVIRONMENT BUILD SUCCESSFUL"
printf 'Activate with: source %q/bin/activate\n' "$ENV_PREFIX"
echo "Build records: $BUILD_ROOT"
