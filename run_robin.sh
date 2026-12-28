#!/usr/bin/env bash
set -eo pipefail

usage() {
    cat <<'HELP'
Usage: bash run_robin.sh --slides DIR --weights DIR --output DIR
       [--annotations DIR | --whole-slide] [--device auto|cpu|cuda]
       [--oof-reference CSV] [--batch-size N] [--num-workers N]
       [--max-slides N]

Choose --annotations to require an ROI for every slide, or --whole-slide
to run across the tissue on each slide. Each invocation gets its own run folder.
If the environment is missing, Robin installs it using Python 3.11 and internet.
Set ENV_PREFIX to the absolute path of a custom Robin environment.
HELP
}

die() { printf 'Robin: %s\n' "$*" >&2; exit 2; }
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
slides= weights= output= annotations= reference= max_slides=
whole_slide=false
device=auto
batch_size=32
num_workers=2
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --whole-slide) whole_slide=true; shift; continue ;;
        --slides|--weights|--output|--annotations|--device|--oof-reference|--batch-size|--num-workers|--max-slides)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 needs a value."
            case "$1" in
                --slides) slides="$2" ;;
                --weights) weights="$2" ;;
                --output) output="$2" ;;
                --annotations) annotations="$2" ;;
                --device) device="$2" ;;
                --oof-reference) reference="$2" ;;
                --batch-size) batch_size="$2" ;;
                --num-workers) num_workers="$2" ;;
                --max-slides) max_slides="$2" ;;
            esac ;;
        *) die "Unknown option $1. Run with --help." ;;
    esac
    shift 2
done

[[ -d "$slides" && -d "$weights" && -n "$output" ]] ||
    die "Supply existing --slides and --weights directories and an --output directory."
case "$device" in auto|cpu|cuda) ;; *) die "Choose auto, cpu or cuda for --device." ;; esac
[[ "$batch_size" =~ ^[1-9][0-9]*$ && "$num_workers" =~ ^[0-9]+$ ]] ||
    die "Batch size must be positive and worker count must be non-negative."
[[ -z "$max_slides" || "$max_slides" =~ ^[1-9][0-9]*$ ]] || die "Invalid --max-slides."
[[ -z "$reference" || -f "$reference" ]] || die "OOF reference CSV does not exist."
patch_options=()
if [[ -n "$annotations" ]]; then
    [[ "$whole_slide" == false && -d "$annotations" ]] ||
        die "Use an existing --annotations directory or choose --whole-slide."
    patch_options+=(--annotation-root "$annotations" --require-annotation)
elif [[ "$whole_slide" != true ]]; then
    die "Choose --annotations DIR or --whole-slide."
fi
if [[ -n "$max_slides" ]]; then patch_options+=(--max-slides "$max_slides"); fi

# Catch missing weights before downloading a model or processing any slides.
if [[ -z "$reference" ]]; then
    for fold in 1 2 3 4 5; do
        flat="$weights/fold_$fold.pt"
        nested="$weights/fold_$fold/best_model.pt"
        if [[ -f "$flat" && -f "$nested" ]] || [[ ! -f "$flat" && ! -f "$nested" ]]; then
            die "Expected exactly one checkpoint for fold $fold under $weights."
        fi
    done
fi

export ENV_PREFIX="$(realpath -m -- "${ENV_PREFIX:-$project_dir/env}")"
if [[ ! -e "$ENV_PREFIX" ]]; then
    if [[ "$device" == cpu ]]; then export TORCH_FLAVOR="${TORCH_FLAVOR:-cpu}"; fi
    bash "$project_dir/install.sh"
fi
[[ -x "$ENV_PREFIX/bin/python" && -f "$ENV_PREFIX/.robin-ready" ]] ||
    die "Environment setup is incomplete at $ENV_PREFIX. Run install.sh with a fresh ENV_PREFIX."
python="$ENV_PREFIX/bin/python"

device_options=()
if [[ "$device" != auto ]]; then device_options+=(--device "$device"); fi
if [[ "$device" == cuda ]]; then
    "$python" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)' ||
        die "CUDA is unavailable. Check GPU allocation and the installed PyTorch build."
fi

mkdir -p -- "$output"
run_dir="$(mktemp -d -- "$output/robin-run.XXXXXX")"
printf 'Robin run directory: %s\n' "$run_dir"
echo '[1/3] Extracting multiscale patches'
"$python" "$project_dir/extract_multiscale_patches.py" --slide-root "$slides" \
    --output-root "$run_dir/patches" "${patch_options[@]}"

echo '[2/3] Extracting H-Optimus-1 features'
"$python" "$project_dir/extract_features.py" --patches-root "$run_dir/patches" \
    --features-root "$run_dir/features" --batch-size "$batch_size" \
    --num-workers "$num_workers" "${device_options[@]}"

echo '[3/3] Predicting at patient level'
predict_options=()
if [[ -n "$reference" ]]; then predict_options+=(--oof-reference "$reference"); fi
"$python" "$project_dir/predict.py" --features-root "$run_dir/features" --weights-dir "$weights" \
    --output "$run_dir/predictions.csv" "${device_options[@]}" "${predict_options[@]}"
printf 'Predictions: %s/predictions.csv\n' "$run_dir"
