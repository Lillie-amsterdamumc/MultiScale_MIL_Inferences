#!/usr/bin/env python3
"""Patient-level H-Optimus-1 multiscale inference from aligned embeddings.

New patients: average the softmax probabilities of the five trained folds.
OOF reproduction: use --oof-reference with the original all_cv_predictions.csv
to select only the patient's held-out model and compare predictions.

Features: <features-root>/mpp_{0.50,1.00,2.00}/<patient>/<slide>_tiles.pt
Weights: <weights-dir>/fold_<1..5>.pt or fold_<1..5>/best_model.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import torch

from feature_run import SUMMARY_NAME, feature_lock
from mil_model import CLASSES, FEATURE_DIM_PER_SCALE, SCALES, load_model, l2_normalize

SCALE_DIRS = tuple(f"mpp_{scale:.2f}" for scale in SCALES)
FOLDS = (1, 2, 3, 4, 5)
PROB_COLUMNS = tuple(f"prob_{label}" for label in CLASSES)


def discover_features(root):
    """Require identical slide paths in all three feature directories."""
    files = {}
    for scale in SCALE_DIRS:
        folder = root / scale
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        files[scale] = {
            path.relative_to(folder) for path in folder.glob("*/*.pt")
            if path.is_file()
        }
    reference = files[SCALE_DIRS[0]]
    if not reference:
        raise ValueError("No .pt features found under the patient directories.")
    for scale in SCALE_DIRS[1:]:
        missing = sorted(reference - files[scale])
        extra = sorted(files[scale] - reference)
        if missing or extra:
            raise ValueError(f"{scale}: missing={missing[:10]}, extra={extra[:10]}")
    patients = {}
    for path in sorted(reference):
        patients.setdefault(path.parent.name, []).append(path)
    return patients


def read_manifest(root, patients, allow_legacy=False):
    """Check the extraction report when available; support original training features."""
    path = root / SUMMARY_NAME
    if not path.is_file():
        if not allow_legacy:
            raise ValueError(
                f"Feature extraction report is missing: {path}. Regenerate the features, "
                "or use --allow-legacy-features for verified original training features."
            )
        print("Using legacy features without a report. Row alignment is assumed.")
        return {}
    with path.open(encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("complete") is not True:
        raise ValueError(f"Feature extraction did not complete: {path}. Rerun extraction with --overwrite.")
    if (
        report.get("encoder") != "h-optimus-1"
        or report.get("embedding_dim") != FEATURE_DIM_PER_SCALE
        or report.get("l2_normalized") is not False
        or tuple(report.get("scales", ())) != SCALE_DIRS
    ):
        raise ValueError(f"Incompatible or incomplete extraction report: {path}")
    counts = {}
    for row in report["slides"]:
        rel = Path(row["slide"]).with_suffix(".pt")
        if rel in counts or int(row["n_patches"]) < 1:
            raise ValueError(f"Invalid slide record: {rel}")
        counts[rel] = int(row["n_patches"])
    expected = {rel for slides in patients.values() for rel in slides}
    if set(counts) != expected:
        raise ValueError("Feature files do not match the extraction report.")
    return counts


def read_features(path):
    """Load the raw float32 feature tensor written by the training extractor."""
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(tensor, dict):
        tensor = tensor.get("features", tensor.get("feat"))
    if not torch.is_tensor(tensor):
        raise ValueError(f"Expected a feature tensor: {path}")
    tensor = tensor.float()
    if tensor.ndim != 2 or tensor.shape[1] != FEATURE_DIM_PER_SCALE or tensor.shape[0] == 0:
        raise ValueError(f"Invalid feature shape {tuple(tensor.shape)}: {path}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite feature values: {path}")
    return tensor


def build_patient_bag(root, slides, counts):
    """Reproduce the original validation bag: all patches, per-scale L2, then concatenate."""
    fused_slides = []
    for rel in slides:
        features = [read_features(root / scale / rel) for scale in SCALE_DIRS]
        sizes = [tensor.shape[0] for tensor in features]
        if len(set(sizes)) != 1 or (rel in counts and sizes[0] != counts[rel]):
            raise ValueError(f"Patch count mismatch for {rel}: {sizes}")
        fused_slides.append(torch.cat([l2_normalize(tensor) for tensor in features], dim=1))
    return torch.cat(fused_slides, dim=0)


def resolve_checkpoint(root, fold):
    candidates = [root / f"fold_{fold}.pt", root / f"fold_{fold}" / "best_model.pt"]
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected one checkpoint for fold {fold}; found {found}")
    return found[0]


def read_oof_reference(path, patients):
    if path is None:
        return None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"patient", "fold", "y_pred", *PROB_COLUMNS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Reference must contain {sorted(required)}")
        reference = {}
        for row in reader:
            patient = row["patient"]
            fold = int(row["fold"])
            if patient in reference or fold not in FOLDS:
                raise ValueError(f"Duplicate patient or invalid fold: {patient}")
            reference[patient] = row
    if not set(patients).issubset(reference):
        raise ValueError("Some requested patients lack a held-out fold in the reference CSV.")
    return reference


@torch.inference_mode()
def predict_patient(models, bag):
    probabilities = []
    for model in models:
        logits, _, _ = model(bag)
        probs = torch.softmax(logits.unsqueeze(0), dim=1).squeeze(0).cpu()
        if probs.shape != (len(CLASSES),) or not torch.isfinite(probs).all():
            raise RuntimeError("Invalid model probabilities.")
        probabilities.append(probs)
    return torch.stack(probabilities).mean(dim=0)


def main(args):
    patients = discover_features(args.features_root)
    counts = read_manifest(args.features_root, patients, args.allow_legacy_features)
    reference = read_oof_reference(args.oof_reference, patients)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.output.resolve().is_relative_to(args.features_root.resolve()):
        raise ValueError("Write predictions outside the feature directory.")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists. Use --overwrite to replace it.")
    if args.oof_reference and args.output.resolve() == args.oof_reference.resolve():
        raise ValueError("Output must differ from the original OOF reference.")
    folds = FOLDS if reference is None else sorted({int(reference[p]["fold"]) for p in patients})
    checkpoints = {fold: resolve_checkpoint(args.weights_dir, fold) for fold in folds}
    models = {fold: load_model(path, device) for fold, path in checkpoints.items()}
    print(f"Loaded {len(models)} models on {device}. Patients: {len(patients)}.")

    columns = ["patient", "n_slides", "n_patches", "y_pred", "y_pred_name", *PROB_COLUMNS,
               "mode", "fold"]
    if reference is not None:
        columns += ["reference_y_pred", "prediction_match", "max_abs_probability_difference"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=args.output.name + ".", suffix=".tmp", dir=args.output.parent)
    differences = []
    matches = 0
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for index, (patient, slides) in enumerate(patients.items(), 1):
                bag = build_patient_bag(args.features_root, slides, counts).to(device)
                fold = int(reference[patient]["fold"]) if reference is not None else None
                active_models = [models[fold]] if fold is not None else list(models.values())
                probs = predict_patient(active_models, bag)
                predicted = int(probs.argmax().item())
                values = probs.tolist()
                row = {
                    "patient": patient,
                    "n_slides": len(slides),
                    "n_patches": bag.shape[0],
                    "y_pred": predicted,
                    "y_pred_name": CLASSES[predicted],
                    **dict(zip(PROB_COLUMNS, values)),
                    "mode": "oof" if fold is not None else "ensemble",
                    "fold": fold if fold is not None else "",
                }
                if reference is not None:
                    ref = reference[patient]
                    match = predicted == int(ref["y_pred"])
                    delta = max(abs(value - float(ref[col])) for col, value in zip(PROB_COLUMNS, values))
                    matches += int(match)
                    differences.append(delta)
                    row.update(reference_y_pred=int(ref["y_pred"]), prediction_match=match,
                               max_abs_probability_difference=delta)
                writer.writerow(row)
                del bag
                print(f"[{index}/{len(patients)}] {patient}: {CLASSES[predicted]}", flush=True)
        os.replace(temp_path, args.output)
    finally:
        Path(temp_path).unlink(missing_ok=True)
    print(f"Saved {len(patients)} patient predictions to {args.output}.")
    if reference is not None:
        print(f"OOF prediction agreement: {matches}/{len(patients)}")
        print(f"Maximum absolute probability difference: {max(differences):.8g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--device", help="cpu, cuda, cuda:0; default selects CUDA if available")
    parser.add_argument("--oof-reference", type=Path, help="Original all_cv_predictions.csv")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-legacy-features", action="store_true",
                        help="Allow verified original training features with no extraction report.")
    args = parser.parse_args()
    with feature_lock(args.features_root, writing=False):
        main(args)
