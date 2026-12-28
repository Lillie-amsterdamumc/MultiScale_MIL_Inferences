# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""Extract aligned H-Optimus-1 features from three HDF5 patch roots.

Input: patches/mpp_{0.50,1.00,2.00}/<patient>/<slide>_tiles.h5
Output: features/mpp_{0.50,1.00,2.00}/<patient>/<slide>_tiles.pt

The model, pixel transforms, FP16 CUDA inference, batch ordering and float32
feature format are retained from the training extractor. Per-scale L2
normalization is performed later by MIL, as in the training run.
"""

from __future__ import annotations

import contextlib
import hashlib
import tempfile
from contextlib import ExitStack
import os
import random
import sys
import weakref

import h5py
import torch
import argparse
import numpy as np
import torch.multiprocessing as mp
import torch.backends.cudnn as cudnn
import torchvision.transforms as T
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

from feature_run import feature_lock, write_summary

# -- spawn MUST be set before any CUDA / DataLoader work ----------------------
if mp.get_start_method(allow_none=True) != "spawn":
    mp.set_start_method("spawn", force=True)
mp.set_sharing_strategy("file_system")
cudnn.benchmark = True

# -- HuggingFace auth: env var only, never login() at module level ------------
HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN:
    os.environ["HUGGINGFACE_HUB_TOKEN"] = HF_TOKEN
else:
    print("WARNING: HF_TOKEN not set - gated models will fail.", file=sys.stderr)

IMG_SIZE = 224

# ------------------------------------------------------------------------------
# Encoder loading
# ------------------------------------------------------------------------------
_HOPTIMUS_MEAN = (0.707223, 0.578729, 0.703617)
_HOPTIMUS_STD = (0.211883, 0.230117, 0.177517)


def load_encoder(device: torch.device):
    """Load the same H-Optimus-1 encoder and transforms used in training."""
    import timm

    model = timm.create_model(
        "hf-hub:bioptimus/H-optimus-1",
        pretrained=True,
        init_values=1e-5,
        dynamic_img_size=False,
    )
    full_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=_HOPTIMUS_MEAN, std=_HOPTIMUS_STD),
    ])
    return model.to(device).eval(), full_transform


def get_norm_transform(model, full_transform=None):
    """Extract only the Normalize step(s); ToTensor is done by our fast path."""
    full = full_transform if full_transform is not None else getattr(model, "_transform", None)
    if full is None:
        return None
    steps = full.transforms if hasattr(full, "transforms") else [full]
    norms = [t for t in steps if isinstance(t, T.Normalize)]
    if not norms:
        return None
    return T.Compose(norms) if len(norms) > 1 else norms[0]


# ------------------------------------------------------------------------------
# H5 helpers
# ------------------------------------------------------------------------------
_VALID_DTYPE_NAMES = frozenset({
    "uint8", "uint16", "uint32", "int8", "int16", "int32",
    "float16", "float32", "float64",
})
_CHANNEL_SPATIAL = frozenset({1, 2, 3, 4, 8, 16, 32, 64, 96, 112, 128, 224, 256, 384})
_CHANNEL_COUNTS = frozenset({1, 3, 4})


def _ds_is_valid(ds: h5py.Dataset) -> bool:
    return ds.dtype.name in _VALID_DTYPE_NAMES and ds.ndim in (3, 4)


def _n_axis_from_shape(shape: tuple[int, ...], ds_name: str = "") -> int:
    if len(shape) != 4:
        raise ValueError(f"Expected 4-D dataset, got shape {shape} for '{ds_name}'")

    non_spatial = [ax for ax, s in enumerate(shape) if s not in _CHANNEL_SPATIAL]
    if len(non_spatial) == 1:
        return non_spatial[0]
    if len(non_spatial) > 1:
        raise ValueError(
            f"Ambiguous N-patches axis for '{ds_name}' shape={shape}. "
            "Add an 'axis_order' attribute or pass --assume_n_axis."
        )
    # all axes canonical: structural NHWC / NCHW patterns
    if shape[1] == shape[2] and shape[3] in _CHANNEL_COUNTS:
        return 0
    if shape[1] in _CHANNEL_COUNTS and shape[2] == shape[3]:
        return 0
    raise ValueError(
        f"Cannot infer N-patches axis for '{ds_name}' shape={shape}. "
        "Add an 'axis_order' attribute or pass --assume_n_axis."
    )


def _read_n_axis_from_attrs(ds: h5py.Dataset) -> int | None:
    for key in ("axis_order", "layout", "dims"):
        try:
            val = ds.attrs.get(key, None)
        except (OSError, KeyError):
            continue
        if val is None:
            continue
        val = val.decode() if isinstance(val, bytes) else str(val)
        val = val.upper().replace(" ", "")
        if "N" in val:
            return val.index("N")
    return None


def _resolve_n_axis(ds: h5py.Dataset, name: str, assume_n_axis: int | None) -> int:
    if assume_n_axis is not None:
        return assume_n_axis
    n_ax = _read_n_axis_from_attrs(ds)
    return n_ax if n_ax is not None else _n_axis_from_shape(ds.shape, name)


def _squeeze_singletons(arr: np.ndarray) -> np.ndarray:
    """Drop size-1 axes except the two largest (H and W)."""
    if arr.ndim <= 3:
        return arr
    order = sorted(range(arr.ndim), key=lambda a: arr.shape[a], reverse=True)
    protected = set(order[:2])
    axes = tuple(ax for ax, s in enumerate(arr.shape) if s == 1 and ax not in protected)
    return np.squeeze(arr, axis=axes) if axes else arr


# ------------------------------------------------------------------------------
# Patch -> tensor (single shared conversion, used by fast path AND PIL path)
# ------------------------------------------------------------------------------

def _to_hwc_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    arr = _squeeze_singletons(arr)

    if arr.ndim == 3:
        if arr.shape[-1] in _CHANNEL_COUNTS:
            pass
        elif arr.shape[0] in _CHANNEL_COUNTS:
            arr = np.moveaxis(arr, 0, -1)
        else:
            raise ValueError(
                f"Cannot determine channel axis for shape {arr.shape} "
                "(expected 1, 3 or 4 channels on axis 0 or -1)."
            )
    elif arr.ndim != 2:
        raise ValueError(f"Unexpected patch shape {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"Non-finite values (NaN/Inf) in patch shape={arr.shape}."
                )
            scale = 255.0 if arr.max() <= 1.0 + 1e-6 else 1.0
            arr = (arr * scale).clip(0, 255).astype(np.uint8)
        elif arr.dtype == np.uint16:
            arr = np.rint(arr.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
        else:
            raise ValueError(
                f"Unsupported integer dtype {arr.dtype}; expected uint8/uint16/float. "
                "Per-patch rescaling is deliberately not done (it would make "
                "features depend on patch content)."
            )

    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]

    return np.ascontiguousarray(arr)


def _arr_to_tensor(arr: np.ndarray) -> torch.Tensor:
    hwc = _to_hwc_uint8_rgb(arr)
    return torch.from_numpy(hwc).permute(2, 0, 1).float().div(255.0)


def _patch_to_tensor(arr, extra_transform, use_full_transform, full_transform):
    if use_full_transform:
        from PIL import Image
        pil = Image.fromarray(_to_hwc_uint8_rgb(arr)).convert("RGB")
        return full_transform(pil)
    t = _arr_to_tensor(arr)
    return extra_transform(t) if extra_transform is not None else t


# ------------------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------------------

def _close_h5_handle(handle_ref: weakref.ref) -> None:
    h = handle_ref()
    if h is not None:
        try:
            h.close()
        except Exception:
            pass


class WSIPatchDataset(Dataset):
    """Lazy per-worker H5 handle. Items: (ds_name, index, n_axis)."""

    def __init__(self, h5_path, extra_transform=None, assume_n_axis=None,
                 use_full_transform=False, full_transform=None):
        self.h5_path = h5_path
        self.extra_transform = extra_transform
        self.assume_n_axis = assume_n_axis
        self.use_full_transform = use_full_transform
        self.full_transform = full_transform
        if use_full_transform and full_transform is None:
            raise ValueError("use_full_transform=True requires full_transform.")
        self._handle: h5py.File | None = None
        self.items: list[tuple[str, int | None, int | None]] = []

        with h5py.File(h5_path, "r") as f:
            f.visititems(self._collect)
        if not self.items:
            raise RuntimeError(f"No valid patch datasets in {h5_path}")

    def _collect(self, name, obj):
        if not isinstance(obj, h5py.Dataset) or not _ds_is_valid(obj):
            return
        if obj.ndim == 3:
            self.items.append((name, None, None))
        else:
            n_ax = _resolve_n_axis(obj, name, self.assume_n_axis)
            for i in range(obj.shape[n_ax]):
                self.items.append((name, i, n_ax))

    def _get_handle(self) -> h5py.File:
        if self._handle is None:
            try:
                self._handle = h5py.File(self.h5_path, "r", swmr=True, libver="latest")
            except OSError:
                self._handle = h5py.File(self.h5_path, "r", swmr=False)
            weakref.finalize(self, _close_h5_handle, weakref.ref(self._handle))
        return self._handle

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> torch.Tensor:
        ds_name, i, n_ax = self.items[idx]
        ds = self._get_handle()[ds_name]

        if i is None:
            arr = ds[()]
        else:
            sl: list = [slice(None)] * ds.ndim
            sl[n_ax] = i
            arr = ds[tuple(sl)]

        if arr.size == 0:
            raise ValueError(f"Empty array '{ds_name}' idx={i}: H5 chunk may be corrupt.")

        return _patch_to_tensor(arr, self.extra_transform,
                                self.use_full_transform, self.full_transform)

    def __del__(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except Exception:
                pass


# ------------------------------------------------------------------------------
# Model execution
# ------------------------------------------------------------------------------

def _autocast_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _forward_with_oom_retry(model, batch: torch.Tensor, device) -> torch.Tensor:
    """Bisect on CUDA OOM and recombine; never drops patches."""
    try:
        with torch.no_grad(), _autocast_ctx(device):
            return model(batch)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if batch.shape[0] == 1:
            raise
        mid = batch.shape[0] // 2
        print(f"  [OOM] batch {batch.shape[0]} -> {mid} + {batch.shape[0] - mid}",
              file=sys.stderr)
        a = _forward_with_oom_retry(model, batch[:mid], device)
        b = _forward_with_oom_retry(model, batch[mid:], device)
        return torch.cat([a, b], dim=0)


def _read_first_valid_patch(h5_path: str, assume_n_axis: int | None = None) -> np.ndarray:
    """Read one raw patch from the first usable dataset."""
    errors: list[tuple[str, str]] = []
    with h5py.File(h5_path, "r") as f:
        candidates: list[str] = []
        f.visititems(lambda n, o: candidates.append(n)
                     if isinstance(o, h5py.Dataset) and _ds_is_valid(o) else None)
        if not candidates:
            raise RuntimeError(f"No valid dataset in {h5_path}")
        for name in candidates:
            try:
                ds = f[name]
                if ds.ndim == 3:
                    return ds[()]
                n_ax = _resolve_n_axis(ds, name, assume_n_axis)
                sl = [slice(None)] * ds.ndim
                sl[n_ax] = 0
                return ds[tuple(sl)]
            except Exception as exc:
                errors.append((name, str(exc)))
    raise RuntimeError(
        f"All probe candidates failed for {h5_path}:\n"
        + "\n".join(f"  {n}: {e}" for n, e in errors)
    )


def _check_patch_size(t: torch.Tensor) -> None:
    if tuple(t.shape[-2:]) != (IMG_SIZE, IMG_SIZE):
        raise ValueError(
            f"Patch size {tuple(t.shape[-2:])} != {IMG_SIZE}x{IMG_SIZE}. "
            "H-optimus expects 224x224 patches (0.5 mpp). Re-patch at 224 or "
            "add an explicit Resize to the pipeline."
        )


def verify_transform_consistency(raw: np.ndarray, full_transform, extra_transform) -> bool:
    """True -> fast path matches full_transform. False -> use full_transform per patch."""
    if full_transform is None:
        print("[WARN] No full_transform to check against; using fast path.", file=sys.stderr)
        return True

    fast_t = _patch_to_tensor(raw, extra_transform, False, None)
    try:
        full_t = _patch_to_tensor(raw, None, True, full_transform)
    except Exception as exc:
        print(f"[WARN] full_transform cross-check failed ({exc}); using fast path.",
              file=sys.stderr)
        return True

    if tuple(full_t.shape) != tuple(fast_t.shape):
        print(f"[WARN] TRANSFORM MISMATCH: shapes {tuple(full_t.shape)} vs "
              f"{tuple(fast_t.shape)}. Falling back to per-patch full_transform.",
              file=sys.stderr)
        return False

    diff = (full_t - fast_t).abs().max().item()
    if diff > 1e-2:
        print(f"[WARN] TRANSFORM MISMATCH: max_abs_diff={diff:.4f}. "
              "Falling back to per-patch full_transform.", file=sys.stderr)
        return False

    print(f"[INFO] Transform check   : OK (max_abs_diff={diff:.6f})")
    return True


def probe_feat_dim(raw, model, extra_transform, device, use_full_transform, full_transform) -> int:
    t = _patch_to_tensor(raw, extra_transform, use_full_transform, full_transform)
    _check_patch_size(t)
    with torch.no_grad(), _autocast_ctx(device):
        out = model(t.unsqueeze(0).to(device))
    return out.shape[-1]


# ------------------------------------------------------------------------------
# Extraction
# ------------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


def extract_to_npy(h5_path, out_npy, model, extra_transform, device, feat_dim,
                   batch_size, num_workers, l2_normalize, assume_n_axis=None,
                   use_full_transform=False, full_transform=None) -> int:
    dataset = WSIPatchDataset(h5_path, extra_transform, assume_n_axis,
                              use_full_transform, full_transform)
    n = len(dataset)

    kwargs: dict = dict(
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=False,
        drop_last=False, worker_init_fn=_worker_init_fn,
    )
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2 if batch_size >= 256 else 4
    loader = DataLoader(dataset, **kwargs)

    tmp_path = out_npy + ".tmp"
    mmap = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32,
                                     shape=(n, feat_dim))
    ptr = 0
    try:
        for batch in tqdm(loader, desc=Path(h5_path).stem, leave=False):
            batch = batch.to(device, non_blocking=True)
            emb = _forward_with_oom_retry(model, batch, device).float()
            if l2_normalize:
                emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            chunk = emb.cpu().numpy()
            if chunk.shape != (batch.shape[0], feat_dim) or not np.isfinite(chunk).all():
                raise RuntimeError(f"Invalid encoder output: {chunk.shape}.")
            end = ptr + chunk.shape[0]
            if end > n:
                raise RuntimeError(f"More embeddings than patches ({end} > {n}).")
            mmap[ptr:end] = chunk
            ptr = end

        if ptr != n:
            raise RuntimeError(
                f"ptr={ptr} != n={n} for {Path(h5_path).stem}: incomplete extraction. "
                "Refusing to write output."
            )

        mmap.flush()
        del mmap
        mmap = None
        os.replace(tmp_path, out_npy)

    except BaseException:
        if mmap is not None:
            del mmap
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    check = np.load(out_npy, mmap_mode="r")
    if check.shape != (ptr, feat_dim):
        raise RuntimeError(f"Output shape mismatch: expected ({ptr}, {feat_dim}), "
                           f"got {check.shape}")
    del check
    return ptr


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

SCALES = ("mpp_0.50", "mpp_1.00", "mpp_2.00")
FEATURE_DIM = 1536


def discover_slides(patches_root):
    """Match every slide in all three scale directories."""
    sets = {}
    for scale in SCALES:
        root = patches_root / scale
        if not root.is_dir():
            raise FileNotFoundError(root)
        sets[scale] = {
            path.relative_to(root) for path in root.glob("*/*_tiles.h5")
            if path.is_file()
        }
    fine = sets[SCALES[0]]
    if not fine:
        raise ValueError("No fine-scale patch files found.")
    for scale in SCALES[1:]:
        missing = sorted(fine - sets[scale])
        extra = sorted(sets[scale] - fine)
        if missing or extra:
            raise ValueError(f"{scale}: missing={missing[:10]}, extra={extra[:10]}")
    return sorted(fine)


def validate_patches(paths):
    """Confirm that each HDF5 row represents the same fine-scale coordinate."""
    with ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(path, "r")) for path in paths]
        coords = handles[0]["coords"][:]
        count = len(coords)
        if count == 0 or coords.shape != (count, 2) or coords.dtype.kind not in "iu":
            raise ValueError(f"Invalid fine-scale coordinates: {paths[0]}")
        digest = hashlib.sha256(np.ascontiguousarray(coords, dtype="<i8").tobytes()).hexdigest()
        for scale, path, handle in zip(SCALES, paths, handles):
            if handle["images"].shape != (count, IMG_SIZE, IMG_SIZE, 3):
                raise ValueError(f"{path}: unexpected image shape {handle['images'].shape}")
            if handle["images"].dtype != np.uint8:
                raise ValueError(f"{path}: expected uint8 patches.")
            if not np.array_equal(handle["coords"][:], coords):
                raise ValueError(f"{path}: patch coordinates or row order differ.")
            if "complete" in handle.attrs and not bool(handle.attrs["complete"]):
                raise ValueError(f"{path}: incomplete HDF5.")
            expected_mpp = float(scale.split("_")[-1])
            actual_mpp = handle.attrs.get("context_mpp", handle.attrs.get("target_mpp"))
            if actual_mpp is not None and not np.isclose(float(actual_mpp), expected_mpp):
                raise ValueError(f"{path}: MPP metadata does not match {scale}.")
            if "coord_sha256" in handle.attrs and handle.attrs["coord_sha256"] != digest:
                raise ValueError(f"{path}: coordinate hash mismatch.")
            # The unchanged training dataset traverses every valid image dataset.
            # This format must contain a single image dataset named 'images'.
            names = []
            handle.visititems(lambda name, obj: names.append(name)
                              if isinstance(obj, h5py.Dataset) and _ds_is_valid(obj) else None)
            if names != ["images"]:
                raise ValueError(f"{path}: unexpected image datasets {names}.")
        generations = [h.attrs.get("generation") for h in handles]
        if any(g is not None for g in generations) and len(set(generations)) != 1:
            raise ValueError(f"{paths[0]}: mixed HDF5 generations.")
    return count, digest, tuple(generations)


def extract_features(args):
    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a CUDA device.")
    slides = discover_slides(args.patches_root)
    expected_files = {rel.with_suffix(".pt") for rel in slides}
    # Prevent accidental use of old outputs with a new patient/slide collection.
    for scale in SCALES:
        root = args.features_root / scale
        existing = {p.relative_to(root) for p in root.rglob("*")
                    if p.is_file() and p.suffix in (".pt", ".npy")}
        if existing - expected_files:
            raise ValueError(f"{root}: unexpected existing feature files. Use a clean output root.")
        if existing and not args.overwrite:
            raise FileExistsError(f"{root}: features already exist. Use --overwrite to regenerate.")

    records = []
    for rel in slides:
        paths = [args.patches_root / scale / rel for scale in SCALES]
        count, digest, generations = validate_patches(paths)
        records.append((rel, paths, count, digest, generations))
    print(f"[INFO] Validated {len(records)} aligned slides. Device: {device}")

    model, full_transform = load_encoder(device)
    extra_transform = get_norm_transform(model, full_transform)
    with h5py.File(records[0][1][0], "r") as handle:
        raw = handle["images"][0]
    use_full_transform = not verify_transform_consistency(raw, full_transform, extra_transform)
    feat_dim = probe_feat_dim(raw, model, extra_transform, device,
                              use_full_transform, full_transform)
    if feat_dim != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} features, got {feat_dim}.")

    # Keep a persistent incomplete report if extraction stops mid-run.
    write_summary(args.features_root, {"complete": False, "encoder": "h-optimus-1"})
    completed = []
    for index, (rel, paths, count, digest, generations) in enumerate(records, 1):
        print(f"[{index}/{len(records)}] {rel}", flush=True)
        # Stage all three outputs before publishing any of them.
        with tempfile.TemporaryDirectory(prefix=".features-", dir=args.features_root) as folder:
            staged = []
            for scale, source in zip(SCALES, paths):
                out = args.features_root / scale / rel.with_suffix(".pt")
                npy = str(Path(folder) / f"{scale}.npy")
                actual = extract_to_npy(
                    str(source), npy, model, extra_transform, device, feat_dim,
                    args.batch_size, args.num_workers, False,
                    assume_n_axis=0, use_full_transform=use_full_transform,
                    full_transform=full_transform,
                )
                if actual != count:
                    raise RuntimeError(f"{source}: expected {count}, extracted {actual}.")
                arr = np.load(npy, mmap_mode="r")
                staged_pt = Path(folder) / f"{scale}.pt"
                torch.save(torch.from_numpy(np.array(arr)), staged_pt)
                del arr
                Path(npy).unlink()
                staged.append((staged_pt, out))
            # Also detect inputs replaced during extraction.
            if validate_patches(paths) != (count, digest, generations):
                raise RuntimeError(f"Input alignment changed during extraction: {rel}")
            for staged_pt, out in staged:
                out.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_pt, out)
        completed.append({"slide": str(rel), "n_patches": count, "coord_sha256": digest})

    write_summary(args.features_root, {
        "complete": True, "encoder": "h-optimus-1", "embedding_dim": FEATURE_DIM,
        "l2_normalized": False, "scales": SCALES, "slides": completed,
    })
    print(f"[DONE] {len(completed)} slides, all three scales.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches-root", "--patches_root", type=Path, required=True)
    parser.add_argument("--features-root", "--features_root", type=Path, required=True)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=128)
    parser.add_argument("--num-workers", "--num_workers", type=int, default=2)
    parser.add_argument("--device", help="cpu or cuda; defaults to CUDA when available")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch size must be positive and workers non-negative.")
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    if args.patches_root.resolve() == args.features_root.resolve():
        parser.error("Use a separate feature output directory.")
    with feature_lock(args.features_root, writing=True):
        extract_features(args)
