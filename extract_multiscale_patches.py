#!/usr/bin/env python3
"""Extract aligned 0.50, 1.00 and 2.00 MPP patches in one WSI pipeline.

The original 0.50 MPP grid, ROI/tissue filtering and Reinhard normalization
are retained. Context patches use the same physical centers, original
FastSlide reader and 32-patch normalization batches. No intermediate fine
HDF5 is read for context extraction.

Example:
    python extract_multiscale_patches.py --slide-root ./slides \
        --annotation-root ./annotations --output-root ./patches

Input: slides/<patient>/<slide>.<extension>
Output: patches/mpp_{0.50,1.00,2.00}/<patient>/<slide>_tiles.h5
Each HDF5 holds images [N,224,224,3] and coords [N,2], in fine-MPP
top-left coordinate space. All three files use the same row order.
Requires the original FastSlide and wsi_patching environment.
"""
import argparse
import hashlib
import json
import math
import os
import tempfile
import traceback
import uuid
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import fastslide
import h5py
import numpy as np
from PIL import Image, ImageDraw
from PIL import Image as PILImage

from wsi_patching.core.wsi_grid import WSIGrid
from wsi_patching.core.chunking_and_batching import PatchExtractor
from wsi_patching.writers.stream_writers.numpy_stream_writer import NumpyStreamWriter
from wsi_patching.transforms import ReinhardNormalizer
from wsi_patching.core.pipeline import Stage
from wsi_patching.core.types.types import CollatedPatchBatch
from wsi_patching.utils.meta_typing import PipelineContext

FALLBACK_MPP       = 0.5    # used when slide has no MPP metadata
TARGET_MPP         = 0.5    # extraction resolution (um/px)
TILE_SIZE          = 224    # output patch size in pixels  (224 x 224 @ 0.50 MPP)
ROI_OVERLAP_THRESH = 0.3    # min fraction of tile area inside ROI to keep patch
MASK_MPP           = 8.0    # resolution for ROI raster mask (coarser = faster)
THUMB_LONG_EDGE    = 2048   # max pixels on longest side of overlay thumbnail

# Slide extensions -- first match per stem wins
SLIDE_EXTENSIONS = (".tiff", ".mrxs", ".isyntax", ".tif", ".svs", ".ndpi")

# Overlay appearance (BGR for OpenCV)
OVERLAY_FILL_COLOR   = (0, 200, 0)   # green ROI fill
OVERLAY_FILL_ALPHA   = 0.35          # fill transparency
OVERLAY_BORDER_COLOR = (0, 0, 220)   # red polygon border
OVERLAY_BORDER_THICK = 3             # border thickness (thumbnail pixels)


# ---------------------------------------------------------------------------
# fastslide helpers
# ---------------------------------------------------------------------------

def _open_slide(slide_path: Path) -> fastslide.FastSlide:
    return fastslide.FastSlide.from_file_path(str(slide_path))


def _get_mpp(slide: fastslide.FastSlide) -> float:
    """Return MPP-X from slide properties, falling back to FALLBACK_MPP."""
    props = slide.properties if hasattr(slide, "properties") else {}
    for key in ("mpp_x", "openslide.mpp-x"):
        val = props.get(key)
        if val is not None:
            try:
                mpp = float(val)
                if mpp > 0:
                    return mpp
            except (TypeError, ValueError):
                continue
    return FALLBACK_MPP

def _get_dimensions(slide: fastslide.FastSlide) -> Tuple[int, int]:
    """Return (width, height) at level 0."""
    return slide.dimensions  # (W, H)


def _get_thumbnail(slide: fastslide.FastSlide, thumb_w: int, thumb_h: int) -> PILImage.Image:
    """
    Read a downsampled view of the whole slide as a PIL RGB image.
    We pick the smallest level that is still larger than the requested thumbnail,
    read only a sub-region if needed, then resize to exactly (thumb_w, thumb_h).
    """
    # Find the best level: smallest level whose dims are >= requested size
    best_level = slide.level_count - 1
    for lvl in range(slide.level_count - 1, -1, -1):
        lw, lh = slide.level_dimensions[lvl]
        if lw >= thumb_w and lh >= thumb_h:
            best_level = lvl
            break

    lw, lh = slide.level_dimensions[best_level]
    # Read only up to thumb_w x thumb_h from this level to avoid OOM
    read_w = min(lw, thumb_w * 2)
    read_h = min(lh, thumb_h * 2)
    region = slide.read_region(location=(0, 0), level=best_level, size=(read_w, read_h))
    arr    = region.numpy()                        # (H, W, 3) uint8
    img    = PILImage.fromarray(arr).convert("RGB")
    img    = img.resize((thumb_w, thumb_h), PILImage.LANCZOS)
    return img


# ---------------------------------------------------------------------------
# MPP injection  (fastslide version � no monkey-patching needed)
# ---------------------------------------------------------------------------

def _polygons_from_asap_xml(xml_path: Path) -> List[np.ndarray]:
    """
    Returns list of Nx2 float32 arrays (x, y) in level-0 pixel coordinates.

    ASAP schema::
        <Annotations>
          <Annotation Type="Polygon" ...>
            <Coordinates>
              <Coordinate Order="0" X="1234.5" Y="5678.9" />
            </Coordinates>
          </Annotation>
        </Annotations>
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    polygons: List[np.ndarray] = []

    for annotation in root.iter("Annotation"):
        ann_type = annotation.get("Type", "").lower()
        if ann_type == "dot":
            continue

        coords_elem = annotation.find("Coordinates")
        if coords_elem is None:
            continue

        pts = []
        for coord in sorted(coords_elem.findall("Coordinate"),
                            key=lambda c: int(c.get("Order", 0))):
            pts.append((float(coord.get("X", 0)), float(coord.get("Y", 0))))



        # Rectangle stored as 2-point bbox -> expand to 4 corners
        if ann_type == "rectangle" and len(pts) == 2:
            (x0, y0), (x1, y1) = pts
            pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            
        if len(pts) < 3:
            continue            

        polygons.append(np.array(pts, dtype=np.float32))

    return polygons


def _polygons_from_geojson(geojson_path: Path) -> List[np.ndarray]:
    """
    Returns list of Nx2 float32 arrays (x, y) in level-0 pixel coordinates.
    Supports Feature, FeatureCollection, Polygon, MultiPolygon.
    Coordinates assumed to be in pixel space (QuPath default export).
    """
    with open(geojson_path) as fh:
        data = json.load(fh)

    if data.get("type") == "FeatureCollection":
        features = data.get("features", [])
    elif data.get("type") == "Feature":
        features = [data]
    else:
        features = [{"geometry": data}]

    polygons: List[np.ndarray] = []

    for feat in features:
        geom        = feat.get("geometry", {})
        gtype       = geom.get("type", "")
        coords_list = geom.get("coordinates", [])

        if gtype == "Polygon":
            exterior = coords_list[0]
            if len(exterior) >= 3:
                polygons.append(np.array([[p[0], p[1]] for p in exterior],
                                         dtype=np.float32))
        elif gtype == "MultiPolygon":
            for poly_coords in coords_list:
                exterior = poly_coords[0]
                if len(exterior) >= 3:
                    polygons.append(np.array([[p[0], p[1]] for p in exterior],
                                             dtype=np.float32))

    return polygons


def load_annotation_polygons(annotation_path: Path) -> List[np.ndarray]:
    suffix = annotation_path.suffix.lower()
    if suffix == ".xml":
        return _polygons_from_asap_xml(annotation_path)
    if suffix == ".geojson":
        return _polygons_from_geojson(annotation_path)
    raise ValueError(f"Unsupported annotation format: {suffix!r}")


def find_annotation_file(annotation_case_dir: Path, slide_stem: str) -> Optional[Path]:
    """Match slide stem to annotation file (.xml preferred over .geojson)."""
    for ext in (".xml", ".geojson"):
        candidate = annotation_case_dir / f"{slide_stem}{ext}"
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------------
# ROI mask construction
# ---------------------------------------------------------------------------

def build_roi_mask(
    slide_path: Path,
    polygons: List[np.ndarray],
    mask_mpp: float = MASK_MPP,
) -> Tuple[np.ndarray, float]:
    slide  = _open_slide(slide_path)
    mpp_x  = _get_mpp(slide)
    w0, h0 = _get_dimensions(slide)

    # WSIGrid emits coordinates in TARGET_MPP space, so scale polygons accordingly
    coord_scale = mpp_x / TARGET_MPP   # e.g. 0.25/0.5 = 0.5
    w_target = int(round(w0 * coord_scale))
    h_target = int(round(h0 * coord_scale))

    downsample = mask_mpp / TARGET_MPP
    mask_w = max(1, int(round(w_target / downsample)))
    mask_h = max(1, int(round(h_target / downsample)))

    mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
    for poly in polygons:
        scaled = (poly * coord_scale / downsample).astype(np.int32)
        cv2.fillPoly(mask, [scaled.reshape(-1, 1, 2)], color=1)

    return mask.astype(bool), downsample

def save_annotation_overlay(
    slide_path: Path,
    polygons: List[np.ndarray],
    out_png: Path,
    long_edge: int = THUMB_LONG_EDGE,
) -> None:
    """
    Render a slide thumbnail with annotation mask overlaid and save as PNG.

    Layers (bottom to top):
      1. Slide RGB thumbnail
      2. Semi-transparent green fill inside annotated polygons
      3. Red polygon border outlines
      4. Text label (ROI count + coverage %)
    """
    slide   = _open_slide(slide_path)
    w0, h0  = _get_dimensions(slide)

    # Thumbnail size preserving aspect ratio
    scale   = long_edge / max(w0, h0)
    thumb_w = max(1, int(round(w0 * scale)))
    thumb_h = max(1, int(round(h0 * scale)))

    thumb_pil = _get_thumbnail(slide, thumb_w, thumb_h)

    # Convert PIL -> numpy BGR (OpenCV)
    thumb    = np.array(thumb_pil.convert("RGB"), dtype=np.uint8)
    actual_h, actual_w = thumb.shape[:2]

    # Exact scale (may differ slightly from requested size)
    scale_x = actual_w / w0
    scale_y = actual_h / h0

    # Build scaled polygons and rasterise mask
    mask_thumb   = np.zeros((actual_h, actual_w), dtype=np.uint8)
    scaled_polys = []
    for poly in polygons:
        sp = np.stack([poly[:, 0] * scale_x,
                       poly[:, 1] * scale_y], axis=1).astype(np.int32)
        scaled_polys.append(sp)
        cv2.fillPoly(mask_thumb, [sp.reshape(-1, 1, 2)], color=1)

    # BGR base
    bgr = cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)

    # --- layer 2: semi-transparent green fill ---
    fill_layer = bgr.copy()
    fill_layer[mask_thumb == 1] = OVERLAY_FILL_COLOR
    bgr = cv2.addWeighted(fill_layer, OVERLAY_FILL_ALPHA,
                          bgr,        1 - OVERLAY_FILL_ALPHA, 0)

    # --- layer 3: red polygon borders ---
    for sp in scaled_polys:
        cv2.polylines(bgr, [sp.reshape(-1, 1, 2)],
                      isClosed=True,
                      color=OVERLAY_BORDER_COLOR,
                      thickness=OVERLAY_BORDER_THICK)

    # --- layer 4: text label (top-left) ---
    n_poly   = len(polygons)
    coverage = mask_thumb.mean() * 100
    label    = f"ROIs: {n_poly}  |  Coverage: {coverage:.1f}%  |  MPP: {TARGET_MPP}  |  Tile: {TILE_SIZE}px"
    font     = cv2.FONT_HERSHEY_SIMPLEX
    fscale   = max(0.5, actual_w / 2000)
    thick    = max(1, int(fscale * 2))
    (tw, th), baseline = cv2.getTextSize(label, font, fscale, thick)
    pad = 10
    cv2.rectangle(bgr,
                  (pad, pad),
                  (pad + tw + pad, pad + th + baseline + pad),
                  (20, 20, 20), cv2.FILLED)
    cv2.putText(bgr, label,
                (pad * 2, pad + th + pad // 2),
                font, fscale, (255, 255, 255), thick, cv2.LINE_AA)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), bgr)
    print(f"  Overlay PNG: {out_png.name}  "
          f"({actual_w}x{actual_h}px  ROIs={n_poly}  coverage={coverage:.1f}%)")
# ---------------------------------------------------------------------------
# Save patch overlay
# ---------------------------------------------------------------------------
# Same tissue filter as the original 0.50 MPP extraction: white background only.
WHITE_PIXEL_THRESHOLD = 210   # pixel is background if R, G and B are all >= this
WHITE_FRACTION_MAX    = 0.80  # reject patch if background fraction is >= this


def compute_keep_mask(images: np.ndarray) -> np.ndarray:
    """Returns bool array (N,): True = tissue patch worth keeping."""
    white_fractions = np.all(images >= WHITE_PIXEL_THRESHOLD, axis=3).mean(axis=(1, 2))
    return white_fractions < WHITE_FRACTION_MAX


# ---------------------------------------------------------------------------
# HDF5 helper
# ---------------------------------------------------------------------------

def _save_batch(f: h5py.File, state: dict, images: np.ndarray, coords: np.ndarray) -> None:
    B, H, W, C = images.shape
    count = state["count"]

    if state["ds_img"] is None:
        state["ds_img"] = f.create_dataset(
            "images", shape=(0, H, W, C), maxshape=(None, H, W, C),
            chunks=(min(128, B), H, W, C), dtype=np.uint8, compression="lzf")
        state["ds_coord"] = f.create_dataset(
            "coords", shape=(0, 2), maxshape=(None, 2),
            chunks=(1024, 2), dtype=np.int64)

    new_count = count + B
    state["ds_img"].resize((new_count, H, W, C))
    state["ds_coord"].resize((new_count, 2))
    state["ds_img"][count:new_count]   = images
    state["ds_coord"][count:new_count] = coords
    state["count"] = new_count


# ---------------------------------------------------------------------------
# Stage 0 -- ROIFilterStage
#   Drops patches whose tile footprint does not overlap the annotation mask
#   by >= ROI_OVERLAP_THRESH.  Dropped patches are silently discarded.
# ---------------------------------------------------------------------------

class ROIFilterStage(Stage):
    input_type  = CollatedPatchBatch
    output_type = CollatedPatchBatch

    def __init__(
        self,
        roi_mask: np.ndarray,
        downsample: float,
        tile_size_px: int,
        overlap_thresh: float = ROI_OVERLAP_THRESH,
    ):
        self.roi_mask       = roi_mask
        self.downsample     = downsample
        self.tile_size_px   = tile_size_px
        self.overlap_thresh = overlap_thresh
        self._mask_h, self._mask_w = roi_mask.shape

    def _patch_in_roi(self, x0: int, y0: int) -> bool:
        mx0 = int(x0 / self.downsample)
        my0 = int(y0 / self.downsample)
        mx1 = int((x0 + self.tile_size_px) / self.downsample) + 1
        my1 = int((y0 + self.tile_size_px) / self.downsample) + 1

        mx0 = max(0, min(mx0, self._mask_w - 1))
        my0 = max(0, min(my0, self._mask_h - 1))
        mx1 = max(0, min(mx1, self._mask_w))
        my1 = max(0, min(my1, self._mask_h))

        if mx1 <= mx0 or my1 <= my0:
            return False

        return bool(self.roi_mask[my0:my1, mx0:mx1].mean() >= self.overlap_thresh)

    def __call__(self, it: CollatedPatchBatch) -> CollatedPatchBatch:
        for batch in it:
            patches = np.asarray(batch.patches, dtype=np.uint8)
            coords  = np.asarray(batch.coords).reshape(-1, 2).astype(np.int64)

            if patches.size == 0:
                continue

            in_roi = np.array([
                self._patch_in_roi(int(coords[i, 0]), int(coords[i, 1]))
                for i in range(len(coords))
            ])

            kept    = int(in_roi.sum())
            dropped = int((~in_roi).sum())
            if dropped:
                print(f"    ROI filter: kept={kept}  dropped={dropped} (outside annotation)")

            if not in_roi.any():
                continue

            yield CollatedPatchBatch(
                wsi_id=batch.wsi_id,
                coords=coords[in_roi],
                patches=patches[in_roi],
                use_gpu=False,
                metadata=getattr(batch, "metadata", None),
            )


# ---------------------------------------------------------------------------
# Stage 1 -- TissueFilterStage
# ---------------------------------------------------------------------------

class TissueFilterStage(Stage):
    input_type  = CollatedPatchBatch
    output_type = CollatedPatchBatch

    def __init__(self, f_rej: Optional[h5py.File], rej_state: dict):
        self.f_rej     = f_rej
        self.rej_state = rej_state

    def __call__(self, it: CollatedPatchBatch) -> CollatedPatchBatch:
        for batch in it:
            patches = np.asarray(batch.patches, dtype=np.uint8)
            coords  = np.asarray(batch.coords).reshape(-1, 2).astype(np.int64)

            if patches.size == 0:
                continue

            keep   = compute_keep_mask(patches)
            reject = ~keep

            print(f"  batch={len(patches)}  accepted={int(keep.sum())}  rejected={int(reject.sum())}")

            if reject.any() and self.f_rej is not None:
                _save_batch(self.f_rej, self.rej_state, patches[reject], coords[reject])

            if keep.any():
                yield CollatedPatchBatch(
                    wsi_id=batch.wsi_id,
                    coords=coords[keep],
                    patches=patches[keep],
                    use_gpu=False,
                    metadata=getattr(batch, "metadata", None),
                )


# ---------------------------------------------------------------------------
# Stage 2 -- CollectorStage
# ---------------------------------------------------------------------------

def coord_sha256(coords: np.ndarray) -> str:
    arr = np.ascontiguousarray(coords.astype("<i8", copy=False))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def get_native_mpp(slide: fastslide.FastSlide, fallback: float) -> float:
    props = slide.properties if hasattr(slide, "properties") else {}
    for key in ("mpp_x", "openslide.mpp-x"):
        value = props.get(key)
        if value is None:
            continue
        try:
            mpp = float(value)
            if math.isfinite(mpp) and mpp > 0:
                return mpp
        except (TypeError, ValueError):
            pass
    return fallback


def level_downsamples(slide: fastslide.FastSlide) -> list[float]:
    width0, _ = slide.level_dimensions[0]
    values = []
    for width, _ in slide.level_dimensions:
        values.append(float(width0) / float(width))
    return values


def select_level(slide: fastslide.FastSlide, native_mpp: float, target_mpp: float) -> int:
    """Choose pyramid level closest to requested context MPP."""
    ds = level_downsamples(slide)
    return min(range(len(ds)), key=lambda i: abs(math.log((native_mpp * ds[i]) / target_mpp)))


def rgba_to_rgb_white(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return np.repeat(arr[..., None], 3, axis=-1).astype(np.uint8)
    if arr.shape[-1] == 4:
        rgb = arr[..., :3].astype(np.float32)
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        return np.clip(rgb * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    return np.asarray(arr[..., :3], dtype=np.uint8)


def read_centered_context(
    slide: fastslide.FastSlide,
    center_x_um: float,
    center_y_um: float,
    context_mpp: float,
    output_size: int,
    native_mpp: float,
) -> np.ndarray:
    """Read a centre-aligned physical FOV, padding outside WSI with white."""
    level = select_level(slide, native_mpp, context_mpp)
    downsamples = level_downsamples(slide)
    ds = downsamples[level]
    level_mpp = native_mpp * ds

    fov_um = output_size * context_mpp
    read_size = max(1, int(round(fov_um / level_mpp)))

    # FastSlide (unlike OpenSlide) expects ``location`` in the coordinate
    # system of the requested pyramid level.  Convert the physical centre
    # directly to that level before clipping and calling read_region.
    center_x_level = center_x_um / level_mpp
    center_y_level = center_y_um / level_mpp
    x0_level = int(round(center_x_level - 0.5 * read_size))
    y0_level = int(round(center_y_level - 0.5 * read_size))

    width_level, height_level = slide.level_dimensions[level]
    offset_x = max(0, -x0_level)
    offset_y = max(0, -y0_level)
    valid_x0 = max(0, x0_level)
    valid_y0 = max(0, y0_level)
    valid_w = min(read_size - offset_x, max(0, width_level - valid_x0))
    valid_h = min(read_size - offset_y, max(0, height_level - valid_y0))

    canvas = np.full((read_size, read_size, 3), 255, dtype=np.uint8)
    if valid_w > 0 and valid_h > 0:
        region = slide.read_region(
            location=(valid_x0, valid_y0),
            level=level,
            size=(valid_w, valid_h),
        )
        pixels = region.numpy() if hasattr(region, "numpy") else np.asarray(region)
        pixels = rgba_to_rgb_white(pixels)
        paste_h = min(valid_h, pixels.shape[0], read_size - offset_y)
        paste_w = min(valid_w, pixels.shape[1], read_size - offset_x)
        canvas[offset_y:offset_y + paste_h, offset_x:offset_x + paste_w] = pixels[:paste_h, :paste_w]

    if read_size != output_size:
        canvas = np.asarray(
            Image.fromarray(canvas).resize((output_size, output_size), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    return np.ascontiguousarray(canvas)


def reinhard_batch(patches: np.ndarray, coords: np.ndarray, wsi_id: str) -> np.ndarray:
    """Apply the same package normalizer used by the original patching pipeline."""
    batch = CollatedPatchBatch(
        wsi_id=wsi_id,
        coords=coords,
        patches=patches,
        use_gpu=False,
        # ReinhardNormalizer reads execution settings from batch metadata in
        # the installed wsi_patching release.  PatchExtractor normally adds
        # this field; here we construct the batch ourselves, so add it
        # explicitly as well as setting the dataclass field above.
        metadata={"use_gpu": False},
    )
    # The normal pipeline injects execution context into every Stage through
    # Pipeline.then().  We invoke this stage directly, so provide the same
    # context explicitly.  ReinhardNormalizer.__call__ reads
    # self.ctx["use_gpu"] (not batch.metadata["use_gpu"]).
    normalizer = ReinhardNormalizer()
    normalizer.attach_context(PipelineContext(use_gpu=False))
    result = list(normalizer(iter([batch])))
    if len(result) != 1:
        raise RuntimeError(f"ReinhardNormalizer returned {len(result)} batches, expected 1")
    normalized = np.asarray(result[0].patches, dtype=np.uint8)
    if normalized.shape != patches.shape:
        raise RuntimeError(
            f"Normalizer changed shape from {patches.shape} to {normalized.shape}"
        )
    return normalized


def save_qc_montage(
    path: Path,
    fine_images: np.ndarray,
    context_images: dict[float, np.ndarray],
    coords: np.ndarray,
    max_examples: int,
) -> None:
    n = len(coords)
    if n == 0 or max_examples <= 0:
        return
    idx = np.unique(np.linspace(0, n - 1, min(max_examples, n), dtype=int))
    labels = ["Fine 0.5 mpp"] + [f"Context {s:g} mpp" for s in sorted(context_images)]
    cell = 224
    header = 36
    montage = Image.new("RGB", (cell * len(labels), header + cell * len(idx)), "white")
    draw = ImageDraw.Draw(montage)
    for col, label in enumerate(labels):
        draw.text((col * cell + 8, 10), label, fill="black")
    for row, i in enumerate(idx):
        images = [fine_images[i]] + [context_images[s][i] for s in sorted(context_images)]
        for col, arr in enumerate(images):
            montage.paste(Image.fromarray(arr), (col * cell, header + row * cell))
        draw.text((4, header + row * cell + 4), f"#{i} ({coords[i,0]},{coords[i,1]})", fill=(255, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(path, quality=92)



SCALES = (TARGET_MPP, 1.0, 2.0)
CONTEXT_BATCH_SIZE = 32


class MultiscaleCollector(Stage):
    """Collect normalized fine patches and context in the original row order."""

    input_type = CollatedPatchBatch
    output_type = CollatedPatchBatch

    def __init__(self, slide, slide_id, handles):
        self.slide = slide
        self.slide_id = slide_id
        self.native_mpp = get_native_mpp(slide, FALLBACK_MPP)
        self.handles = handles
        self.states = {
            scale: {"ds_img": None, "ds_coord": None, "count": 0}
            for scale in SCALES
        }
        self.pending = np.empty((0, 2), dtype=np.int64)

    def write_context(self, coords):
        for scale in SCALES[1:]:
            patches = np.stack([
                read_centered_context(
                    self.slide,
                    (float(x) + TILE_SIZE / 2) * TARGET_MPP,
                    (float(y) + TILE_SIZE / 2) * TARGET_MPP,
                    scale,
                    TILE_SIZE,
                    self.native_mpp,
                )
                for x, y in coords
            ])
            images = reinhard_batch(patches, coords, self.slide_id)
            _save_batch(self.handles[scale], self.states[scale], images, coords)

    def __call__(self, it: CollatedPatchBatch) -> CollatedPatchBatch:
        for batch in it:
            images = np.asarray(batch.patches, dtype=np.uint8)
            coords = np.asarray(batch.coords).reshape(-1, 2).astype(np.int64)
            if not len(images):
                continue
            if images.shape != (len(coords), TILE_SIZE, TILE_SIZE, 3):
                raise ValueError(f"Unexpected fine patch shape: {images.shape}")
            _save_batch(self.handles[TARGET_MPP], self.states[TARGET_MPP], images, coords)
            # Preserve the old context extractor's batches of 32 even when
            # accepted fine batches have different sizes after filtering.
            self.pending = np.concatenate((self.pending, coords), axis=0)
            while len(self.pending) >= CONTEXT_BATCH_SIZE:
                self.write_context(self.pending[:CONTEXT_BATCH_SIZE])
                self.pending = self.pending[CONTEXT_BATCH_SIZE:]
            yield batch

    def finish(self):
        if len(self.pending):
            self.write_context(self.pending)
            self.pending = np.empty((0, 2), dtype=np.int64)


def source_signature(slide_path, annotation_path, args):
    def describe(path):
        if path is None:
            return None
        stat = path.stat()
        return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]

    return json.dumps([describe(slide_path), describe(annotation_path),
                       args.require_annotation, args.save_rejected, args.qc_examples])


def outputs_complete(paths, signature):
    """Require a complete, matching generation at every scale."""
    try:
        with ExitStack() as stack:
            handles = {s: stack.enter_context(h5py.File(p, "r")) for s, p in paths.items()}
            fine = handles[TARGET_MPP]
            coordinates = fine["coords"][:]
            count = len(coordinates)
            digest = coord_sha256(coordinates)
            generation = fine.attrs["generation"]
            return count > 0 and all(
                bool(f.attrs.get("complete", False))
                and f.attrs.get("generation") == generation
                and f.attrs.get("source_signature") == signature
                and f.attrs.get("target_mpp") == scale
                and f.attrs.get("coord_sha256") == digest
                and f["images"].shape == (count, TILE_SIZE, TILE_SIZE, 3)
                and f["coords"].shape == (count, 2)
                and np.array_equal(f["coords"][:], coordinates)
                for scale, f in handles.items()
            )
    except (OSError, KeyError, ValueError, TypeError):
        return False


def patch_slide(slide_path, annotation_path, paths, args, signature):
    polygons = load_annotation_polygons(annotation_path) if annotation_path else []
    if not polygons:
        if args.require_annotation:
            raise ValueError("No usable ROI annotation. --require-annotation is enabled.")
        print("  WARNING: No usable ROI annotation; processing whole slide.")

    slide = _open_slide(slide_path)
    generation = uuid.uuid4().hex
    temporary = {}
    rejected = None
    try:
        for scale, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
            os.close(fd)
            temporary[scale] = Path(name)

        with ExitStack() as stack:
            handles = {s: stack.enter_context(h5py.File(p, "w")) for s, p in temporary.items()}
            rej_state = {"ds_img": None, "ds_coord": None, "count": 0}
            if args.save_rejected:
                rejected_path = args.output_root / "rejected_mpp_0.50" / slide_path.parent.name / (
                    slide_path.stem + "_rejected.h5"
                )
                rejected_path.parent.mkdir(parents=True, exist_ok=True)
                fd, name = tempfile.mkstemp(prefix=rejected_path.name + ".", suffix=".tmp", dir=rejected_path.parent)
                os.close(fd)
                rejected = Path(name)
                rejected_handle = stack.enter_context(h5py.File(rejected, "w"))
            else:
                rejected_handle = None

            pipe = WSIGrid(
                slides=[str(slide_path)],
                resolution=TARGET_MPP, unit="mpp",
                use_gpu=False, fallback_mode="nearest",
            ).then(PatchExtractor(tile_size=TILE_SIZE, stride=TILE_SIZE, max_batch_size=256))
            if polygons:
                mask, downsample = build_roi_mask(slide_path, polygons)
                pipe = pipe.then(ROIFilterStage(mask, downsample, TILE_SIZE))
            collector = MultiscaleCollector(slide, slide_path.stem, handles)
            pipe = (
                pipe.then(TissueFilterStage(rejected_handle, rej_state))
                .then(ReinhardNormalizer())
                .then(collector)
                .to(NumpyStreamWriter(layout="NHWC"))
            )
            for _ in pipe.stream(verbosity_level="INFO"):
                pass
            collector.finish()

            count = collector.states[TARGET_MPP]["count"]
            if count == 0:
                raise RuntimeError("No patches passed fine-scale filtering.")
            coordinates = handles[TARGET_MPP]["coords"][:]
            digest = coord_sha256(coordinates)
            for scale, f in handles.items():
                if f["images"].shape != (count, TILE_SIZE, TILE_SIZE, 3) or not np.array_equal(
                    f["coords"][:], coordinates
                ):
                    raise RuntimeError(f"Multiscale alignment failed at {scale} MPP.")
                f.attrs.update({
                    "complete": True,
                    "generation": generation,
                    "source_signature": signature,
                    "source_wsi": str(slide_path.resolve()),
                    "target_mpp": scale,
                    "fine_mpp": TARGET_MPP,
                    "tile_size_px": TILE_SIZE,
                    "native_mpp": collector.native_mpp,
                    "n_patches": count,
                    "coord_sha256": digest,
                    "coords_semantics": "top_left_in_fine_mpp_space",
                    "alignment": "same_physical_center_as_fine_patch",
                    "reinhard_normalized": True,
                    "roi_filtered": bool(polygons),
                    "annotation_file": str(annotation_path.resolve()) if annotation_path else "",
                    "roi_polygons": len(polygons),
                })
                if scale != TARGET_MPP:
                    f.attrs["context_mpp"] = scale

            if args.qc_examples:
                indices = np.unique(np.linspace(0, count - 1, min(count, args.qc_examples), dtype=int))
                qc_path = paths[TARGET_MPP].with_name(slide_path.stem + "_multiscale_qc.jpg")
                save_qc_montage(
                    qc_path, handles[TARGET_MPP]["images"][indices],
                    {s: handles[s]["images"][indices] for s in SCALES[1:]},
                    coordinates[indices], len(indices),
                )
            if polygons and args.qc_examples:
                save_annotation_overlay(
                    slide_path, polygons,
                    paths[TARGET_MPP].with_name(slide_path.stem + "_annotation_overlay.png"),
                )

        # Publish only after all handles are closed and aligned.
        # Interrupted replacement is detectable via the shared generation ID.
        for scale, path in paths.items():
            os.replace(temporary[scale], path)
        if rejected is not None:
            os.replace(rejected, rejected_path)
        print(f"  DONE: {count} aligned patches per scale")
        return count
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)
        if rejected is not None:
            rejected.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slide-root", "--slide_root", type=Path, required=True)
    parser.add_argument("--annotation-root", "--annotation_root", type=Path)
    parser.add_argument("--output-root", "--output_root", type=Path, required=True)
    parser.add_argument("--require-annotation", action="store_true",
                        help="Fail a slide if its ROI is missing or empty.")
    parser.add_argument("--save-rejected", action="store_true",
                        help="Also store tissue-rejected fine patches.")
    parser.add_argument("--qc-examples", type=int, default=12)
    parser.add_argument("--max-slides", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.qc_examples < 0 or (args.max_slides is not None and args.max_slides < 1):
        parser.error("Invalid QC or slide limit.")
    if not args.slide_root.is_dir():
        parser.error("Slide root does not exist.")
    if args.annotation_root is not None and not args.annotation_root.is_dir():
        parser.error("Annotation root does not exist.")
    if args.require_annotation and args.annotation_root is None:
        parser.error("--require-annotation needs --annotation-root.")

    slides = []
    for case in sorted(args.slide_root.iterdir()):
        if case.is_dir():
            by_stem = {}
            candidates = sorted(path for path in case.iterdir() if path.is_file())
            for ext in SLIDE_EXTENSIONS:
                for path in candidates:
                    if path.suffix.lower() == ext:
                        by_stem.setdefault(path.stem, path)
            slides.extend(by_stem.values())
    if args.max_slides is not None:
        slides = slides[:args.max_slides]
    if not slides:
        parser.error("No slides found. Expected SLIDE_ROOT/<patient>/<slide> with extensions " +
                     ", ".join(SLIDE_EXTENSIONS))

    summary = {"discovered": len(slides), "completed": 0, "skipped": 0, "failed": []}
    for i, slide_path in enumerate(slides, 1):
        print(f"[{i}/{len(slides)}] {slide_path}", flush=True)
        case = slide_path.parent.name
        annotation = (
            find_annotation_file(args.annotation_root / case, slide_path.stem)
            if args.annotation_root is not None else None
        )
        paths = {
            s: args.output_root / f"mpp_{s:.2f}" / case / (slide_path.stem + "_tiles.h5")
            for s in SCALES
        }
        try:
            signature = source_signature(slide_path, annotation, args)
            if args.require_annotation and not annotation:
                raise ValueError("Required annotation missing.")
            if not args.overwrite and outputs_complete(paths, signature):
                print("  SKIP: complete aligned outputs")
                summary["skipped"] += 1
                continue
            patch_slide(slide_path, annotation, paths, args, signature)
            summary["completed"] += 1
        except Exception as exc:
            traceback.print_exc()
            summary["failed"].append({"slide": str(slide_path), "error": str(exc)})

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "MULTISCALE_EXTRACTION_SUMMARY.json"
    fd, name = tempfile.mkstemp(prefix=summary_path.name + ".", suffix=".tmp", dir=args.output_root)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(summary, handle, indent=2)
        os.replace(name, summary_path)
    finally:
        Path(name).unlink(missing_ok=True)
    print(json.dumps(summary, indent=2))
    return 2 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())