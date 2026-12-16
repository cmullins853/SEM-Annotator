"""THE seam between the GUI and the ML code. Everything the GUI knows about models is here.

`run_pipeline` runs three stages on one image (docs/SPEC.md §6):

1. depth         Depth Anything V2 -> depth map -> threshold (Otsu or manual) -> top-layer
                 mask. Optional (`config.use_depth`); the bottom ROI crop always applies.
2. segmentation  SHF segmentation model (`ml.infer_images.predict_segmentation`) on the original
                 pixels, in overlapping tiles blended together -> threshold -> keep the top
                 layer -> clean up specks -> one region per connected area. The depth mask goes
                 on the model's output, never its input (ADR 0005).
3. diameters     Per region: MIC and min-Feret diameter, in µm.

Rules for whatever goes in here:
- It runs in a worker thread (asyncio.to_thread): no `nicegui` imports, no UI.
- Report progress only through `on_stage_complete`; the GUI turns it into log + progress.
- Fail by raising, or by returning a StageResult(success=False, error='message naming the problem').
- Load models once (module-level cache), not per call.

torch and the `ml` package are imported lazily (they are base dependencies, but loading
them is slow), so the GUI starts fast; a broken install fails the run with a message.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable, Generic, TypeVar
import numpy as np

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / 'weights'
DEPTH_MODEL_PATH = WEIGHTS_DIR / 'depth_anything_v2_small'
SEG_MODEL_PATH = WEIGHTS_DIR / 'fiber_segmentation'

STAGES = ('depth', 'segmentation', 'diameters')   # order of on_stage_complete calls

# Segmentation / measurement defaults; the user can change them in Pipeline settings
SEG_THRESHOLD = 0.5         # probability -> foreground
MIN_AREA_PX = 256           # drop regions smaller than this (px²): one 16 x 16 model patch
TILE_SIZE = 1024            # px; what the model was trained on. Larger images are tiled
TILE_SIZES = (512, 768, 1024, 1536, 2048)
TILE_OVERLAP_PCT = 50       # % of the tile size shared by neighboring tiles

HOLE_FILL_PX = 256          # fill gaps in the mask smaller than one model patch (px²)

T = TypeVar('T')


def weights_present() -> bool:
    """Checked once at startup; the GUI disables Run and shows a banner if False."""
    return all(p.is_dir() and any(p.iterdir()) for p in (DEPTH_MODEL_PATH, SEG_MODEL_PATH))


@dataclass
class StageResult(Generic[T]):
    success: bool
    data: T | None = None
    error: str | None = None
    duration_sec: float = 0.0
    skipped: bool = False       # stage turned off by config (success=True, data=None)


@dataclass
class DepthOutput:
    depth_map: np.ndarray       # uint8, same size as input (0 in the cropped strip)
    depth_mask: np.ndarray      # uint8 0/1, top layer kept for segmentation
    threshold_value: int        # threshold actually applied (Otsu or manual)


@dataclass
class SegmentationOutput:
    instance_mask: np.ndarray   # int32, 0=bg, 1..N = regions (connected areas; holes stay 0)
    fiber_count: int            # N regions; crossing fibers merge into one region
    prob_map: np.ndarray        # float32 0..1, same size as input; model output before the depth mask


@dataclass
class FiberMeasurement:
    fiber_id: int               # region id, matches instance_mask labels
    diameter_um: float          # MIC (maximum inscribed circle) diameter
    min_feret_um: float         # minimum Feret (caliper) width
    area_um2: float
    centroid_x_px: float
    centroid_y_px: float


@dataclass
class DiameterOutput:
    fibers: list[FiberMeasurement]
    mean_diameter: float        # MIC, µm
    std_diameter: float
    median_diameter: float


@dataclass
class PipelineConfig:
    use_depth: bool = True
    depth_threshold_auto: bool = True
    depth_threshold_manual: int = 80
    roi_crop_bottom_pct: float = 0.0
    seg_threshold: float = SEG_THRESHOLD
    min_area_px: float = MIN_AREA_PX
    tile_size: int = TILE_SIZE
    tile_overlap_pct: float = TILE_OVERLAP_PCT


@dataclass
class PipelineResult:
    depth: StageResult[DepthOutput]
    segmentation: StageResult[SegmentationOutput]
    diameters: StageResult[DiameterOutput]
    config: PipelineConfig | None = None        # the settings it ran with, for the exports

    @property
    def fully_successful(self) -> bool:
        return self.depth.success and self.segmentation.success and self.diameters.success


# ── Model cache (loaded once, shared by all runs) ──────────────────────────────

_models: dict[str, Any] = {}
_models_lock = threading.Lock()


def _require_inference_packages() -> None:
    try:
        import torch  # noqa: F401
        import timm  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f'Inference packages missing ({exc.name}). Run: uv sync') from exc


def _find_seg_checkpoint(root: Path = SEG_MODEL_PATH) -> Path:
    """The one checkpoint under `root`, preferring best_model files. Several candidates at
    the same preference level is an error: picking one silently could run the wrong model."""
    if root.is_file():
        return root
    for pattern in ('**/best_model_*.pth', '**/best_model.pth', '**/*.pth', '**/*.pt'):
        found = sorted(root.glob(pattern))
        if len(found) > 1:
            names = ', '.join(str(p.relative_to(root)) for p in found)
            raise RuntimeError(f'Several segmentation checkpoints under {root} ({names}); keep only one')
        if found:
            return found[0]
    raise FileNotFoundError(f'No segmentation checkpoint (*.pth) under {root}')


def _seg_model():
    with _models_lock:
        if 'seg' not in _models:
            _require_inference_packages()
            from ml.infer_images import load_shf_checkpoint
            loaded = load_shf_checkpoint(_find_seg_checkpoint(), device='auto', task='segmentation')
            if loaded.task != 'segmentation':
                raise RuntimeError(f'Checkpoint is a {loaded.task} model, not segmentation')
            _models['seg'] = loaded
        return _models['seg']


def _depth_model():
    with _models_lock:
        if 'depth' not in _models:
            _require_inference_packages()
            from scripts.depth_anything_remover import DepthAnythingPredictor
            if not DEPTH_MODEL_PATH.is_dir():
                raise FileNotFoundError(f'Depth model folder missing: {DEPTH_MODEL_PATH}')
            _models['depth'] = DepthAnythingPredictor(model_id=str(DEPTH_MODEL_PATH))
        return _models['depth']


# ── Stages ─────────────────────────────────────────────────────────────────────

def crop_row(height: int, crop_pct: float) -> int:
    """First excluded row of the bottom ROI crop (== height when nothing is cropped)."""
    if crop_pct <= 0:
        return height
    return max(1, int(round(height * (1.0 - crop_pct / 100.0))))   # round: a dragged row survives the % trip


def _stage_depth(image_rgb: np.ndarray, crop_y: int, config: PipelineConfig) -> DepthOutput:
    import cv2
    h, w = image_rgb.shape[:2]
    top = image_rgb[:crop_y]
    depth_top = _depth_model().predict(cv2.cvtColor(top, cv2.COLOR_RGB2BGR))   # uint8 0..255
    if config.depth_threshold_auto:
        t, _ = cv2.threshold(depth_top, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        threshold = int(t)
    else:
        threshold = int(config.depth_threshold_manual)
    depth_map = np.zeros((h, w), dtype=np.uint8)
    depth_map[:crop_y] = depth_top
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:crop_y] = (depth_top > threshold)          # nearer = brighter: keep the top layer
    return DepthOutput(depth_map=depth_map, depth_mask=mask, threshold_value=threshold)


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    return [*range(0, length - tile, tile - overlap), length - tile]


def _predict_tiled(image_rgb: np.ndarray, tile: int, overlap: int) -> np.ndarray:
    """Fiber probability per pixel. Tiles fade out toward their edges, so where neighbors
    disagree the result changes gradually instead of in a straight cut (a tile seam).
    Sides shorter than a tile are mirrored out to one, because the model would otherwise
    stretch the tile to a square and change the fiber widths it sees."""
    import cv2
    from ml.infer_images import predict_segmentation
    height, width = image_rgb.shape[:2]
    image_rgb = cv2.copyMakeBorder(image_rgb, 0, max(0, tile - height), 0, max(0, tile - width),
                                   cv2.BORDER_REFLECT_101)
    h, w = image_rgb.shape[:2]
    total, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    side = (np.hanning(tile + 2)[1:-1] + 1e-3).astype(np.float32)    # ~0 at the ends, 1 in the middle
    fade = np.outer(side, side)
    for y in _tile_starts(h, tile, overlap):
        for x in _tile_starts(w, tile, overlap):
            box = np.s_[y:y + tile, x:x + tile]
            total[box] += predict_segmentation(image_rgb[box], _seg_model())['prob_map'] * fade
            weight[box] += fade
    return (total / weight)[:height, :width]


def _label_regions(mask: np.ndarray, min_area: float) -> tuple[np.ndarray, int]:
    """(int32 labels 1..N, N). Fills gaps under HOLE_FILL_PX, then drops regions under min_area."""
    import cv2
    mask = mask.astype(np.uint8)
    _, gaps, stats, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    fill = stats[:, cv2.CC_STAT_AREA] < HOLE_FILL_PX
    fill[0] = False                                   # label 0 is the fiber itself
    mask[fill[gaps]] = 1
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(min_area, 1)
    keep[0] = False
    renumber = np.where(keep, np.cumsum(keep), 0).astype(np.int32)
    return renumber[labels], int(keep.sum())


def _stage_segmentation(image_rgb: np.ndarray, crop_y: int, depth_mask: np.ndarray | None,
                        config: PipelineConfig) -> SegmentationOutput:
    prob = np.zeros(image_rgb.shape[:2], dtype=np.float32)
    labels = np.zeros(image_rgb.shape[:2], dtype=np.int32)
    overlap = int(config.tile_size * min(max(config.tile_overlap_pct, 0), 50) / 100)
    prob[:crop_y] = _predict_tiled(image_rgb[:crop_y], config.tile_size, overlap)
    fiber = prob[:crop_y] >= config.seg_threshold
    if depth_mask is not None:
        fiber &= depth_mask[:crop_y] > 0
    labels[:crop_y], count = _label_regions(fiber, config.min_area_px)
    return SegmentationOutput(instance_mask=labels, fiber_count=count, prob_map=prob)


def _stage_diameters(labels: np.ndarray, scale_um_per_px: float) -> DiameterOutput:
    import cv2
    from ml.sam_polygon_diameters import min_feret_metrics
    mask = (labels > 0).astype(np.uint8)
    count, parts, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:                                     # 0 is the background
        raise ValueError('No fiber regions found to measure')
    # Distance to the nearest non-fiber pixel, holes included; the image edge counts as non-fiber.
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    fibers = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        box = np.s_[y:y + h, x:x + w]
        inside = parts[box] == i
        outlines, _ = cv2.findContours(inside.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        min_feret, _ = min_feret_metrics(cv2.convexHull(outlines[0]).reshape(-1, 2))
        fibers.append(FiberMeasurement(
            fiber_id=int(labels[box][inside][0]),
            diameter_um=2.0 * float(distance[box][inside].max()) * scale_um_per_px,
            min_feret_um=min_feret * scale_um_per_px,
            area_um2=float(area) * scale_um_per_px ** 2,
            centroid_x_px=float(centroids[i][0]),
            centroid_y_px=float(centroids[i][1]),
        ))
    fibers.sort(key=lambda f: f.fiber_id)
    d = np.array([f.diameter_um for f in fibers], dtype=np.float64)
    return DiameterOutput(
        fibers=fibers,
        mean_diameter=float(d.mean()),
        std_diameter=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        median_diameter=float(np.median(d)),
    )


def _timed(fn: Callable[[], T]) -> StageResult[T]:
    t0 = time.perf_counter()
    try:
        data = fn()
    except Exception as exc:                          # stage failure is data, not a crash
        return StageResult(success=False, error=f'{type(exc).__name__}: {exc}',
                           duration_sec=time.perf_counter() - t0)
    return StageResult(success=True, data=data, duration_sec=time.perf_counter() - t0)


def _blocked(stage: str) -> StageResult:
    return StageResult(success=False, error=f'not run, {stage} failed')


# ── Entry point ────────────────────────────────────────────────────────────────

def run_pipeline(
    image_path: str,
    scale_um_per_px: float,
    config: PipelineConfig,
    on_stage_complete: Callable[[str, StageResult], None] | None = None,
) -> PipelineResult:
    def report(name: str, res: StageResult) -> StageResult:
        if on_stage_complete:
            on_stage_complete(name, res)
        return res

    if not scale_um_per_px or scale_um_per_px <= 0:
        raise ValueError('Scale (µm/px) must be calibrated before running')
    _require_inference_packages()
    from ml.sam_infer_diameters import load_image_rgb

    image_rgb = load_image_rgb(image_path)              # uint8 RGB, 16-bit TIFF rescaled
    crop_y = crop_row(image_rgb.shape[0], config.roi_crop_bottom_pct)

    # 1. depth
    if config.use_depth:
        depth = report('depth', _timed(lambda: _stage_depth(image_rgb, crop_y, config)))
    else:
        depth = report('depth', StageResult(success=True, skipped=True))
    if not depth.success:
        return PipelineResult(depth, report('segmentation', _blocked('depth')),
                              report('diameters', _blocked('depth')), config)
    depth_mask = depth.data.depth_mask if depth.data is not None else None

    # 2. segmentation
    segmentation = report('segmentation', _timed(
        lambda: _stage_segmentation(image_rgb, crop_y, depth_mask, config)))
    if not segmentation.success:
        return PipelineResult(depth, segmentation, report('diameters', _blocked('segmentation')), config)

    # 3. diameters
    diameters = report('diameters', _timed(
        lambda: _stage_diameters(segmentation.data.instance_mask, scale_um_per_px)))
    return PipelineResult(depth, segmentation, diameters, config)
