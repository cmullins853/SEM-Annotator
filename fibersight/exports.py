"""Files for the Results tab's download buttons, built in memory from one result.

Served by main.py's `/export/<kind>` route. No UI calls: runs in a worker thread.

Kinds:
- `csv`        one row per region: MIC and min-Feret diameter (µm), area, centroid
- `annotated`  PNG of the image with each region colored, outlined and numbered as in the CSV
- `zip`        both of the above, the summary statistics as JSON, and every picture the Depth
               map and Segmentation tabs can show (no depth pictures if masking was off)
"""
from __future__ import annotations
import csv
import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fibersight.preview import to_display
from fibersight.result_images import region_colors, render_png
from fibersight.ui.theme import ROI_COLOR

KINDS = ('csv', 'annotated', 'zip')


def can_export(result) -> bool:
    return result is not None and result.diameters.success


def build(kind: str, result, image_path: str, scale_um_per_px: float) -> tuple[str, str, bytes]:
    """(filename, media type, content). Raises if the image can't be read or has changed size."""
    stem = Path(image_path).stem
    if kind == 'csv':
        return f'{stem}_measurements.csv', 'text/csv', _csv(result, image_path)
    if kind == 'annotated':
        return f'{stem}_annotated.png', 'image/png', _annotated(result, _load_bgr(result, image_path))
    if kind != 'zip':
        raise ValueError(f'Unknown export: {kind}')
    image = _load_bgr(result, image_path)
    files = {
        'measurements.csv': _csv(result, image_path),
        'stats.json': _stats(result, image_path, scale_um_per_px),
        'annotated.png': _annotated(result, image),
        **_tab_pictures(result, image),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:                # stored: PNGs are already compressed
        for name, data in files.items():
            z.writestr(f'{stem}_{name}', data)
    return f'{stem}_fibersight.zip', 'application/zip', buf.getvalue()


def _csv(result, image_path: str) -> bytes:
    out = io.StringIO(newline='')
    w = csv.writer(out)
    w.writerow(['image', 'region_id', 'mic_diameter_um', 'min_feret_diameter_um', 'area_um2',
                'centroid_x_px', 'centroid_y_px'])
    for f in result.diameters.data.fibers:
        w.writerow([Path(image_path).name, f.fiber_id, f.diameter_um, f.min_feret_um, f.area_um2,
                    f.centroid_x_px, f.centroid_y_px])
    return out.getvalue().encode('utf-8')


def _stats(result, image_path: str, scale_um_per_px: float) -> bytes:
    d = result.diameters.data
    return json.dumps({
        'image': Path(image_path).name,
        'scale_um_per_px': scale_um_per_px,
        'regions_measured': len(d.fibers),
        'mean_mic_diameter_um': d.mean_diameter,
        'median_mic_diameter_um': d.median_diameter,
        'std_mic_diameter_um': d.std_diameter,
        'settings': asdict(result.config) if result.config else None,
        'depth_threshold_applied': result.depth.data.threshold_value if result.depth.data else None,
    }, indent=2, ensure_ascii=False).encode('utf-8')


def _read_bgr(path: str) -> np.ndarray:
    with Image.open(path) as im:        # own function: Pillow memory-maps TIFFs, locking the file until `im` is freed
        return cv2.cvtColor(np.asarray(to_display(im).convert('RGB')), cv2.COLOR_RGB2BGR)


def _load_bgr(result, path: str) -> np.ndarray:
    image = _read_bgr(path)
    if image.shape[:2] != result.segmentation.data.instance_mask.shape:
        raise ValueError('the image file has changed since the run')
    return image


def _png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('could not encode the PNG')
    return buf.tobytes()


def _tint(image: np.ndarray, where: np.ndarray, color: np.ndarray, opacity: float) -> np.ndarray:
    """A copy of `image` with `color` (one BGR color, or one per pixel) blended in at `where`."""
    out = image.copy()
    c = color[where] if color.ndim == 3 else color
    out[where] = np.round(image[where] * (1 - opacity) + c * opacity).astype(np.uint8)
    return out


def _region_colors(result) -> np.ndarray:
    """(H, W, 3) BGR, each region in its tab color on black."""
    s = result.segmentation.data
    return region_colors(s.fiber_count)[s.instance_mask][..., :3]


def _tab_pictures(result, image: np.ndarray) -> dict[str, bytes]:
    """What the Depth map and Segmentation tabs show, with their switches on and off. Opacities
    match the SVG overlays in ui/center/depth_tab.py and segmentation_tab.py."""
    out = {'image.png': _png(image)}
    if result.depth.data is not None:
        removed = result.depth.data.depth_mask == 0
        roi_bgr = np.array([int(ROI_COLOR[i:i + 2], 16) for i in (5, 3, 1)])
        out['depth_map.png'] = render_png(result, 'depth')
        out['removed_pixels.png'] = _png(_tint(image, removed, roi_bgr, 0.45))
    colors = _region_colors(result)
    out['segmentation.png'] = _png(_tint(image, result.segmentation.data.instance_mask > 0, colors, 0.5))
    out['segmentation_mask.png'] = _png(colors)
    return out


def _annotated(result, image: np.ndarray) -> bytes:
    labels = result.segmentation.data.instance_mask
    color, inside = _region_colors(result), labels > 0
    image = _tint(image, inside, color, 0.5)
    edge = inside & (cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    image[edge] = color[edge]

    size = max(0.5, max(labels.shape) / 2500)                                   # readable at any resolution
    thick = max(1, round(size * 1.5))
    for f in result.diameters.data.fibers:
        text = str(f.fiber_id)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
        at = (round(f.centroid_x_px - tw / 2), round(f.centroid_y_px + th / 2))
        cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick, cv2.LINE_AA)
    return _png(image)
