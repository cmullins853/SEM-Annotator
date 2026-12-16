"""Files for the Results tab's download buttons, built in memory from one result.

Served by main.py's `/export/<kind>` route. No nicegui: called from a worker thread.

Kinds:
- `csv`        one row per region: MIC and min-Feret diameter (µm), area, centroid
- `annotated`  PNG of the image with each region colored, outlined and numbered as in the CSV
- `zip`        both of the above plus the summary statistics as JSON
"""
from __future__ import annotations
import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fibersight.preview import to_display
from fibersight.result_images import region_colors

KINDS = ('csv', 'annotated', 'zip')


def can_export(result) -> bool:
    return result is not None and result.diameters.success


def build(kind: str, result, image_path: str, scale_um_per_px: float) -> tuple[str, str, bytes]:
    """(filename, media type, content). Raises if the image can't be read or has changed size."""
    stem = Path(image_path).stem
    if kind == 'csv':
        return f'{stem}_measurements.csv', 'text/csv', _csv(result, image_path)
    if kind == 'annotated':
        return f'{stem}_annotated.png', 'image/png', _annotated(result, image_path)
    if kind != 'zip':
        raise ValueError(f'Unknown export: {kind}')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(f'{stem}_measurements.csv', _csv(result, image_path))
        z.writestr(f'{stem}_annotated.png', _annotated(result, image_path))
        z.writestr(f'{stem}_stats.json', _stats(result, image_path, scale_um_per_px))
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
    }, indent=2, ensure_ascii=False).encode('utf-8')


def _load_bgr(path: str) -> np.ndarray:
    with Image.open(path) as im:        # own function: Pillow memory-maps TIFFs, locking the file until `im` is freed
        return cv2.cvtColor(np.asarray(to_display(im).convert('RGB')), cv2.COLOR_RGB2BGR)


def _annotated(result, image_path: str) -> bytes:
    labels = result.segmentation.data.instance_mask
    image = _load_bgr(image_path)
    if image.shape[:2] != labels.shape:
        raise ValueError('the image file has changed since the run')

    color = region_colors(result.segmentation.data.fiber_count)[labels][..., :3]
    inside = labels > 0
    image[inside] = (image[inside].astype(np.uint16) + color[inside]) // 2      # 50% tint, as on screen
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
    ok, png = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('could not encode the PNG')
    return png.tobytes()
