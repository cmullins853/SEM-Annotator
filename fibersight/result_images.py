"""PNG renderings of a pipeline result, for the Depth map and Segmentation tabs.

Served by main.py's `/result/<kind>` route, over HTTP and not the websocket (REQ-40).
No nicegui: called from a worker thread. The encoded PNGs of the current result are
cached in memory and never written to disk (REQ-45); results are not persisted (ADR 0004).

Kinds:
- `depth`          the depth map, colorized (brighter = nearer)
- `depth_removed`  opaque where depth masking removed pixels, transparent where it kept them
- `regions`        one color per segmented region, transparent background
"""
from __future__ import annotations
import colorsys
import threading

import cv2
import numpy as np

KINDS = ('depth', 'depth_removed', 'regions')

_cache: dict = {'result': None, 'pngs': {}}   # holds the result itself, so a reused id() can't hit
_lock = threading.Lock()


def render_png(result, kind: str) -> bytes | None:
    """PNG bytes for one kind, or None when the result has no such image."""
    if result is None or kind not in KINDS:
        return None
    with _lock:
        if _cache['result'] is not result:
            _cache['result'], _cache['pngs'] = result, {}
        hit = _cache['pngs'].get(kind)
    if hit is not None:
        return hit
    image = _render(result, kind)
    if image is None:
        return None
    ok, buf = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        return None
    png = buf.tobytes()
    with _lock:
        if _cache['result'] is result:
            _cache['pngs'][kind] = png
    return png


def _render(result, kind: str) -> np.ndarray | None:
    """BGR or BGRA array for cv2.imencode."""
    if kind in ('depth', 'depth_removed'):
        d = result.depth.data if result.depth.success else None
        if d is None:
            return None
        if kind == 'depth':
            return cv2.applyColorMap(d.depth_map, cv2.COLORMAP_INFERNO)
        out = np.zeros((*d.depth_mask.shape, 4), dtype=np.uint8)
        out[d.depth_mask == 0] = (255, 255, 255, 255)     # tinted by the tab's SVG fill
        return out
    s = result.segmentation.data if result.segmentation.success else None
    if s is None:
        return None
    return region_colors(s.fiber_count)[s.instance_mask]


def region_colors(n: int) -> np.ndarray:
    """(n + 1, 4) BGRA lookup table: label 0 transparent, labels 1..n distinct opaque hues."""
    lut = np.zeros((n + 1, 4), dtype=np.uint8)
    for i in range(1, n + 1):
        r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.7, 1.0)   # golden-ratio hue steps
        lut[i] = (round(b * 255), round(g * 255), round(r * 255), 255)
    return lut
