"""Pieces shared by the Depth map and Segmentation tabs.

Both tabs show the last result (`STATE.result`) over the image it came from
(`STATE.result_image`). Pixels come over HTTP: the image from `/image`, the renderings
from `/result/<kind>` (main.py, fibersight/result_images.py), never the websocket (REQ-40).
The browser only fetches them when the tab is opened (REQ-41).
"""
import os
import urllib.parse
from typing import Callable

from nicegui import ui

from fibersight.state import STATE
from fibersight.ui.center.zoom import reset_zoom, zoom_frame, zoom_state


def image_url(path: str) -> str:
    return f'/image?path={urllib.parse.quote(path)}'


def result_url(kind: str) -> str:
    return f'/result/{kind}?gen={STATE.generation}'      # new run, new URL: no stale browser cache


def placeholder(icon: str, title: str, text: str) -> None:
    with ui.column().classes('w-full items-center justify-center gap-2 h-96'):
        ui.icon(icon, size='32px').classes('fs-text-muted')
        ui.label(title).classes('text-base font-medium fs-text-normal')
        ui.label(text).classes('fs-text-secondary text-sm text-center max-w-xl')


def source_line() -> ui.label:
    """'From <image>' plus an amber note, returned, that the tab shows when another image is
    selected (the result belongs to the image it ran on, BUGS.md B-04)."""
    with ui.row().classes('items-center gap-2'):
        ui.label(f'From {os.path.basename(STATE.result_image)}').classes('text-sm fs-text-secondary fs-mono')
        return ui.label('not the selected image').classes('text-xs fs-text-warn')


def picture(group: str, w: int, h: int, source: str, content: str = '') -> ui.interactive_image:
    """A w x h image with an SVG overlay in image-pixel coordinates, in a zoomable frame.
    Pictures with the same group zoom and scroll together (zoom.py)."""
    with zoom_frame(group, w, h):
        return ui.interactive_image(source, content=content).classes('fs-zoom-img')


def result_tab(group: str, paint: Callable[[dict], None]) -> Callable[[], None]:
    """Build a tab whose content `paint(view)` rebuilds when a new result lands.
    `paint` may store the 'not the selected image' label in view['stale'] and shows
    `zoom_controls(view['zoom'])` for the pictures in zoom group `group`. Returns sync()."""
    view: dict = {'key': None, 'stale': None, 'image': None, 'zoom': zoom_state(group)}
    content = ui.column().classes('w-full gap-3 py-2')

    def sync() -> None:
        key = (STATE.generation, id(STATE.result))
        if key != view['key']:                          # REQ-13: rebuild only on a new result
            view['key'], view['stale'] = key, None
            if view['image'] not in (None, STATE.result_image):     # a re-run on one image keeps the zoom
                reset_zoom(group)
            view['image'] = STATE.result_image or None
            content.clear()
            with content:
                paint(view)
        if view['stale'] is not None:
            view['stale'].set_visibility(STATE.result_image != STATE.selected_image_path)

    return sync
