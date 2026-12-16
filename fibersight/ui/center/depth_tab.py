from typing import Callable

from nicegui import ui

from fibersight.state import STATE
from fibersight.ui.center.result_view import (
    image_url, picture, placeholder, result_tab, result_url, source_line)
from fibersight.ui.center.zoom import zoom_controls
from fibersight.ui.theme import ROI_COLOR


def _removed_svg(w: int, h: int) -> str:
    """Tint the pixels depth masking removed, in the ROI exclusion color: the `depth_removed`
    rendering is white where removed and transparent where kept, used as a luminance mask."""
    return (f'<defs><mask id="fs-depth-removed" maskUnits="userSpaceOnUse" x="0" y="0" '
            f'width="{w}" height="{h}"><image href="{result_url("depth_removed")}" '
            f'width="{w}" height="{h}"/></mask></defs>'
            f'<rect width="{w}" height="{h}" fill="{ROI_COLOR}" opacity="0.45" '
            f'mask="url(#fs-depth-removed)"/>')


def build_depth_tab() -> Callable[[], None]:
    """DEPTH MAP tab: the image (removed pixels tinted) beside the depth map,
    zooming and scrolling together. Returns sync()."""
    prefs = {'show_removed': True}                      # this page only, kept across new results

    def paint(view: dict) -> None:
        r = STATE.result
        if r is None:
            placeholder('layers', 'Depth map', 'Run the pipeline to generate a depth map')
            return
        if r.depth.skipped:
            placeholder('layers', 'Depth masking was off for this run',
                        'Turn on Depth masking in Pipeline settings and run again')
            return
        if not r.depth.success:
            placeholder('error_outline', 'The depth stage failed', r.depth.error or '')
            return
        d = r.depth.data
        h, w = d.depth_map.shape

        with ui.row().classes('w-full items-center justify-between gap-4'):
            view['stale'] = source_line()
            ui.label(f'Threshold {d.threshold_value} · {d.depth_mask.mean():.0%} of pixels kept') \
                .classes('text-sm fs-text-secondary fs-num')
            show = ui.switch('Show removed pixels', value=prefs['show_removed']) \
                .props('color=primary dense').classes('text-sm fs-text-secondary')
            zoom_controls(view['zoom'])

        with ui.element('div').classes('w-full grid grid-cols-1 lg:grid-cols-2 gap-3'):
            with ui.column().classes('gap-1'):
                ui.label('Image').classes('text-xs fs-text-muted')
                image = picture('depth', w, h, image_url(STATE.result_image),
                                _removed_svg(w, h) if prefs['show_removed'] else '')
            with ui.column().classes('gap-1'):
                ui.label('Depth (brighter is nearer)').classes('text-xs fs-text-muted')
                picture('depth', w, h, result_url('depth'))

        def toggle(e) -> None:
            prefs['show_removed'] = e.value
            image.content = _removed_svg(w, h) if e.value else ''

        show.on_value_change(toggle)

    return result_tab('depth', paint)
