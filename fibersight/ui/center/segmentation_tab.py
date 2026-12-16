from typing import Callable

from nicegui import ui

from fibersight.state import STATE
from fibersight.ui.center.result_view import (
    image_url, picture, placeholder, result_tab, result_url, source_line)
from fibersight.ui.center.zoom import zoom_controls


def _regions_svg(w: int, h: int, mask_only: bool) -> str:
    """Colored regions over the image, or on black with 'Mask only'."""
    backdrop = f'<rect width="{w}" height="{h}" fill="black"/>' if mask_only else ''
    return (f'{backdrop}<image href="{result_url("regions")}" width="{w}" height="{h}" '
            f'opacity="{1 if mask_only else 0.5}"/>')


def build_segmentation_tab() -> Callable[[], None]:
    """SEGMENTATION tab: each region in its own color over the image. Returns sync()."""
    prefs = {'mask_only': False}                        # this page only, kept across new results

    def paint(view: dict) -> None:
        r = STATE.result
        if r is None:
            placeholder('grain', 'Segmentation', 'Run the pipeline to segment the image')
            return
        if not r.segmentation.success:
            placeholder('error_outline', 'Segmentation did not run', r.segmentation.error or '')
            return
        s = r.segmentation.data
        h, w = s.instance_mask.shape

        with ui.row().classes('w-full items-center justify-between gap-4'):
            view['stale'] = source_line()
            ui.label(f'{s.fiber_count} region{"" if s.fiber_count == 1 else "s"}') \
                .classes('text-sm font-medium fs-text-normal fs-num') \
                .tooltip('Connected areas of the mask; crossing fibers merge into one region')
            mask_only = ui.switch('Mask only', value=prefs['mask_only']) \
                .props('color=primary dense').classes('text-sm fs-text-secondary')
            zoom_controls(view['zoom'])

        image = picture('segmentation', w, h, image_url(STATE.result_image),
                        _regions_svg(w, h, prefs['mask_only']))

        def toggle(e) -> None:
            prefs['mask_only'] = e.value
            image.content = _regions_svg(w, h, e.value)

        mask_only.on_value_change(toggle)

    return result_tab('segmentation', paint)
