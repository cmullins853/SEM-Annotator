from typing import Callable

from nicegui import ui
from fibersight.pipeline import TILE_SIZE, TILE_SIZES
from fibersight.state import STATE


def _slider_row(label: str, tip: str, field: str, show: Callable[[float], str], **limits) -> None:
    ui.label(label).classes('text-xs fs-text-secondary mt-1').tooltip(tip)
    with ui.row().classes('items-center gap-2 w-full no-wrap'):
        ui.slider(**limits).props('color=primary').classes('flex-1').bind_value(STATE, field)
        ui.label().classes('text-xs fs-mono fs-text-normal w-16 text-right') \
            .bind_text_from(STATE, field, backward=show)


def build_pipeline_settings() -> None:
    """Sidebar card: pipeline settings (Advanced mode only). Changes apply to the next run."""

    with ui.expansion('Pipeline settings', icon='tune', value=False).classes(
            'w-full fs-sidebar-card').props('dark') \
            .bind_visibility_from(STATE, 'advanced_mode'):

        with ui.column().classes('w-full gap-2'):

            # ── Depth threshold ───────────────────────────────────────────────
            ui.switch('Depth masking').props('color=primary dense') \
                .bind_value(STATE, 'use_depth').classes('text-sm fs-text-secondary') \
                .tooltip('Keep only the top fiber layer (Depth Anything V2)')

            ui.label('Depth threshold').classes('text-xs fs-text-secondary mt-2')
            ui.checkbox('Auto (Otsu)').props('color=primary dense') \
                .bind_value(STATE, 'depth_threshold_auto') \
                .bind_enabled_from(STATE, 'use_depth')

            with ui.row().classes('items-center gap-2 w-full'):
                ui.slider(min=0, max=255, step=1).props('color=primary label').classes('flex-1') \
                    .bind_value(STATE, 'depth_threshold_manual') \
                    .bind_enabled_from(STATE, 'depth_manual_enabled')
                ui.label().classes('text-xs fs-mono fs-text-normal w-8 text-right') \
                    .bind_text_from(STATE, 'depth_threshold_manual', backward=lambda v: str(int(v)))

            # ── Segmentation and measurement ──────────────────────────────────
            ui.separator().classes('my-1')
            ui.label('Segmentation and measurement').classes('text-sm fs-text-secondary')

            _slider_row('Fiber confidence', 'How sure the model must be to call a pixel fiber. '
                        'Lower finds more fiber and more false fiber.',
                        'seg_threshold', lambda v: f'{v:.2f}', min=0.05, max=0.95, step=0.05)
            _slider_row('Minimum region area', 'Regions smaller than this are dropped and not measured. '
                        'Raise it to remove specks, lower it to keep short or thin fibers.',
                        'min_area_px', lambda v: f'{int(v)} px²', min=0, max=4096, step=16)

            ui.label('Tile size').classes('text-xs fs-text-secondary mt-1') \
                .tooltip(f'The model was trained on {TILE_SIZE} px tiles, and other sizes can fail: on some test '
                         'images it called everything fiber. Check the Segmentation tab after changing this.')
            ui.select({s: f'{s} px' + (' (as trained)' if s == TILE_SIZE else '') for s in TILE_SIZES}) \
                .props('dense outlined options-dense').classes('w-full').bind_value(STATE, 'tile_size')
            _slider_row('Tile overlap', 'More overlap hides tile seams but takes longer.',
                        'tile_overlap_pct', lambda v: f'{int(v)}%', min=0, max=50, step=5)

            ui.button('Reset to defaults', on_click=STATE.reset_segmentation_settings, color=None) \
                .props('flat dense no-caps size=sm').classes('fs-btn-icon self-end')
