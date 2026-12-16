import os

from nicegui import ui

from fibersight.exports import can_export
from fibersight.state import STATE


def _stat(result, key: str) -> str:
    d = result.diameters.data if result is not None and result.diameters.success else None
    if d is None:
        return '—'
    if key == 'count':
        return str(len(d.fibers))
    return f'{getattr(d, f"{key}_diameter"):.2f} µm'


def _download(kind: str) -> None:
    if kind != 'csv' and not os.path.isfile(STATE.result_image):     # the CSV doesn't need the pixels
        ui.notify(f'Image not found: {STATE.result_image}', type='negative')
        return
    ui.download.from_url(f'/export/{kind}')


def build_results_tab() -> None:
    """RESULTS tab — summary stats + histogram placeholder + export buttons."""

    with ui.column().classes('w-full gap-4 py-2'):

        # ── Summary stat cards (rebind when STATE.result is replaced) ──────────
        with ui.element('div').classes('w-full grid grid-cols-2 lg:grid-cols-4 gap-3'):
            for key, title in [
                ('mean', 'Mean diameter (MIC)'),
                ('median', 'Median diameter (MIC)'),
                ('std', 'Standard deviation'),
                ('count', 'Regions measured'),
            ]:
                with ui.card().classes('fs-card p-5 gap-2'):
                    ui.label(title).classes('text-sm fs-text-secondary')
                    ui.label().classes('text-3xl font-medium fs-text-normal fs-num leading-none') \
                        .bind_text_from(STATE, 'result', backward=lambda r, k=key: _stat(r, k))

        # ── Histogram placeholder ──────────────────────────────────────────────
        with ui.card().classes('w-full fs-card p-5 gap-2'):
            with ui.row().classes('items-center justify-between w-full'):
                ui.label('Diameter distribution').classes('text-base fs-text-normal font-medium')
                ui.label('µm').classes('text-xs fs-mono fs-text-muted')
            with ui.column().classes('w-full items-center justify-center gap-2 h-72'):
                ui.icon('bar_chart', size='32px').classes('fs-text-muted')
                ui.label('Run the pipeline to see the distribution').classes(
                    'fs-text-secondary text-sm')
            # Phase 2: ui.plotly histogram built from the measurement table, not pixels (REQ-40)

        # ── Export buttons (files come over HTTP from main.py's /export route) ──
        with ui.row().classes('gap-2 flex-wrap'):
            for kind, text, icon, tip in [
                ('csv', 'Download CSV', 'download', 'Per-region measurements'),
                ('annotated', 'Download annotated image', 'image', 'PNG with numbered regions'),
                ('zip', 'Download all (ZIP)', 'folder_zip', 'CSV, stats JSON, annotated image, and the depth map and segmentation images'),
            ]:
                ui.button(text, icon=icon, color=None, on_click=lambda k=kind: _download(k)).props(
                    'unelevated no-caps').classes('text-sm fs-btn-secondary').tooltip(tip) \
                    .bind_enabled_from(STATE, 'result', backward=can_export)
