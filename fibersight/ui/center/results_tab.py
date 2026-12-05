from nicegui import ui
from fibersight.state import STATE


def _stat(result, key: str) -> str:
    d = result.diameters.data if result is not None and result.diameters.success else None
    if d is None:
        return '—'
    if key == 'count':
        return str(len(d.fibers))
    return f'{getattr(d, f"{key}_diameter"):.2f} µm'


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

        # ── Export buttons (not wired yet) ─────────────────────────────────────
        with ui.row().classes('gap-2 flex-wrap'):
            ui.button('Download CSV', icon='download', color=None).props(
                'unelevated no-caps').classes('text-sm fs-btn-secondary').tooltip(
                'Per-fiber measurements')
            ui.button('Download annotated image', icon='image', color=None).props(
                'unelevated no-caps').classes('text-sm fs-btn-secondary').tooltip(
                'PNG with fiber overlays')
            ui.button('Download all (ZIP)', icon='folder_zip', color=None).props(
                'unelevated no-caps').classes('text-sm fs-btn-secondary').tooltip(
                'CSV, annotated image and stats JSON')
