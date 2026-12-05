from nicegui import ui
from fibersight.state import STATE


def build_run_controls() -> None:
    """Sidebar card: run scope, step-through toggle, run hint."""

    with ui.expansion('Run', icon='play_circle', value=True).classes(
            'w-full fs-sidebar-card').props('dark'):
        with ui.column().classes('w-full gap-3'):

            # ── Scope toggle ──────────────────────────────────────────────────
            with ui.column().classes('w-full gap-1'):
                ui.label('Scope').classes('text-xs fs-text-secondary')
                ui.toggle(['Single image', 'Whole folder']).bind_value(
                    STATE, 'batch_mode',
                    forward=lambda v: v == 'Whole folder',
                    backward=lambda b: 'Whole folder' if b else 'Single image',
                ).props('dense spread no-caps unelevated color=dark text-color=grey-5 '
                        'toggle-color=secondary toggle-text-color=white') \
                    .classes('w-full text-sm fs-border border rounded-lg')

            # ── Step-through ──────────────────────────────────────────────────
            ui.switch('Step-through mode').props('color=primary dense') \
                .bind_value(STATE, 'step_through')

            # ── Run status hint ───────────────────────────────────────────────
            ui.label().classes('text-xs fs-text-muted').bind_text_from(STATE, 'run_hint')
