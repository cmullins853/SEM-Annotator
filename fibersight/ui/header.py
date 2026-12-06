from nicegui import ui, app
from fibersight import VERSION
from fibersight.state import STATE


def build_header() -> None:
    """Header bar: branding, version, Basic/Advanced mode toggle, shutdown."""

    with ui.row().classes('w-full items-center gap-4'):

        # ── Branding ───────────────────────────────────────────────────────────
        with ui.row().classes('items-center gap-2'):
            ui.icon('biotech', size='20px').classes('fs-text-muted')
            ui.label('FiberSight').classes('text-base font-medium fs-text-normal leading-none')
            ui.label('SEM fiber analysis').classes('text-sm fs-text-muted leading-none')

        ui.space()

        # ── Version ────────────────────────────────────────────────────────────
        ui.label(f'v{VERSION}').classes('text-xs fs-mono fs-text-muted')

        # ── Basic / Advanced switch ────────────────────────────────────────────
        ui.switch('Advanced').bind_value(STATE, 'advanced_mode').props(
            'dense color=primary').classes('text-sm fs-text-secondary')

        ui.button('Shut down', icon='power_settings_new', on_click=app.shutdown, color=None).props(
            'flat dense no-caps').classes('fs-btn-icon text-sm px-2')
