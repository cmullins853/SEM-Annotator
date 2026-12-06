from nicegui import ui
from fibersight.state import STATE


def build_pipeline_settings() -> None:
    """Sidebar card: pipeline settings (Advanced mode only)."""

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
