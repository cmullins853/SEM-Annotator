from nicegui import ui


def build_depth_tab() -> None:
    """DEPTH MAP tab — placeholder; Phase 2 wires real pipeline output."""
    with ui.column().classes('w-full items-center justify-center gap-2 h-96'):
        ui.icon('layers', size='32px').classes('fs-text-muted')
        ui.label('Depth map').classes('text-base font-medium fs-text-normal')
        ui.label('Run the pipeline to generate a depth map').classes('fs-text-secondary text-sm')
        # Phase 2:
        #   side-by-side: original | colorized depth map
        #   "Show mask overlay" toggle → 50% opacity composite
        #   depth slider → live mask update (debounced ~200ms)
