from nicegui import ui


def build_segmentation_tab() -> None:
    """SEGMENTATION tab — placeholder; Phase 2 wires real pipeline output."""
    with ui.column().classes('w-full items-center justify-center gap-2 h-96'):
        ui.icon('grain', size='32px').classes('fs-text-muted')
        ui.label('Segmentation').classes('text-base font-medium fs-text-normal')
        ui.label('Run the pipeline to generate segmentation masks').classes(
            'fs-text-secondary text-sm')
        # Phase 2:
        #   color-coded instance mask overlay on original image
        #   fiber count badge (top-right)
        #   "Show mask only" toggle
