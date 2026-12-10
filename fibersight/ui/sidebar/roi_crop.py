from nicegui import ui
from fibersight.state import STATE


def build_roi_crop() -> None:
    """Sidebar card: ROI / metadata bar crop (Advanced mode only).

    Bound straight to STATE; the image viewer's reconcile step repaints the
    overlay at most every 0.5 s, so dragging the slider can't flood the socket (REQ-44).
    """

    with ui.expansion('ROI crop', icon='crop', value=False).classes(
            'w-full fs-sidebar-card').props('dark') \
            .bind_visibility_from(STATE, 'advanced_mode'):

        with ui.column().classes('w-full gap-2'):

            ui.label(
                'Exclude the bottom of the image from analysis, such as the SEM metadata bar. '
                'With the excluded region shown, drag its edge on the image.'
            ).classes('text-xs fs-text-secondary')

            # ── Bottom crop slider ────────────────────────────────────────────
            with ui.row().classes('items-center gap-2 w-full'):
                ui.label('Bottom').classes('text-xs fs-text-secondary w-12')
                ui.slider(min=0, max=50, step=0.5).props('color=primary').classes('flex-1') \
                    .bind_value(STATE, 'roi_crop_bottom_pct')
                ui.label().classes('text-xs fs-mono fs-text-normal w-12 text-right') \
                    .bind_text_from(STATE, 'roi_crop_bottom_pct', backward=lambda v: f'{v:.1f}%')

            # ── Preview toggle ────────────────────────────────────────────────
            ui.switch('Show excluded region').props('color=primary dense') \
                .bind_value(STATE, 'roi_preview_active')
