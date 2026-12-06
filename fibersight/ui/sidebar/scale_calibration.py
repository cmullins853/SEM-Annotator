from typing import Callable
from nicegui import ui
from fibersight.state import STATE


def build_scale_calibration(page: dict) -> Callable[[], None]:
    """Sidebar card: scale calibration — draw line, enter µm, confirm/retry.
    Returns its reconcile step."""

    pending: dict = {'px_dist': None}       # drawn but not yet confirmed (this page only)

    with ui.expansion('Scale calibration', icon='straighten', value=True).classes(
            'w-full fs-sidebar-card').props('dark'):
        with ui.column().classes('w-full gap-2'):

            # ── Lock mode ──────────────────────────────────────────────────────
            with ui.row().classes('items-center gap-2'):
                ui.switch('Apply to all images').bind_value(
                    STATE, 'scale_mode',
                    forward=lambda v: 'locked' if v else 'per-image',
                    backward=lambda m: m == 'locked',
                ).props('dense color=primary').classes('text-sm fs-text-secondary')

            # ── Pixel distance (read-only, filled after draw) ──────────────────
            with ui.row().classes('items-center gap-2 w-full'):
                ui.label('Line length').classes('text-xs fs-text-secondary w-20 shrink-0')
                px_dist_label = ui.label('—').classes(
                    'text-sm fs-mono fs-text-normal flex-1')

            # ── Known real-world length ────────────────────────────────────────
            # No format= on physical values: ui.number rounds the stored value (REQ-48).
            with ui.row().classes('items-center gap-2 w-full'):
                ui.label('Known length').classes('text-xs fs-text-secondary w-20 shrink-0')
                known_length_input = ui.number(
                    value=None, min=0, step=0.1, placeholder='10.0',
                ).props('dense dark outlined suffix=µm').classes('flex-1')

            # ── Computed µm/px ─────────────────────────────────────────────────
            with ui.row().classes('items-center gap-2 w-full'):
                ui.label('Scale').classes('text-xs fs-text-secondary w-20 shrink-0')
                scale_value_input = ui.number(
                    value=None, min=0, step=0.00001, placeholder='Auto',
                ).props('dense dark outlined suffix=µm/px').classes('flex-1')


            # ── Nudge the drawn line (drawn state only) ────────────────────────
            with ui.row().classes('items-center gap-2 w-full no-wrap') as adjust_row:
                ui.label('Adjust').classes('text-xs fs-text-secondary w-20 shrink-0')
                end_toggle = ui.toggle({0: 'Start', 1: 'End'}, value=1).props(
                    'dense spread no-caps unelevated color=dark text-color=grey-5 '
                    'toggle-color=secondary toggle-text-color=white'
                ).classes('flex-1 text-sm fs-border border rounded-lg') \
                    .tooltip('End to move (or click near it on the image)')
                ui.button(icon='chevron_left', on_click=lambda: page['nudge'](-1, 0), color=None).props(
                    'flat dense size=sm').classes('fs-btn-icon').tooltip('Move 1 px left (Left arrow)')
                ui.button(icon='chevron_right', on_click=lambda: page['nudge'](1, 0), color=None).props(
                    'flat dense size=sm').classes('fs-btn-icon').tooltip('Move 1 px right (Right arrow)')

            # ── Button group — three states ────────────────────────────────────
            # idle:     [Draw Scale Line]
            # drawing:  [Cancel]
            # drawn:    [Retry]  [Confirm]
            draw_btn = ui.button('Draw scale line', icon='edit', color=None).props(
                'unelevated no-caps').classes('w-full mt-2 fs-btn-secondary')
            cancel_btn = ui.button('Cancel', icon='close', color=None).props(
                'unelevated no-caps').classes('w-full mt-2 fs-btn-secondary')
            with ui.row().classes('w-full gap-2 mt-2 no-wrap'):
                retry_btn = ui.button('Retry', icon='refresh', color=None).props(
                    'unelevated no-caps no-wrap').classes('flex-1 fs-btn-secondary')
                confirm_btn = ui.button('Confirm', icon='check').props(
                    'unelevated no-caps no-wrap color=primary text-color=dark').classes('flex-1')

            # ── Status ─────────────────────────────────────────────────────────
            with ui.row().classes('w-full items-center gap-2 mt-1'):
                ui.label('Status').classes('text-xs fs-text-secondary w-20 shrink-0')
                status_label = ui.label('Not set').classes('text-sm fs-mono fs-text-warn')

    def show(mode: str) -> None:
        draw_btn.set_visibility(mode == 'idle')
        cancel_btn.set_visibility(mode == 'drawing')
        retry_btn.set_visibility(mode == 'drawn')
        confirm_btn.set_visibility(mode == 'drawn')
        adjust_row.set_visibility(mode == 'drawn')

    def recompute() -> None:
        known = known_length_input.value
        if pending['px_dist'] and known and known > 0:
            scale_value_input.set_value(known / pending['px_dist'])

    # ── Button actions ─────────────────────────────────────────────────────────
    def on_draw() -> None:
        px_dist_label.set_text('—')
        end_toggle.set_value(1)
        page['start_draw']()
        show('drawing')

    def on_cancel() -> None:
        page['cancel_draw']()
        show('idle')

    def on_confirm() -> None:
        um_per_px = scale_value_input.value
        if not um_per_px or um_per_px <= 0:
            ui.notify('Enter or draw a valid scale value', type='warning')
            return
        STATE.confirm_scale(um_per_px, known_length_input.value or 0.0, pending['px_dist'] or 0.0)
        page['cancel_draw']()
        show('idle')

    def line_drawn(px_dist: float) -> None:
        pending['px_dist'] = px_dist
        px_dist_label.set_text(f'{px_dist:.1f} px')
        recompute()
        show('drawn')

    draw_btn.on_click(on_draw)
    cancel_btn.on_click(on_cancel)
    retry_btn.on_click(on_draw)
    confirm_btn.on_click(on_confirm)
    known_length_input.on_value_change(recompute)
    page['line_drawn'] = line_drawn
    page['end_selected'] = end_toggle.set_value
    end_toggle.on_value_change(lambda e: page['select_end'](e.value))
    show('idle')

    # ── Reconcile step: follow STATE (restore, image switch, other tabs) ───────
    shown: dict = {'key': ()}

    def sync() -> None:
        key = (STATE.selected_image, STATE.scale_um_per_px,
               STATE.scale_known_length, STATE.scale_pixel_distance)
        if key == shown['key']:
            return
        shown['key'] = key
        if STATE.scale_confirmed:
            status_label.set_text(f'{STATE.scale_um_per_px:.5f} µm/px')
            status_label.classes(remove='fs-text-warn', add='fs-text-ok')
            scale_value_input.set_value(STATE.scale_um_per_px)
            if STATE.scale_pixel_distance:
                px_dist_label.set_text(f'{STATE.scale_pixel_distance:.1f} px')
            if STATE.scale_known_length:
                known_length_input.set_value(STATE.scale_known_length)
        else:
            # Clear numbers left over from the previous image; keep the known length,
            # since a folder usually shares one scale-bar length.
            pending['px_dist'] = None
            px_dist_label.set_text('—')
            scale_value_input.set_value(None)
            status_label.set_text('Not set')
            status_label.classes(remove='fs-text-ok', add='fs-text-warn')

    return sync
