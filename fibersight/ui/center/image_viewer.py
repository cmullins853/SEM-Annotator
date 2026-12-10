from __future__ import annotations
import math
import urllib.parse
from typing import Callable
from nicegui import ui
from nicegui.events import GenericEventArguments, MouseEventArguments
from fibersight.pipeline import crop_row
from fibersight.state import STATE
from fibersight.ui.theme import SCALE_COLOR, ROI_COLOR

ZOOM_MIN, ZOOM_MAX = 25, 4000       # % of the viewer width; 4000% shows single pixels on big SEMs
NUDGE_BIG = 10                      # px per Shift+arrow
ROI_MAX_PCT = 50.0                  # same limit as the sidebar slider

# Zoom runs in the browser so the wheel feels instant. It sets --fs-zoom on <html>
# (not on a NiceGUI element, whose style Vue rewrites on every server update) and
# reports the new value back with emitEvent('fs_zoom'). Ctrl/Shift + wheel over the
# image zooms around the cursor; the non-passive listener stops the browser zooming
# the page. Arrow keys emit fs_nudge while window.fsNudge is set (scale line drawn).
_VIEWER_JS = f'''
<style>
  .fs-viewer-img {{ width: calc(var(--fs-zoom, 100) * 1%); display: block; }}
  .fs-viewer-scroll {{ overflow-anchor: none; }}   /* our zoom sets the scroll position itself */
  html[data-fs-pixel] .fs-viewer-img img {{ image-rendering: pixelated; }}
</style>
<script>
window.fsViewer = (() => {{
  const MIN = {ZOOM_MIN}, MAX = {ZOOM_MAX};
  let zoom = 100, timer = null;
  const parts = () => [document.querySelector('.fs-viewer-scroll'),
                       document.querySelector('.fs-viewer-img')];
  function report() {{
    clearTimeout(timer);
    timer = setTimeout(() => emitEvent('fs_zoom', {{pct: Math.round(zoom)}}), 60);
  }}
  function apply(next, cx, cy) {{
    zoom = Math.min(MAX, Math.max(MIN, next));
    const [scroll, img] = parts();
    if (!scroll || !img) return;
    const sr = scroll.getBoundingClientRect(), before = img.getBoundingClientRect();
    if (cx === undefined) {{ cx = sr.left + scroll.clientWidth / 2; cy = sr.top + scroll.clientHeight / 2; }}
    const fx = before.width ? (cx - before.left) / before.width : 0;
    const fy = before.height ? (cy - before.top) / before.height : 0;
    document.documentElement.style.setProperty('--fs-zoom', zoom);
    const after = img.getBoundingClientRect();          // forces layout at the new size
    scroll.scrollLeft += after.left + fx * after.width - cx;   // keep the point under the cursor
    scroll.scrollTop += after.top + fy * after.height - cy;
    const el = img.querySelector('img');
    const screenPerPixel = el && el.naturalWidth ? after.width * devicePixelRatio / el.naturalWidth : 0;
    document.documentElement.toggleAttribute('data-fs-pixel', screenPerPixel >= 2);
    report();
  }}
  document.addEventListener('wheel', (e) => {{
    if (!(e.ctrlKey || e.shiftKey || e.metaKey) || !e.target.closest('.fs-viewer-scroll')) return;
    e.preventDefault();
    let d = e.deltaY || e.deltaX;                       // Shift+wheel arrives as deltaX in Chrome
    if (e.deltaMode === 1) d *= 16; else if (e.deltaMode === 2) d *= 400;
    apply(zoom * Math.exp(-d * 0.002), e.clientX, e.clientY);
  }}, {{passive: false}});
  document.addEventListener('keydown', (e) => {{
    const t = e.target;
    if (!window.fsNudge || (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)))) return;
    const s = e.shiftKey ? {NUDGE_BIG} : 1;
    const m = {{ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, -s], ArrowDown: [0, s]}}[e.key];
    if (!m) return;
    e.preventDefault();
    emitEvent('fs_nudge', {{dx: m[0], dy: m[1]}});
  }});
  return {{
    zoomBy: (f) => apply(zoom * f),
    reset: () => apply(100),
  }};
}})();
</script>
'''

_NS = 'vector-effect="non-scaling-stroke"'   # stroke width in screen px at any zoom


# ── SVG helpers ────────────────────────────────────────────────────────────────

def _guide(x: float, h: int, opacity: float, dashed: bool = False) -> str:
    """Full-height 1 px line at x, to line up with the edge of the image's scale bar."""
    dash = ' stroke-dasharray="4,4"' if dashed else ''
    return (f'<line x1="{x:.1f}" y1="0" x2="{x:.1f}" y2="{h}" stroke="{SCALE_COLOR}" '
            f'stroke-width="1" {_NS}{dash} opacity="{opacity}"/>')


def _segment(p: tuple[float, float], q: tuple[float, float], opacity: float) -> str:
    return (f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" '
            f'stroke="{SCALE_COLOR}" stroke-width="1" {_NS} opacity="{opacity}"/>')


def _scale_svg(pts: list, sel: int, hover: tuple[float, float] | None, h: int) -> str:
    """Placed ends: solid guides (the selected one brighter). Hover: dashed guide."""
    out = [_guide(x, h, 0.95 if i == sel or len(pts) == 1 else 0.45) for i, (x, _) in enumerate(pts)]
    if len(pts) == 2:
        out.append(_segment(pts[0], pts[1], 0.95))
    if hover is not None:
        out.append(_guide(hover[0], h, 0.7, dashed=True))
        if len(pts) == 1:
            out.append(_segment(pts[0], hover, 0.6))
    return ''.join(out)


def _roi_overlay_svg(w: int, h: int, crop_pct: float, hot: bool) -> str:
    if w == 0 or h == 0:
        return ''
    crop_y = min(crop_row(h, crop_pct), h)
    c = ROI_COLOR
    return (
        f'<rect x="0" y="{crop_y}" width="{w}" height="{h - crop_y}" fill="{c}" opacity="0.35"/>'
        f'<line x1="0" y1="{crop_y}" x2="{w}" y2="{crop_y}" stroke="{c}" '
        f'stroke-width="{4 if hot else 2}" {_NS} stroke-dasharray="10,5"/>'
    )


# ── Main builder ───────────────────────────────────────────────────────────────

def build_image_viewer(page: dict) -> Callable[[], None]:
    """Build IMAGE tab content. Returns its reconcile step.

    Coordinate note (VERIFIED): NiceGUI calculates image_x = offsetX / clientWidth
    * naturalWidth, so image-pixel coordinates stay correct at any CSS zoom. The image
    is served at full resolution, so they are also full-resolution pixels. Scale-line
    ends snap to whole pixels (pixel edges), so the line can sit on a bar's edge.

    Sets on `page` (per-page, for the scale sidebar):
        page['start_draw']()       — start 2-click draw mode
        page['cancel_draw']()      — cancel draw, clear overlay
        page['nudge'](dx, dy)      — move the selected end of a drawn line (image px)
        page['select_end'](i)      — 0 = start, 1 = end
    Calls page['line_drawn'](px_dist) when the line is placed or nudged, and
    page['end_selected'](i) when a click on the image picks an end.
    """

    # pts: placed ends (image px). active: placing ends. Two ends and not active: adjustable.
    draw: dict = {'active': False, 'pts': [], 'sel': 1, 'hover': None}
    roi: dict = {'drag': False, 'hot': False}
    shown: dict = {'path': None, 'roi': None, 'events': None, 'cursor': None, 'size': None}
    # Named SVG overlay layers, composed in insertion order into img.content.
    layers: dict[str, str] = {'roi': '', 'scale': ''}

    ui.add_body_html(_VIEWER_JS)

    with ui.column().classes('w-full gap-2'):

        # ── Filename + zoom controls ───────────────────────────────────────────
        with ui.row().classes('w-full items-center justify-between px-1'):
            filename_label = ui.label('No image loaded').classes(
                'text-sm fs-mono fs-text-secondary truncate max-w-[60%]')
            with ui.row().classes('items-center gap-1'):
                ui.button(icon='zoom_out', on_click=lambda: _js('fsViewer.zoomBy(0.8)'), color=None).props(
                    'flat dense size=sm').classes('fs-btn-icon').tooltip('Zoom out (Ctrl or Shift + scroll)')
                zoom_label = ui.label('100%').classes('text-xs fs-mono fs-text-secondary w-12 text-center')
                ui.button(icon='zoom_in', on_click=lambda: _js('fsViewer.zoomBy(1.25)'), color=None).props(
                    'flat dense size=sm').classes('fs-btn-icon').tooltip('Zoom in (Ctrl or Shift + scroll)')
                ui.button(icon='fit_screen', on_click=lambda: _js('fsViewer.reset()'), color=None).props(
                    'flat dense size=sm').classes('fs-btn-icon').tooltip('Fit width')

        # ── Drawing tips banner (hidden when not drawing) ──────────────────────
        tips_row = ui.row().classes(
            'w-full items-start gap-2 px-3 py-2 rounded-lg '
            'fs-bg-raised border fs-border text-sm no-wrap'
        )
        with tips_row:
            ui.icon('straighten', size='18px').classes('fs-text-primary shrink-0')
            with ui.column().classes('gap-1'):
                tips_step = ui.label().classes('font-medium fs-text-normal')
                tips_hint = ui.label().classes('text-xs fs-text-secondary')
        tips_row.set_visibility(False)

        # ── Scrollable image container ─────────────────────────────────────────
        # The box keeps the image's aspect ratio (capped at the window height) and
        # never grows with zoom, so zooming near an edge keeps that edge under the cursor.
        with ui.element('div').classes('w-full rounded-lg border fs-border overflow-hidden bg-black'):
            with ui.element('div').classes('fs-viewer-scroll w-full overflow-auto select-none').style(
                    'max-height: calc(100vh - 262px); min-height: 0; cursor: default;') as scroll_div:

                img = ui.interactive_image(source='', events=['click'], cross=False).classes('fs-viewer-img')

    def _js(code: str) -> None:
        ui.run_javascript(code)

    def paint() -> None:
        img.content = '\n'.join(f'<g id="layer-{n}">{s}</g>' for n, s in layers.items() if s)

    def paint_scale() -> None:
        layers['scale'] = _scale_svg(draw['pts'], draw['sel'], draw['hover'], STATE.image_height or 100000)
        paint()

    def tips(step: str, hint: str) -> None:
        tips_step.set_text(step)
        tips_hint.set_text(hint)
        tips_row.set_visibility(True)

    def adjustable() -> bool:
        return not draw['active'] and len(draw['pts']) == 2

    def set_nudge(on: bool) -> None:
        ui.run_javascript(f'window.fsNudge = {"true" if on else "false"}')

    def snap(e: MouseEventArguments) -> tuple[float, float]:
        """Nearest pixel edge, clamped to the image."""
        w, h = STATE.image_width or math.inf, STATE.image_height or math.inf
        return float(min(max(round(e.image_x), 0), w)), float(min(max(round(e.image_y), 0), h))

    def roi_grabbable() -> bool:
        return STATE.roi_preview_active and not draw['active'] and STATE.image_height > 0

    # ── Mouse events: only listen to moves when something uses them ────────────
    def sync_events() -> None:
        moving = draw['active'] or roi_grabbable()
        events = ['click', 'mousedown', 'mousemove', 'mouseup', 'mouseleave'] if moving else ['click']
        if events != shown['events']:
            shown['events'] = events
            img.props['events'] = events
            img.update()

    def set_cursor(cursor: str) -> None:
        if cursor != shown['cursor']:
            shown['cursor'] = cursor
            scroll_div.style(f'cursor: {cursor};')

    def cursor_for_state() -> str:
        if draw['active']:
            return 'crosshair'
        return 'ns-resize' if roi['drag'] or roi['hot'] else 'default'

    # ── Zoom / nudge events from the browser ───────────────────────────────────
    def on_zoom(e: GenericEventArguments) -> None:
        zoom_label.set_text(f'{int(e.args.get("pct", 100))}%')

    def on_nudge(e: GenericEventArguments) -> None:
        nudge(int(e.args.get('dx', 0)), int(e.args.get('dy', 0)))

    ui.on('fs_zoom', on_zoom)
    ui.on('fs_nudge', on_nudge)

    # ── ROI drag ───────────────────────────────────────────────────────────────
    def roi_line_y() -> int:
        h = STATE.image_height
        return min(crop_row(h, STATE.roi_crop_bottom_pct), h)

    def paint_roi() -> None:
        roi_key = (STATE.roi_preview_active, STATE.roi_crop_bottom_pct,
                   STATE.image_width, STATE.image_height, roi['hot'] or roi['drag'])
        shown['roi'] = roi_key
        active, pct, w, h, hot = roi_key
        layers['roi'] = _roi_overlay_svg(w, h, pct, hot) if active else ''
        paint()

    def roi_mouse(e: MouseEventArguments) -> bool:
        """Handle ROI line grab/drag. Returns True if the event was used."""
        h = STATE.image_height
        if roi['drag']:
            if e.type in ('mouseup', 'mouseleave') or not (e.buttons & 1):
                roi['drag'] = False
                STATE.log(f'ROI crop set to {STATE.roi_crop_bottom_pct:.1f}% '
                          f'({h - roi_line_y()} rows)')
            else:
                row = min(max(round(e.image_y), round(h * (1 - ROI_MAX_PCT / 100))), h)
                STATE.roi_crop_bottom_pct = (h - row) / h * 100.0
            paint_roi()
            set_cursor(cursor_for_state())
            return True
        near = abs(e.image_y - roi_line_y()) <= max(6.0, h * 0.015)
        if e.type == 'mousedown' and near and e.button == 0:
            roi['drag'] = True
            paint_roi()
            set_cursor('ns-resize')
            return True
        if e.type == 'mouseleave':
            near = False
        if near != roi['hot']:
            roi['hot'] = near
            paint_roi()
            set_cursor(cursor_for_state())
        return False

    # ── Mouse handler ──────────────────────────────────────────────────────────
    def on_mouse(e: MouseEventArguments) -> None:
        if roi_grabbable() and roi_mouse(e):
            return
        if draw['active']:
            if e.type in ('mousemove', 'mouseleave'):
                hover = None
                if e.type == 'mousemove':
                    hover = snap(e)
                    if e.shift and draw['pts']:
                        hover = (hover[0], draw['pts'][0][1])      # Shift: horizontal line
                if hover != draw['hover']:
                    draw['hover'] = hover
                    paint_scale()
                return
            if e.type != 'click':
                return
            x, y = snap(e)
            if not draw['pts']:
                draw['pts'] = [(x, y)]
                paint_scale()
                tips('Click the end point of the scale bar',
                     'Hold Shift for a horizontal line. The dashed guide shows where it lands.')
                return
            if e.shift:
                y = draw['pts'][0][1]
            draw['pts'].append((x, y))
            draw['active'], draw['hover'], draw['sel'] = False, None, 1
            line_placed()
            return
        if e.type == 'click' and adjustable():               # click picks the nearer end
            i = min((0, 1), key=lambda k: abs(draw['pts'][k][0] - e.image_x))
            select_end(i)
            page['end_selected'](i)

    img.on_mouse(on_mouse)

    def line_placed() -> None:
        """Repaint and report the drawn line (after the second click or a nudge)."""
        (x1, y1), (x2, y2) = draw['pts']
        dist = math.dist((x1, y1), (x2, y2))
        paint_scale()
        tips(f'Line length {dist:.1f} px',
             'Line up each 1 px guide with an edge of the scale bar. Click near an end to pick it, '
             'then nudge it with the arrow keys (Shift: 10 px). Confirm in the sidebar.')
        set_nudge(True)
        sync_events()
        set_cursor(cursor_for_state())
        page['line_drawn'](dist)

    # ── Draw controls (called by the scale sidebar) ────────────────────────────
    def start_draw() -> None:
        draw.update(active=True, pts=[], sel=1, hover=None)
        paint_scale()
        tips('Click the start point of the scale bar',
             'Zoom with Ctrl or Shift + scroll for accuracy. Ends snap to pixel edges.')
        set_nudge(False)
        sync_events()
        set_cursor('crosshair')

    def cancel_draw() -> None:
        draw.update(active=False, pts=[], hover=None)
        layers['scale'] = ''
        paint()
        tips_row.set_visibility(False)
        set_nudge(False)
        sync_events()
        set_cursor(cursor_for_state())

    def nudge(dx: int, dy: int) -> None:
        if not adjustable():
            return
        w, h = STATE.image_width or math.inf, STATE.image_height or math.inf
        x, y = draw['pts'][draw['sel']]
        draw['pts'][draw['sel']] = (min(max(x + dx, 0), w), min(max(y + dy, 0), h))
        line_placed()

    def select_end(i: int) -> None:
        if adjustable() and i in (0, 1) and i != draw['sel']:
            draw['sel'] = i
            paint_scale()

    page['start_draw'] = start_draw
    page['cancel_draw'] = cancel_draw
    page['nudge'] = nudge
    page['select_end'] = select_end

    # ── Reconcile step: repaint only what changed (REQ-13) ─────────────────────
    def sync() -> None:
        path = STATE.selected_image_path
        if path != shown['path']:
            if shown['path'] is not None:                   # not on first build: no socket yet
                _js('fsViewer.reset()')
            shown['path'] = path
            img.set_source(f'/image?path={urllib.parse.quote(path)}' if path else '')
            filename_label.set_text(STATE.selected_image or 'No image loaded')
        size = (STATE.image_width, STATE.image_height)
        if size != shown['size']:
            shown['size'] = size
            ratio = f'{size[0]} / {size[1]}' if all(size) else 'auto'
            scroll_div.style(f'aspect-ratio: {ratio};')
        if not roi['drag']:
            roi_key = (STATE.roi_preview_active, STATE.roi_crop_bottom_pct,
                       STATE.image_width, STATE.image_height, roi['hot'])
            if roi_key != shown['roi']:
                paint_roi()
        sync_events()

    return sync
