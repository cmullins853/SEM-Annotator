"""Ctrl/Shift + wheel zoom, shared by the Image, Depth map and Segmentation tabs (F-60, F-68).

Images that share a *group* name zoom and scroll together (the two Depth map panes);
different groups are independent. Zoom runs in the browser so the wheel feels instant: it
sets `--fs-zoom-<group>` on <html> (not on a NiceGUI element, whose style Vue rewrites on
every server update) and reports the value back with emitEvent('fs_zoom'), only so the
toolbar can show the percentage.

Use: `ui.add_body_html(ZOOM_HTML)` once per page, then per tab
`state = zoom_state(group)`, `zoom_controls(state)`, and `with zoom_frame(group, w, h):`
around each image, which gets the class `fs-zoom-img`.
"""
from nicegui import ui
from nicegui.events import GenericEventArguments

GROUPS = ('image', 'depth', 'segmentation')
ZOOM_MIN, ZOOM_MAX = 25, 4000       # % of the frame width; 4000% shows single pixels on big SEMs

_GROUP_CSS = '\n'.join(
    f'  [data-fs-zoom="{g}"] .fs-zoom-img {{ width: calc(var(--fs-zoom-{g}, 100) * 1%); }}\n'
    f'  html[data-fs-pixel-{g}] [data-fs-zoom="{g}"] :is(img, image) {{ image-rendering: pixelated; }}'
    for g in GROUPS)

# The wheel listener is non-passive so it can stop the browser zooming the page.
ZOOM_HTML = f'''
<style>
  .fs-zoom-img {{ display: block; }}
  [data-fs-zoom] {{ overflow-anchor: none; }}        /* our zoom sets the scroll position itself */
{_GROUP_CSS}
</style>
<script>
window.fsZoom = (() => {{
  const MIN = {ZOOM_MIN}, MAX = {ZOOM_MAX};
  const zoom = {{}}, timers = {{}}, root = document.documentElement;
  const frames = (g) => [...document.querySelectorAll(`[data-fs-zoom="${{g}}"]`)];
  function report(g) {{
    clearTimeout(timers[g]);
    timers[g] = setTimeout(() => emitEvent('fs_zoom', {{group: g, pct: Math.round(zoom[g])}}), 60);
  }}
  function follow(g, from) {{                           // same view in every frame of the group
    for (const f of frames(g)) if (f !== from) {{ f.scrollLeft = from.scrollLeft; f.scrollTop = from.scrollTop; }}
  }}
  function apply(g, next, frame, cx, cy) {{
    zoom[g] = Math.min(MAX, Math.max(MIN, next));
    frame = frame || frames(g)[0];
    const img = frame && frame.querySelector('.fs-zoom-img');
    if (!img) {{ root.style.setProperty(`--fs-zoom-${{g}}`, zoom[g]); report(g); return; }}
    const fr = frame.getBoundingClientRect(), before = img.getBoundingClientRect();
    if (cx === undefined) {{ cx = fr.left + frame.clientWidth / 2; cy = fr.top + frame.clientHeight / 2; }}
    const fx = before.width ? (cx - before.left) / before.width : 0;
    const fy = before.height ? (cy - before.top) / before.height : 0;
    root.style.setProperty(`--fs-zoom-${{g}}`, zoom[g]);
    const after = img.getBoundingClientRect();          // forces layout at the new size
    frame.scrollLeft += after.left + fx * after.width - cx;   // keep the point under the cursor
    frame.scrollTop += after.top + fy * after.height - cy;
    follow(g, frame);
    const el = img.querySelector('img');
    const screenPerPixel = el && el.naturalWidth ? after.width * devicePixelRatio / el.naturalWidth : 0;
    root.toggleAttribute(`data-fs-pixel-${{g}}`, screenPerPixel >= 2);
    report(g);
  }}
  document.addEventListener('wheel', (e) => {{
    const frame = (e.ctrlKey || e.shiftKey || e.metaKey) && e.target.closest('[data-fs-zoom]');
    if (!frame) return;
    e.preventDefault();
    const g = frame.dataset.fsZoom;
    let d = e.deltaY || e.deltaX;                       // Shift+wheel arrives as deltaX in Chrome
    if (e.deltaMode === 1) d *= 16; else if (e.deltaMode === 2) d *= 400;
    apply(g, (zoom[g] || 100) * Math.exp(-d * 0.002), frame, e.clientX, e.clientY);
  }}, {{passive: false}});
  document.addEventListener('scroll', (e) => {{         // scroll doesn't bubble: capture it
    const g = e.target.dataset && e.target.dataset.fsZoom;
    if (g) follow(g, e.target);
  }}, true);
  return {{
    by: (g, f) => apply(g, (zoom[g] || 100) * f),
    reset: (g) => apply(g, 100),
  }};
}})();
</script>
'''


def zoom_state(group: str) -> dict:
    """Per-page {'group', 'pct'}; pct follows the browser. Call once per tab, not per repaint."""
    assert group in GROUPS
    state = {'group': group, 'pct': 100}

    def on_zoom(e: GenericEventArguments) -> None:
        if e.args.get('group') == group:
            state['pct'] = int(e.args.get('pct', 100))

    ui.on('fs_zoom', on_zoom)
    return state


def reset_zoom(group: str) -> None:
    ui.run_javascript(f'fsZoom.reset("{group}")')


def zoom_controls(state: dict) -> None:
    """Zoom out / percentage / zoom in / fit width."""
    g = state['group']

    def button(icon: str, js: str, tip: str) -> None:
        ui.button(icon=icon, on_click=lambda: ui.run_javascript(js), color=None).props(
            'flat dense size=sm').classes('fs-btn-icon').tooltip(tip)

    with ui.row().classes('items-center gap-1 no-wrap'):
        button('zoom_out', f'fsZoom.by("{g}", 0.8)', 'Zoom out (Ctrl or Shift + scroll)')
        ui.label().classes('text-xs fs-mono fs-text-secondary w-12 text-center') \
            .bind_text_from(state, 'pct', backward=lambda p: f'{p}%')
        button('zoom_in', f'fsZoom.by("{g}", 1.25)', 'Zoom in (Ctrl or Shift + scroll)')
        button('fit_screen', f'fsZoom.reset("{g}")', 'Fit width')


def zoom_frame(group: str, width: int = 0, height: int = 0) -> ui.element:
    """Scrollable frame for one image. It keeps the image's aspect ratio (capped at the window
    height) and never grows with zoom, so zooming near an edge keeps that edge under the cursor."""
    with ui.element('div').classes('w-full rounded-lg border fs-border overflow-hidden bg-black'):
        ratio = f'{width} / {height}' if width and height else 'auto'
        return ui.element('div').props(f'data-fs-zoom={group}') \
            .classes('w-full overflow-auto select-none') \
            .style(f'max-height: calc(100vh - 262px); min-height: 0; cursor: default; aspect-ratio: {ratio};')
