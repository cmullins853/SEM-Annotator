"""FiberSight entry point: `python main.py [--debug]` (--debug skips the weights check)."""
import sys
import urllib.parse
from pathlib import Path

from fastapi import Response
from fastapi.responses import FileResponse
from nicegui import app, run, ui

from fibersight import exports, preview, result_images
from fibersight.pipeline import weights_present
from fibersight.state import STATE
from fibersight.ui.layout import build_page

DEBUG = '--debug' in sys.argv
STATE.models_ok = DEBUG or weights_present()        # once, at server start


@app.get('/image')
async def serve_image(path: str):
    """Serve an image from the current image folder; TIFFs via the PNG preview cache.
    Served over HTTP, not the websocket, so image size can't time out the page (REQ-40)."""
    p = Path(path).resolve()
    if not STATE.image_dir or p.parent != Path(STATE.image_dir).resolve() or not p.is_file():
        return Response(status_code=404)
    if p.suffix.lower() not in preview.CONVERT_EXTS:
        return FileResponse(p)                          # browser-native: send as is
    cached = await run.io_bound(preview.ensure_preview, p)
    if cached:
        return FileResponse(cached)
    try:                                                # cache not writable: convert in memory
        return Response(content=await run.io_bound(preview.render_png, p), media_type='image/png')
    except Exception:
        return Response(status_code=404)


@app.get('/result/{kind}')
async def serve_result(kind: str):
    """A rendering of the current result for the Depth map / Segmentation tabs
    (fibersight/result_images.py). Pages add ?gen=<generation> so a new run busts the cache."""
    png = await run.io_bound(result_images.render_png, STATE.result, kind)
    if png is None:
        return Response(status_code=404)
    return Response(content=png, media_type='image/png')


@app.get('/export/{kind}')
async def serve_export(kind: str):
    """A Results tab download, built from the current result (fibersight/exports.py)."""
    if kind not in exports.KINDS or not exports.can_export(STATE.result):
        return Response(status_code=404)
    try:
        name, media_type, data = await run.io_bound(
            exports.build, kind, STATE.result, STATE.result_image, STATE.result_scale)
    except Exception as exc:
        STATE.log(f'ERROR: export failed: {exc}')
        return Response(status_code=500)
    return Response(content=data, media_type=media_type, headers={
        'Content-Disposition': f"attachment; filename*=UTF-8''{urllib.parse.quote(name)}",
        'Cache-Control': 'no-store'})


@ui.page('/')
def index():
    build_page()


if __name__ in {'__main__', '__mp_main__'}:
    ui.run(
        title='FiberSight [DEBUG]' if DEBUG else 'FiberSight',
        dark=True,
        host='127.0.0.1',           # local only: /image reads files from disk
        port=8888,
        reload=False,
        reconnect_timeout=30.0,     # don't reap backgrounded tabs after 3 s (REQ-34)
        show=True,
        favicon='🔬',
    )
