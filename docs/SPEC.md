# FiberSight Spec v0.5: MVP overview

**What FiberSight is, what it does today, and the rules for building on it.**
Updated 2026-12-16, after the segmentation-fragment investigation (ADR 0005).

This document describes the application **as built**. Work that is planned or unfinished
is in [TODO.md](TODO.md), along with the open decisions. Defects found in testing are in
[BUGS.md](BUGS.md). Terms are defined in [GLOSSARY.md](../GLOSSARY.md); the decisions that
shape the architecture, and why, are in [adr/](adr/). The Synplex resilience spec in
`archive/` explains *why* each REQ rule exists (incidents H1–H18).

IDs stay stable across these files, so a feature keeps one ID from TODO to SPEC:

- `F-xx`: features and behavior
- `REQ-xx`: resilience rules, numbered as in `archive/NICEGUI_RESILIENCE_SPEC.md`
- `T-xx` / `D-xx` / `B-xx`: TODO items, open decisions (TODO.md) and bugs (BUGS.md)

---

## 1. The MVP

FiberSight is a local, browser-based app for measuring fiber diameters in SEM images.
The minimum viable product is one complete loop on **a single image**, usable by a
researcher with no command-line experience:

| # | MVP step | State today |
|---|---|---|
| 1 | Open a folder of SEM images and browse them | ✅ Works (§4.2, §4.7) |
| 2 | Calibrate the scale from the embedded scale bar | ✅ Works (§4.3); see B-01..B-03 |
| 3 | Exclude the metadata bar from analysis (ROI crop) | ✅ Works (§4.4); the default is open (D-04) |
| 4 | Run the pre-trained model on the image | 🟡 Runs with Connor's December 2026 SAM checkpoint (validation IoU 0.578). It misses whole fibers on some images, and accuracy on our images is unmeasured (B-70, T-06) |
| 5 | Review the result: summary stats and a diameter histogram | 🟡 Stat cards work. No histogram (T-30) |
| 6 | Export the measurements (CSV, annotated image) | ✅ Download buttons work (§4.7). Nothing is written to the output folder yet (T-33) |
| 7 | Close and come back without losing work | ✅ Refresh, extra tabs and restarts are handled (§3, §7) |

The MVP's remaining work is TODO.md Phase 0 (measure accuracy, improve the model) and Phase C
(histogram, output folder). Everything else in this spec (Advanced views, batch processing) is beyond the MVP.

### Scope and principles

- **Plug and play.** End users never train. Training lives in `ml/` and is run by the model
  developers, who ship weights into `weights/` ([ADR 0002](adr/0002-end-users-never-train.md)).
- **Single user, local.** One server process bound to `127.0.0.1`. Multiple tabs are
  allowed, but they share one working set
  ([ADR 0003](adr/0003-single-user-server-scope-state.md)).
- **Basic and Advanced modes.** Basic shows only what a typical user needs. Advanced adds the
  ROI crop and Pipeline Settings cards and the Depth map and Segmentation tabs.
- **Dark theme only.** One graphite ramp with one blue accent. Every color is defined in
  `fibersight/ui/theme.py`.

---

## 2. Architecture

### 2.1 Repository

| Path | Role |
|---|---|
| `main.py` | Entry point. Sets `STATE.models_ok`, serves `/image` and `/result/<kind>`, calls `ui.run` |
| `fibersight/state.py` | `STATE`: all server-side state, plus `run_job` |
| `fibersight/session.py` | Restart session and per-folder scale store (atomic JSON) |
| `fibersight/pipeline.py` | **The GUI/ML seam**: `run_pipeline`, result types, weights paths, model cache |
| `fibersight/files.py` | Folder scan, native folder picker (tkinter) |
| `fibersight/preview.py` | TIFF → PNG display cache, 16-bit scaling, background pre-warm |
| `fibersight/result_images.py` | PNG renderings of the last result for the Depth map and Segmentation tabs |
| `fibersight/exports.py` | CSV, annotated PNG and ZIP for the Results tab's download buttons |
| `fibersight/ui/` | `layout.py` (page, reconcile loop, Resume), `header.py`, `pipeline_log.py`, `theme.py`, `sidebar/*`, `center/*` (`center/zoom.py` is the zoom shared by the image tabs) |
| `ml/` | Models, SHF patchify, training, inference and measurement, dataset prep, cluster job (§5) |
| `scripts/` | Legacy desktop tools, retired one at a time (`scripts/README.md`). `depth_anything_remover.py` is still imported by the pipeline (T-15) |
| `weights/` | Model weights, git-ignored (`weights/README.md`) |
| `tests/` | `python -m tests.test_session`, `tests.test_preview`, `tests.test_result_images`, `tests.test_exports`, `tests.test_pipeline` (§8) |
| `docs/` | This spec, TODO.md, BUGS.md, `adr/`, `archive/` (Synplex resilience spec), `agents/` (config for the agent skills) |
| `GLOSSARY.md`, `AGENTS.md` | Project vocabulary; instructions for coding agents (`CLAUDE.md` imports `AGENTS.md`) |

`fibersight/` imports `ml/` only inside `pipeline.py`. `ml/` never imports `fibersight/`
([ADR 0001](adr/0001-single-seam-between-gui-and-ml.md)).

### 2.2 Install (uv, one lockfile)

| Command | Adds | For |
|---|---|---|
| `uv sync` | NiceGUI, numpy, OpenCV, Pillow, torch, torchvision, timm, transformers, matplotlib, PyWavelets, tqdm | The GUI and the full pipeline (with `weights/`), and the inference CLIs |
| `uv sync --extra train` | accelerate, rasterio, nvidia-ml-py | Training and dataset prep |

`--extra inference` is an empty alias kept so old commands still work. matplotlib and
torchvision are base dependencies only because the inference modules import `ml.train.*`
(T-15).

Python 3.13 (`.python-version`). torch comes from PyPI: a CUDA build on Linux, CPU on
Windows and macOS (D-08). The Compute Canada job (`ml/batch-run.sh`) uses the cluster's
wheelhouse and Python 3.12, not the lockfile (ADR 0002).

### 2.3 State model (three tiers plus outputs)

| Tier | Lives in | Survives | Holds |
|---|---|---|---|
| Page view | builder locals, per-page `page`/`view` dicts | nothing | widget handles, what this page last painted |
| Run state | `STATE` (module level) | refresh, tab switch, reconnect, second tab | working set, settings, run status, log, result |
| Session | `.fibersight_session.json` + `<image_dir>/.fibersight/session.json` | server restart | pointers and user edits, never results (ADR 0004) |
| Outputs | the output folder | everything | masks, polygons, CSVs, overlays (not written yet, T-33) |

---

## 3. Resilience rules (apply to every new feature)

New UI code must follow these rules. "Where" points at the code that does it today. Rules
marked *pending* have nothing to apply to yet; the TODO item that will need them is named.

| Rule | Requirement | Where |
|---|---|---|
| REQ-01/02 | State is server-scope plain data. No UI element, bound method or closure in `STATE` | `state.py` |
| REQ-03 | Handlers mutate `STATE` and return. Painting happens through bindings or `sync()` | all builders |
| REQ-03a | **Never `bind_value_from` an editable input to `STATE`.** On a plain object NiceGUI re-forces the bound value every 0.1 s, wiping what the user is typing. Use two-way `bind_value`, or set it from `sync()` only when `STATE` changes. One-way binds are fine for display-only properties | `data_directory.py` |
| REQ-04 | `status` ∈ idle/running/complete/error; `generation` +1 per new result. Batch adds cancelled/interrupted (T-50) | `AppState` |
| REQ-05/06 | Per-page dicts and widget registries are created inside the page | `layout.py` `page`, `view` |
| REQ-10–13 | One reconcile timer per page (0.5 s), called once at build, never raises, repaints only on change | `layout.py::reconcile`, builder `sync()`s |
| REQ-14 | Run enabled/disabled from `STATE` on every page | `bind_enabled_from(STATE, 'can_run')` |
| REQ-15 | Toasts only for transitions this page watched | `reconcile` |
| REQ-16 | Results rebuilds keep the active tab | *pending:* results panels (T-30) |
| REQ-20/21 | Heavy work off the loop, started as a server task that no page owns | `run_job` via `background_tasks.create` + `asyncio.to_thread` |
| REQ-22 | One run at a time, enforced in `run_job` | `can_run` check |
| REQ-23 | Publish data first, then progress, status, generation | `run_job` |
| REQ-24/63 | Reset per-result user edits only after a *different* input succeeds | *pending:* user edits on results |
| REQ-25 | Pin inputs before awaiting | `run_job` builds `PipelineConfig` first |
| REQ-26/27/28 | The worker reports through a callback into a bounded log with a monotonic cursor | `AppState.log`, `pipeline_log.py` |
| REQ-29 | `matplotlib.use("Agg")` before anything draws server-side | the `ml.train` modules the pipeline imports set it at import |
| REQ-30/31 | After any `await`, don't touch a dead page; a dismissed dialog (`None`) means "not now" | `_offer_resume`, data-directory handlers |
| REQ-32 | No file or DB handle held across a dialog | *pending* |
| REQ-33/34 | `nicegui>=3.18`, `reconnect_timeout=30` | `pyproject.toml`, `main.py` |
| REQ-40 | Pixels never go through the websocket; numbers stay at full resolution | `/image`, `/result/<kind>` and `/export/<kind>` HTTP routes |
| REQ-41 | Build tab panels lazily | Depth/Segmentation tabs: the browser fetches their images only when the tab is opened |
| REQ-42/43 | Update figures in place; keep zoom (`uirevision`) | *pending:* histogram (T-30) |
| REQ-44 | No expensive work per slider tick | sliders bind to `STATE`; the overlay repaints in `sync`; viewer zoom runs in the browser |
| REQ-45/46 | Derived caches in state, never persisted; cache-bust regenerated images | `result_images.py` keeps the current result's PNGs in memory; tab URLs carry `?gen=<generation>` |
| REQ-47 | Re-read file lists on demand | opening the image dropdown rescans the folder (`STATE.rescan_images`) |
| REQ-48 | No `format=` on physical-value number fields | scale card |
| REQ-50–57 | Versioned, atomic, never-raising, validated session file; autosave on change | `session.py` |
| REQ-58–61 | Resume is offered (never automatic), once per server start, consumed only by an explicit answer, restored through `STATE` | `layout.py::_offer_resume` |
| REQ-60a | Track *which client* shows the Resume prompt, not just an "offered" flag. A refreshed page's old client lives on for `reconnect_timeout`; a new page takes over when the holder has no socket connection | `_resume['holder']` |
| REQ-62 | Actions with hard-to-undo side effects start off after Run/Resume | *pending* |
| REQ-71 | Models load lazily on the first run and stay cached | `pipeline.py` `_models` (the "loading model" log line is T-13) |

The batch rules (REQ-70, REQ-72–81) are in TODO.md Phase E.

---

## 4. Features and functions (as built)

### 4.1 Header
- **F-01** Branding, version label, **Advanced** switch (bound to `STATE`), **Shut down** button.

### 4.2 Data directory
- **F-10** Image folder: type a path (Enter or blur) or use the native picker. Scans
  `.tif .tiff .png .jpg .jpeg`, sorted by name.
- **F-11** Output folder: typed or picked, kept in `STATE` and the session. Nothing is
  written there yet (T-33).
- **F-12** Image dropdown plus Previous/Next. Opening the dropdown rescans the folder, so
  images added since show up; if the selected image was removed, the first one is selected.
  Selecting an image reads its size and, in per-image mode, loads its saved scale.
- **F-67 (status line)** "Preparing previews N / M" while the TIFF cache fills, hidden when done.

### 4.3 Scale calibration
- **F-20** Draw a scale line on the image with two clicks; hold Shift for a horizontal line.
  Coordinates are full-resolution image pixels at any zoom (verified: 270.4 px at 100% and
  400% vs 270.0 px measured from the pixels). The ends snap to pixel edges and show as
  full-height 1 px guides (a dashed guide follows the cursor while placing), so each can sit
  on an edge of the scale bar.
- **F-26** Nudge a drawn line before Confirm: pick Start or End in the sidebar (or click near
  an end), then arrow keys move it 1 px and Shift+arrow 10 px; the sidebar ‹ › buttons move 1 px.
- **F-21** Known length (µm) ÷ line length (px) = scale (µm/px), stored at full precision.
  The Scale field can be typed into, but a typed value can't be confirmed (B-01).
- **F-22** Confirm saves the scale to `<image_dir>/.fibersight/session.json`, keyed by filename.
- **F-23** "Apply to all images" (locked scale): one scale for every image; it doesn't reset
  on image change.
- Button states: idle → *Draw scale line*; drawing → *Cancel*; drawn → *Retry* / *Confirm*
  plus the Adjust row. Status shows the confirmed µm/px in green, or "Not set" in amber.

### 4.4 ROI crop (Advanced)
- **F-30** Exclude the bottom N% (0–50, in 0.5% steps) of the image, for the metadata bar,
  with a red preview overlay on the Image tab. With the overlay shown, drag its edge on the
  image (row-exact).
- **F-31** The pipeline excludes the cropped rows from every stage
  (`PipelineConfig.roi_crop_bottom_pct`). GUI default 0%; the ML CLI's equivalent
  (`--depth_label_pct`) defaults to 12% (D-04).

### 4.5 Pipeline settings (Advanced)
- **F-40** **Depth masking** switch (default on) and depth threshold: "Auto (Otsu)" on the
  depth map, or a manual 0–255 slider (default 80, the ML default). Pixels above the
  threshold (nearer) are kept. With masking off, the depth stage is skipped. The mask limits
  the model's output and never its input ([ADR 0005](adr/0005-depth-mask-applies-to-model-output.md)).
- **F-42** **Segmentation and measurement**, used by the next run and kept in the session:

  | Setting | Default | Range | Why this default |
  |---|---|---|---|
  | Fiber confidence | 0.50 | 0.05–0.95 | ML CLI default |
  | Minimum region area | 256 px² | 0–4096 | One 16 × 16 model patch. The ML CLIs use 16 px², which let specks outnumber fibers in the statistics |
  | Tile size | 1024 px | 512–2048 | What the model was trained on. At 1536 and 2048 px it called everything fiber on some test images |
  | Tile overlap | 50% | 0–50% | Most repeatable masks on three of six test images (`50-03`, `80-03`, `Dec92022`), about the same on two, less repeatable than 12–25% on `Sample 1` (T-07) |

  "Reset to defaults" restores these four. The defaults are constants at the top of `pipeline.py`.

### 4.6 Run controls
- **F-50** Run pipeline (floating button, bottom right) is enabled when weights are present
  (or `--debug`), an image is loaded, its scale is confirmed, and nothing is running. A hint
  under the Run card says what's missing.
- **F-51** Progress bar and timestamped log, one line per stage (`ok` or the error, with its
  duration, or `skipped`), in the collapsible "Pipeline output" panel.
- The Scope (Single image / Whole folder) and Step-through controls are **displayed but do
  nothing** (B-05; T-42, T-50).

### 4.7 Center tabs
- **F-60** Image: scrollable viewer with named SVG overlay layers (`roi`, `scale`). Zoom
  25–4000% with the buttons or Ctrl/Shift + wheel around the cursor (Ctrl+wheel no longer
  zooms the browser over the image); pixels render sharp from 2 screen px per image px. Zoom
  runs in the browser (`--fs-zoom-<tab>`); the server only shows the percentage.
- **F-68** The Depth map and Segmentation tabs have the same zoom (`center/zoom.py`), each with
  its own level. The two Depth map panes zoom and scroll together. A re-run on the same image
  keeps the zoom; a result from another image resets it.
- **F-61** Images are served over HTTP from `/image`, which refuses paths outside the open
  folder. PNG/JPG are sent as is; TIFFs go through the preview cache (F-67). 8-bit gray is
  unchanged, palette → RGB, 16/32-bit gray is scaled 2–98 percentile to 8-bit (like the ML
  code's `scale_to_u8`). Display only, never used for measurement.
- **F-67** TIFF preview cache (`fibersight/preview.py`, tested in `tests/test_preview.py`):
  - Stored at `<image_dir>/.fibersight/preview/<original name>.png`, not beside the originals
    (a cached `a.png` would collide with a real `a.png` and show up in the folder scan).
  - Rebuilt when the original's mtime is newer. Deleting `.fibersight/preview/` is always safe.
  - Filled in the background as soon as a folder opens: current image, its neighbours, then
    the rest, on 4 threads (75 real TIFFs: 4.4 s; ~2.8 MB each). An uncached view converts on
    demand. Stops when the folder changes; pauses while the pipeline runs.
  - Lossless PNG at full resolution, so scale-bar clicks land on real pixels. A read-only
    image folder falls back to converting in memory.
  - Browsing only: the pipeline reads the original files.
- **F-62** Depth map (Advanced): the image the last result came from, beside its depth map
  (colorized, brighter is nearer), with the threshold applied and the share of pixels kept.
  "Show removed pixels" tints what depth masking removed, in the ROI color. If depth masking
  was off or the stage failed, the tab says so.
- **F-63** Segmentation (Advanced): each region in its own color over the image (50%), the
  region count, and "Mask only" (regions on black).
- Both tabs show the last result with the name of its image, and an amber "not the selected
  image" note when another image is selected (B-04). They repaint when a new result lands.
  Images come from `/result/<kind>` (`depth`, `depth_removed`, `regions`), rendered from
  `STATE.result` in memory and never written to disk.
- **F-64** Results: four stat cards (mean and median MIC diameter, standard deviation,
  regions measured), bound to `STATE.result`. The histogram card is a
  placeholder (T-30). The cards keep showing the last result when another image is
  selected (B-04).
- **F-66** Downloads (Results), enabled once a result has measurements: per-region CSV (MIC and
  min-Feret diameter, area, centroid), annotated PNG (regions tinted, outlined and numbered
  as in the CSV) and a ZIP of both plus a stats JSON with the scale, settings and depth threshold used, and every picture the
  Depth map and Segmentation tabs can show: plain image, depth map, removed pixels, regions
  over the image, mask only (no depth pictures if depth masking was off). Built in memory by
  `/export/<kind>` from `STATE.result` and named after the image the result came from, not
  the selected one.

### 4.8 Model weights
- **F-70** At startup, checks that `weights/depth_anything_v2_small/` and
  `weights/fiber_segmentation/` exist and aren't empty. If not: an amber banner and Run
  disabled; browsing and calibration still work. `--debug` skips the check. Restart after
  adding weights (T-14).

---

## 5. The ML toolkit (`ml/`)

Research code, run from the command line from the repo root. The GUI uses four pieces of
it through `pipeline.py` (§6); the rest is for the model developers. A checkpoint trained on
real SEM data runs through it since 2026-12-16 (TODO T-01). A 2026-12-06 check with CPU-trained checkpoints on synthetic images showed that
all six backbones train, save, load and run inference, and that inference reproduces the
training pipeline. It also found blocking and silently-wrong bugs in packaging, training and
measurement (BUGS.md).

| Area | What exists |
|---|---|
| Models (`ml/model/`) | Texture-SHF backbones: SAM, ViT, Swin/SwinV2, DINOv3, RF-DETR. Each has the original class and an `…Exp` variant for the `shf_exp` protocol. Backbone scales `light / small / base` |
| SHF patchify (`ml/shf/`) | Saliency-driven quadtree patches, Morton (Z-order) sequence, GPU `roi_align` patch extraction, windowed attention support. Methods `base` (uniform grid) and the texture methods `intensity, uniform, canny, bth, wavelet, localvar, psd`. Patch budget from `coverage` |
| Training (`ml/train/`) | `train_comparison.py`: segmentation, one model or a sweep (`--full-run`), `accelerate` multi-GPU, mixed precision, early stopping, resume, auto worker count. `train_classification.py`: image classification with folder, filename or mask-presence labels. `energy_monitor.py`: GPU energy logging |
| Inference | `infer_images.py`: segmentation or classification; reads task, model, SHF method, coverage and class names from the checkpoint; tiles large images with overlap and stitches probabilities (**used by the GUI**). `sam_infer_diameters.py`: image → mask → polygons → diameters, optional Depth Anything background removal, optional tiling (its `load_image_rgb` is used by the GUI) |
| Measurement | `sam_polygon_diameters.py`: from masks or polygon JSON, maximum inscribed circle (`mic`) and minimum Feret (`min_feret`) diameters, overlays, per-instance / per-polygon / per-image CSVs (its min-Feret function is used by the GUI) |
| Dataset prep | `yolo_to_mask.py` (YOLO polygons → masks), `tile_generator.py` (image/mask tiling) |
| Cluster | `batch-run.sh`: Compute Canada SLURM job (prep → tiling → training) |

Commands are in the README. New ML files go in: architectures `ml/model/`, patchify
`ml/shf/`, training `ml/train/`, inference, measurement and dataset prep in `ml/`.
Dependencies go in the base list (anything the pipeline needs) or the `train` extra, weights
in `weights/`. Imports are absolute from the repo root (`from ml.model.sam import …`); run
modules with `python -m ml.<module>`.

---

## 6. The pipeline contract (GUI ↔ ML)

`fibersight/pipeline.py::run_pipeline` is the only function the GUI calls
([ADR 0001](adr/0001-single-seam-between-gui-and-ml.md)). It runs the real models;
`tests/test_pipeline.py` runs it end to end with stand-in models, so no weights are needed
to test it.

```python
run_pipeline(image_path: str, scale_um_per_px: float, config: PipelineConfig,
             on_stage_complete: Callable[[str, StageResult], None] | None) -> PipelineResult
```

`PipelineConfig` = `use_depth`, `depth_threshold_auto`, `depth_threshold_manual`,
`roi_crop_bottom_pct`, `seg_threshold`, `min_area_px`, `tile_size`, `tile_overlap_pct`.
`PipelineResult` = the config it ran with, plus one `StageResult` per stage (`depth`,
`segmentation`, `diameters`), each with `success`, `data`, `error`, `duration_sec` and
`skipped`.

**What it does, stage by stage:**

| Stage | Calls | Fills |
|---|---|---|
| (load) | `ml.sam_infer_diameters.load_image_rgb` (16-bit TIFFs rescaled to 8-bit). The ROI crop rows are excluded from every stage | — |
| depth | `DepthAnythingPredictor` (`weights/depth_anything_v2_small`) → Otsu or manual threshold → keep pixels above it. With masking off: `StageResult(success=True, skipped=True)` | `DepthOutput`: depth map, mask, threshold applied |
| segmentation | `ml.infer_images.load_shf_checkpoint` (cached; under `weights/fiber_segmentation/` it looks for `best_model_*.pth`, then `best_model.pth`, then any `*.pth` or `*.pt`, and fails the run if the first kind it finds matches more than one file) → `predict_segmentation` on each tile of the **original** image. Tiles overlap and fade out toward their edges when blended; a side shorter than a tile is mirrored out to one → fiber confidence threshold → keep the top layer → fill gaps under 256 px², drop regions under the minimum area → connected areas | `SegmentationOutput`: one label per region (enclosed pores stay background), region count, probability map before the depth mask |
| diameters | Per region, × `scale_um_per_px`: MIC from the distance to the nearest non-fiber pixel (pores and the image edge count), min-Feret from `ml.sam_polygon_diameters.min_feret_metrics` | `FiberMeasurement` per region: MIC diameter, min-Feret diameter, area, centroid. Card stats use MIC |

**Result types:** each `FiberMeasurement` describes a *region*, not a single fiber, because
the segmentation is semantic and crossing fibers merge (GLOSSARY; D-02). The field names
(`fiber_id`, `fiber_count`, `instance_mask`) predate that and still say "fiber" or
"instance"; `instance_mask` is a label image with one value per region. There is no orientation or
length (D-05).

**Rules for changing it:**
- Runs in a worker thread: no `nicegui`, no UI, no stdout scraping.
- Calls `on_stage_complete(name, StageResult)` once per entry in `STAGES`, in order (this
  drives progress and the log). Change `STAGES` if the stages change.
- Fails by raising, or by `StageResult(success=False, error=…)` with a message that names
  the cause. A failed stage means the later stages report failure too, so Results shows nothing.
- Measurements are in µm: pixel values × `scale_um_per_px`.
- Models load once (module cache), never per call. torch and `ml` are imported lazily so
  the GUI starts fast. Weights paths are the constants at the top of `pipeline.py`.

---

## 7. Persistence

| Store | File | Holds | Written |
|---|---|---|---|
| Restart session | `.fibersight_session.json` (app folder) | image/output folders, selected image, scale mode and locked scale, ROI crop, mode, depth masking, threshold, and segmentation settings. `version: 1` | on change, from reconcile |
| Scale calibrations | `<image_dir>/.fibersight/session.json` | `images[filename] = {scale_um_per_px, scale_known_length, scale_pixel_distance}` | on Confirm |
| Preview cache | `<image_dir>/.fibersight/preview/*.png` | display PNGs of TIFFs | in the background, on folder open |

- Results are never stored in the session (REQ-51/81,
  [ADR 0004](adr/0004-session-never-stores-results.md)). They will live in the output folder (T-33).
- Bump `SESSION_VERSION` on any incompatible payload change. Old files are then ignored, not migrated.
- On restart, a valid session (folder still exists) is offered back with **Resume / Start
  fresh**. Esc or closing the tab keeps the file and asks again on the next page.

---

## 8. Verification

**Automated** (GUI side; the ML smoke test is T-03):

- `python -m tests.test_session`: session file round-trip and validation, the per-folder scale
  store, restoring a locked scale.
- `python -m tests.test_preview`: TIFF preview cache and 16-bit scaling.
- `python -m tests.test_result_images`: the Depth map / Segmentation renderings and their cache.
- `python -m tests.test_exports`: the download files' contents, and the changed-image error.
- `python -m tests.test_pipeline`: `run_pipeline` end to end on a synthetic image larger than
  one tile, with stand-in models: ROI crop, depth thresholding, depth mask applied after the
  model, tile coverage and blending, speck/gap/pore handling, settings, MIC / min-Feret in µm;
  and that the checkpoint search refuses several candidates.

**Browser checklist.** Run before trusting a release. Passed on 2026-10-27 with the stub
pipeline and four real test images; items 1, 2 (results), 6 and 7 re-checked on 2026-12-06
with synthetic 8- and 16-bit TIFFs. Checks that need real weights or batch are in TODO.md (T-90).

1. Refresh mid-session: the same folder, image, scale and results come back.
2. Second tab: shows the same state, no duplicate "finished" toast.
3. Restart the server → the Resume prompt shows the folder and date. Resume restores the
   folder, image and scale.
4. Esc on the Resume prompt, then refresh → the prompt appears again and the file still exists.
5. Delete the image folder or corrupt the session file → no prompt, no crash (`tests/test_session.py`).
6. A scale line on a zoomed image gives the same pixel distance as unzoomed.
7. `/image` refuses paths outside the open folder.
8. Ctrl+wheel zooms around the cursor on the Image, Depth map and Segmentation tabs, and both
   Depth map panes follow each other (passed 2026-12-16, headless Chrome, real weights).
