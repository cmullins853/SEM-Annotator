# FiberSight Spec v0.4: MVP overview

**What FiberSight is, what it does today, and the rules for building on it.**
Updated 2026-12-06 after a full docs-vs-code review.

This document describes the application **as built**. Work that is planned or unfinished
is in [TODO.md](TODO.md). Defects found in testing are in [BUGS.md](BUGS.md). Older
specs are in `archive/` for history and rationale: the GUI spec v0.2 (2026-04) and the
Synplex resilience spec, which explains *why* each REQ rule exists (incidents H1–H18).

IDs stay stable across all three files, so a feature keeps one ID from TODO to SPEC:

- `F-xx`: features and behavior
- `REQ-xx`: resilience rules, numbered as in `archive/NICEGUI_RESILIENCE_SPEC.md`
- `T-xx` / `B-xx`: TODO items and bugs (in TODO.md / BUGS.md)

---

## 1. The MVP

FiberSight is a local, browser-based app for measuring fiber diameters in SEM images.
The minimum viable product is one complete loop on **a single image**, usable by a
researcher with no command-line experience:

| # | MVP step | State today |
|---|---|---|
| 1 | Open a folder of SEM images and browse them | ✅ Works (§4.2, §4.7) |
| 2 | Calibrate the scale from the embedded scale bar | ✅ Works (§4.3); see B-01..B-03 |
| 3 | Exclude the metadata bar from analysis | ✅ UI works; the pipeline doesn't use it yet |
| 4 | Run the pre-trained model on the image | 🟡 The GUI runs a **stub** (dummy numbers). The model runs only from the command line (§5) |
| 5 | Review the result: summary stats and a diameter histogram | 🟡 Stat cards work, on stub data. No histogram |
| 6 | Export the measurements (CSV, annotated image) | ❌ Buttons exist but do nothing |
| 7 | Close and come back without losing work | ✅ Refresh, extra tabs and restarts are handled (§3, §6) |

Steps 4–6 are the MVP's remaining work: TODO.md Phase B and C. Everything else in this
spec (Advanced views, batch processing) is beyond the MVP.

### Scope and principles

- **Plug and play.** End users never train. Training lives in `ml/` and is run by the model
  developers, who ship weights into `weights/`.
- **Single user, local.** One server process bound to `127.0.0.1`. Multiple tabs are
  allowed, but they share one working set.
- **Basic and Advanced modes.** Basic shows only what a typical user needs. Advanced adds the
  ROI and Pipeline Settings cards and the Depth map and Segmentation tabs.
- **Dark theme only.** One graphite ramp with one blue accent. Every color is defined in
  `fibersight/ui/theme.py`.

---

## 2. Architecture

### 2.1 Repository

| Path | Role |
|---|---|
| `main.py` | Entry point. Sets `STATE.models_ok`, serves `/image`, calls `ui.run` |
| `fibersight/state.py` | `STATE`: all server-side state, plus `run_job` |
| `fibersight/session.py` | Restart session and per-folder scale store (atomic JSON) |
| `fibersight/pipeline.py` | **The GUI/ML seam**: `run_pipeline`, result types, weights paths |
| `fibersight/files.py` | Folder scan, native folder picker (tkinter) |
| `fibersight/preview.py` | TIFF → PNG display cache, 16-bit scaling, background pre-warm |
| `fibersight/ui/` | `layout.py` (page, reconcile loop, Resume), `header.py`, `pipeline_log.py`, `theme.py`, `sidebar/*`, `center/*` |
| `ml/` | Models, SHF patchify, training, command-line inference and measurement, dataset prep, cluster job (§5) |
| `scripts/` | Legacy desktop tools, retired one at a time (`scripts/README.md`) |
| `weights/` | Model weights, git-ignored (`weights/README.md`) |
| `tests/` | `python -m tests.test_session`, `python -m tests.test_preview` (GUI side only) |

`fibersight/` imports `ml/` only inside `pipeline.py`. `ml/` never imports `fibersight/`.

### 2.2 Install (uv, one lockfile)

| Command | Adds | For |
|---|---|---|
| `uv sync` | NiceGUI, numpy, OpenCV, Pillow | GUI, scale calibration, browsing |
| `uv sync --extra inference` | torch, timm, transformers, tqdm | running a trained model |
| `uv sync --extra train` | the inference extra plus torchvision, accelerate, matplotlib, rasterio, nvidia-ml-py | training and dataset prep |

Python 3.13 (`.python-version`). torch comes from PyPI: a CUDA build on Linux, CPU on
Windows and macOS. The Compute Canada job (`ml/batch-run.sh`) uses the cluster's
wheelhouse and Python 3.12, not the lockfile.

### 2.3 State model (three tiers plus outputs)

| Tier | Lives in | Survives | Holds |
|---|---|---|---|
| Page view | builder locals, per-page `page`/`view` dicts | nothing | widget handles, what this page last painted |
| Run state | `STATE` (module level) | refresh, tab switch, reconnect, second tab | working set, settings, job status, log, result |
| Session | `.fibersight_session.json` + `<image_dir>/.fibersight/session.json` | server restart | pointers and user edits, never results |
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
| REQ-16 | Results rebuilds keep the active tab | *pending:* real results (T-30) |
| REQ-20/21 | Heavy work off the loop, started as a server task that no page owns | `run_job` via `background_tasks.create` + `asyncio.to_thread` |
| REQ-22 | One job at a time, enforced in `run_job` | `can_run` check |
| REQ-23 | Publish data first, then progress, status, generation | `run_job` |
| REQ-24/63 | Reset per-result user edits only after a *different* input succeeds | *pending:* user edits on results |
| REQ-25 | Pin inputs before awaiting | `run_job` |
| REQ-26/27/28 | The worker reports through a callback into a bounded log with a monotonic cursor | `AppState.log`, `pipeline_log.py` |
| REQ-29 | `matplotlib.use("Agg")` before anything draws server-side | *pending:* only if the GUI imports matplotlib |
| REQ-30/31 | After any `await`, don't touch a dead page; a dismissed dialog (`None`) means "not now" | `_offer_resume`, data-directory handlers |
| REQ-32 | No file or DB handle held across a dialog | *pending* |
| REQ-33/34 | `nicegui>=3.18`, `reconnect_timeout=30` | `pyproject.toml`, `main.py` |
| REQ-40 | Pixels never go through the websocket; numbers stay at full resolution | `/image` HTTP route |
| REQ-41 | Build tab panels lazily | *pending:* Depth/Segmentation content (T-40, T-41) |
| REQ-42/43 | Update figures in place; keep zoom (`uirevision`) | *pending:* histogram (T-30) |
| REQ-44 | No expensive work per slider tick | sliders bind to `STATE`; the overlay repaints in `sync` |
| REQ-45/46 | Derived caches in state, never persisted; mtime cache-bust for regenerated images | *pending:* overlays of real results |
| REQ-47 | Re-read file lists on demand | re-entering a path rescans (Refresh button: T-61) |
| REQ-48 | No `format=` on physical-value number fields | scale card |
| REQ-50–57 | Versioned, atomic, never-raising, validated session file; autosave on change | `session.py` |
| REQ-58–61 | Resume is offered (never automatic), once per server start, consumed only by an explicit answer, restored through `STATE` | `layout.py::_offer_resume` |
| REQ-60a | Track *which client* shows the Resume prompt, not just an "offered" flag. A refreshed page's old client lives on for `reconnect_timeout`; a new page takes over when the holder has no socket connection | `_resume['holder']` |
| REQ-62 | Actions with hard-to-undo side effects start off after Run/Resume | *pending* |

The batch rules (REQ-70–81) are in TODO.md Phase E.

---

## 4. Features and functions (as built)

### 4.1 Header
- **F-01** Branding, version label, **Advanced** switch (bound to `STATE`), **Shut down** button.

### 4.2 Data directory
- **F-10** Image folder: type a path (Enter or blur) or use the native picker. Scans
  `.tif .tiff .png .jpg .jpeg`, sorted by name.
- **F-11** Output folder: typed or picked, kept in `STATE` and the session. Nothing is
  written there yet.
- **F-12** Image dropdown plus Previous/Next. Selecting an image reads its size and, in
  per-image mode, loads its saved scale.
- **F-67 (status line)** "Preparing previews N / M" while the TIFF cache fills, hidden when done.

### 4.3 Scale calibration
- **F-20** Draw a line on the image with two clicks; hold Shift for a horizontal line.
  Coordinates are full-resolution image pixels at any zoom (verified: 270.4 px at 100% and
  400% vs 270.0 px measured from the pixels).
- **F-21** Known length (µm) ÷ line length (px) = µm/px, stored at full precision.
- **F-22** Confirm saves the scale to `<image_dir>/.fibersight/session.json`, keyed by filename.
- **F-23** "Apply to all images" (locked mode): one scale for every image; it doesn't reset
  on image change.
- Button states: idle → *Draw scale line*; drawing → *Cancel*; drawn → *Retry* / *Confirm*.
  Status shows the confirmed µm/px in green, or "Not set" in amber.

### 4.4 ROI crop (Advanced)
- **F-30** Exclude the bottom N% (0–50) of the image, for the SEM metadata bar, with a red
  preview overlay on the Image tab.
- **F-31** The value is passed to `run_pipeline` as `PipelineConfig.roi_crop_bottom_pct`.
  The stub ignores it. GUI default 0%; the ML CLI's equivalent (`--depth_label_pct`) defaults to 12%.

### 4.5 Pipeline settings (Advanced)
- **F-40** Depth threshold: "Auto (Otsu)" checkbox and a manual 0–255 slider, passed in
  `PipelineConfig`. **UI only:** the ML code has no Otsu mode (fixed threshold, default 80),
  and the stub ignores both values.

### 4.6 Run controls
- **F-50** Run pipeline (floating button, bottom right) is enabled when weights are present
  (or `--debug`), an image is loaded, its scale is confirmed, and nothing is running. A hint
  under the Run card says what's missing.
- **F-51** Progress bar and timestamped log, one line per stage, in the collapsible
  "Pipeline output" panel.
- The Scope (Single image / Whole folder) and Step-through controls are **displayed but do
  nothing** (T-42, T-43, T-50).

### 4.7 Center tabs
- **F-60** Image: zoom (50–500%, buttons), scrollable, with named SVG overlay layers (`roi`, `scale`).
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
- **Depth map / Segmentation** (Advanced): placeholder panels (T-40, T-41).
- **F-64** Results: four stat cards (mean, median, standard deviation, regions measured),
  bound to `STATE.result`. The histogram card and the three export buttons are placeholders
  (T-30, T-32).

### 4.8 Model weights
- **F-70** At startup, checks that `weights/depth_anything_v2_small/` and
  `weights/fiber_segmentation/` exist and aren't empty. If not: an amber banner and Run
  disabled; browsing and calibration still work. `--debug` skips the check. Restart after
  adding weights.

---

## 5. The ML toolkit (`ml/`)

Research code, run from the command line from the repo root. **None of it is wired into
the GUI yet.** No checkpoint trained on real SEM data has been run through the Dec 2026
model, SHF and inference rewrite (TODO T-01). A 2026-12-06 check with CPU-trained checkpoints
on synthetic images showed that all six backbones train, save, load and run inference, and
that inference reproduces the training pipeline. It also found blocking and
silently-wrong bugs in packaging, training and measurement (BUGS.md B-10..B-69).

| Area | What exists |
|---|---|
| Models (`ml/model/`) | Texture-SHF backbones: SAM, ViT, Swin/SwinV2, DINOv3, RF-DETR. Each has the original class and an `…Exp` variant for the `shf_exp` protocol. Backbone scales `light / small / base` |
| SHF patchify (`ml/shf/`) | Saliency-driven quadtree patches, Morton (Z-order) sequence, GPU `roi_align` patch extraction, windowed attention support. Methods `base` (uniform grid) and the texture methods `intensity, uniform, canny, bth, wavelet, localvar, psd`. Patch budget from `coverage` |
| Training (`ml/train/`) | `train_comparison.py`: segmentation, one model or a sweep (`--full-run`), `accelerate` multi-GPU, mixed precision, early stopping, resume, auto worker count. `train_classification.py`: image classification with folder, filename or mask-presence labels. `energy_monitor.py`: GPU energy logging |
| Inference | `infer_images.py`: segmentation or classification; reads task, model, SHF method, coverage and class names from the checkpoint. `sam_infer_diameters.py`: image → mask → polygons → diameters, optional Depth Anything background removal, optional tiling |
| Measurement | `sam_polygon_diameters.py`: from masks or polygon JSON, maximum inscribed circle (`mic`) and minimum Feret (`min_feret`) diameters, overlays, per-instance / per-polygon / per-image CSVs |
| Dataset prep | `yolo_to_mask.py` (YOLO polygons → masks), `tile_generator.py` (image/mask tiling) |
| Cluster | `batch-run.sh`: Compute Canada SLURM job (prep → tiling → training) |

Commands are in the README. New ML files go in: architectures `ml/model/`, patchify
`ml/shf/`, training `ml/train/`, inference, measurement and dataset prep in `ml/`.
Dependencies go in the `inference` or `train` extra, weights in `weights/`. Imports are
absolute from the repo root (`from ml.model.sam import …`); run modules with
`python -m ml.<module>`.

---

## 6. The pipeline contract (GUI ↔ ML)

`fibersight/pipeline.py::run_pipeline` is the only function the GUI calls. Today it is a
**stub** that returns fixed dummy data (47 fibers, mean 1.24 µm).

```python
run_pipeline(image_path: str, scale_um_per_px: float, config: PipelineConfig,
             on_stage_complete: Callable[[str, StageResult], None] | None) -> PipelineResult
```

`PipelineConfig` = `depth_threshold_auto`, `depth_threshold_manual`, `roi_crop_bottom_pct`.
`PipelineResult` = one `StageResult` per stage (`depth`, `segmentation`, `diameters`),
each with `success`, `data`, `error`, `duration_sec`.

**Rules for the real implementation:**
- Runs in a worker thread: no `nicegui`, no UI, no stdout scraping.
- Calls `on_stage_complete(name, StageResult)` once per entry in `STAGES`, in order (this
  drives progress and the log). Change `STAGES` if the stages change.
- Fails by raising, or by `StageResult(success=False, error=…)` with a message that names
  the cause. A failed stage means the later stages report failure too, so Results shows nothing.
- Measurements are in µm: pixel values × `scale_um_per_px`.
- Models load once (module cache), never per call. Weights paths are the constants at the
  top of `pipeline.py`.

**What the ML code does for one image** (`ml/sam_infer_diameters.py`):
1. *(optional)* Depth Anything V2 → depth map → fixed threshold → masked image; the bottom
   `label_pct`% is excluded.
2. Resize the whole image to target_size² (aspect ratio not kept), compute the SHF saliency
   map, build the quadtree, extract patches, run the segmentation model → probability map →
   resize back to the original size.
3. Threshold (0.5) → binary mask → outer contours ≥ `min_area` (16 px) → polygons.
4. Per polygon: area, perimeter, centroid, MIC diameter, min-Feret diameter, plus the
   geometry to draw them.

The result types in `pipeline.py` predate the ML code and don't match it. Resolving that
is part of Phase B (TODO.md T-10 and decisions D-01..D-06):

| GUI type | ML output |
|---|---|
| `SegmentationOutput.instance_mask` (one label per fiber) | Semantic binary mask; one *polygon* per connected region, so crossing fibers merge |
| `FiberMeasurement.orientation_deg`, `length_um` | Not computed |
| `FiberMeasurement.diameter_um` (one value) | Two methods: MIC and min-Feret |
| `DepthOutput.threshold_value` from Otsu | Fixed user threshold |

---

## 7. Persistence

| Store | File | Holds | Written |
|---|---|---|---|
| Restart session | `.fibersight_session.json` (app folder) | image/output folders, selected image, scale mode and locked scale, ROI, mode and settings toggles. `version: 1` | on change, from reconcile |
| Scale calibrations | `<image_dir>/.fibersight/session.json` | `images[filename] = {scale_um_per_px, scale_known_length, scale_pixel_distance}` | on Confirm |
| Preview cache | `<image_dir>/.fibersight/preview/*.png` | display PNGs of TIFFs | in the background, on folder open |

- Results are never stored in the session (REQ-51/81). They will live in the output folder (T-33).
- Bump `SESSION_VERSION` on any incompatible payload change. Old files are then ignored, not migrated.
- On restart, a valid session (folder still exists) is offered back with **Resume / Start
  fresh**. Esc or closing the tab keeps the file and asks again on the next page.

---

## 8. Verification checklist

Run in a browser before trusting a release. Passed on 2026-10-27 with the stub pipeline
and four real test images; items 1, 2 (results), 6 and 7 re-checked on 2026-12-06 with
synthetic 8- and 16-bit TIFFs. Checks that need the real pipeline or batch are in TODO.md (T-90).

1. Refresh mid-session: the same folder, image, scale and results come back.
2. Second tab: shows the same state, no duplicate "finished" toast. (Run disabled on both
   *while running* is untested: the stub finishes instantly.)
3. Restart the server → the Resume prompt shows the folder and date. Resume restores the
   folder, image and scale.
4. Esc on the Resume prompt, then refresh → the prompt appears again and the file still exists.
5. Delete the image folder or corrupt the session file → no prompt, no crash (`tests/test_session.py`).
6. A scale line on a zoomed image gives the same pixel distance as unzoomed.
7. `/image` refuses paths outside the open folder.
