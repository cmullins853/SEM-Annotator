# FiberSight TODO

Planned and unfinished work. What already works is in [SPEC.md](SPEC.md); defects are in
[BUGS.md](BUGS.md). Feature IDs (`F-xx`) and rule IDs (`REQ-xx`) match the spec, so an item
keeps its ID when it moves into SPEC.md as done.

**MVP** marks what the single-image MVP needs (SPEC §1). Everything else comes after it.

Updated 2026-12-06.

---

## Decisions needed (before Phase B)

The answers become F-requirements in SPEC.md.

| ID | Question | Notes |
|---|---|---|
| D-01 | **Which diameter goes on the summary cards?** MIC (the ML CLI default), min-Feret, or both? | Proposal: MIC on the cards, both in the table and CSV |
| D-02 | **"Fiber count" vs polygon count.** Segmentation is semantic, so crossing fibers merge into one polygon. Call it "fiber count", relabel it "regions", or does the model need instance output? | |
| D-03 | **Depth threshold "Auto".** Implement Otsu on the depth map, or drop "Auto" and default the slider to the ML default (80)? Should depth preprocessing be optional, as it is in the CLI? | F-40 |
| D-04 | **Bottom-crop default.** GUI 0% vs ML 12%? | On both Zeiss test images the bar is the bottom 10.2%. Bar heights vary by instrument (the JPG sample has none), so auto-detecting the bar may beat any default. F-31 |
| D-05 | **Orientation and length.** v0.2 promised per-fiber orientation and length; the ML code computes neither. Future metric (needs skeletonization), or drop from the result type? | |
| D-06 | **Large images.** The single pass resizes to the target size (non-square images are stretched). The tiled path measures per tile, so fibers are cut at tile edges. Which path does the GUI use, and above what size? | |
| D-07 | **Inference in the base install?** Should `inference` move into the base dependencies once Phase B lands, so `uv sync` is enough? | |
| D-08 | **GPU on Windows.** The locked torch is CPU-only on Windows. Fast enough, or add a CUDA (or Intel XPU) torch index? | |
| D-09 | **Weights distribution.** Release download, Hugging Face, Git LFS? How big is the checkpoint? | |
| D-10 | **Paper scope.** Is the GUI a companion tool (appendix) or a core contribution? | Open since v0.2 |
| D-11 | **Which model and SHF method ship in the GUI?** `ml/` now trains six backbones × eight methods, for segmentation and classification. The GUI needs one segmentation checkpoint, and `weights/README.md` assumes SAM | New with the Dec 2026 ML rewrite |
| D-12 | **Does the GUI use classification at all?** `ml/infer_images.py` added image classification. Is there a GUI feature for it (e.g. flag images without fibers), or is it research-only? | New with the Dec 2026 ML rewrite |

---

## Phase 0: Validate the ML code with a real checkpoint (MVP)

The Dec 2026 rewrite of the models, SHF patchify, training and inference has never been run
against a trained checkpoint. Do this before wiring the GUI to it.

- [ ] **T-01** Train (or take an existing) small SAM-SHF checkpoint on real tiles, then run
  `ml.infer_images` and `ml.sam_infer_diameters` on real SEM images. Check the masks by eye
  and the diameters against a few hand measurements.
- [ ] **T-02** Fix the ML bugs in BUGS.md (B-10 onward), Blockers first. Before training the
  checkpoint that will ship, fix at least the loss (B-20), split leakage (B-21), edge-tile
  stretching (B-22) and the train/inference preprocessing mismatch (B-24); a model trained
  with them would have to be retrained.
- [ ] **T-05** Fix the measurement bugs the GUI will inherit (B-60..B-66): filled holes,
  min-Feret instances, quantization bias, full-image squashing, tiling, `fixed_length`.
- [ ] **T-03** Add an automated ML smoke test under `tests/`: build each model with random
  weights on CPU, save a checkpoint in the training format, run inference on a synthetic
  image, check output shapes. Catches train/infer format drift without a GPU.
- [ ] **T-04** Fill in `pyproject.toml` with the packages the ML code imports but the extras
  don't install (BUGS.md B-10, B-11), and vendor or document the
  Swin-Transformer dependency (B-12).

---

## Phase B: Wire the model into the GUI (MVP)

- [ ] **T-10** Update the result types in `pipeline.py` to match the ML output (SPEC §6 table),
  following D-01, D-02, D-05.
- [ ] **T-11** In `ml/sam_infer_diameters.py`, split the per-image function into a pure function
  (RGB array + params → probability map + polygon rows). Keep the CLI as a thin wrapper that
  writes files.
- [ ] **T-12** Replace the stub `run_pipeline` with a call to that function. Map rows into the
  GUI types; report each stage through `on_stage_complete`.
- [ ] **T-13** (F-71) Load models lazily on the first run, cache them in the worker, and log
  "loading model" (REQ-71).
- [ ] **T-14** (F-72) Re-check weights without a restart.
- [ ] **T-15** Fold duplicated helpers into one place: model wrappers and
  `reconstruct_batch_preds` (inference and training), `get_scaling_params`/`scale_to_u8`
  (inference and tiling). Move `DepthAnythingPredictor` from `scripts/` into `ml/`.
- [ ] **T-16** (F-31) Make the pipeline honor the bottom crop; set the default per D-04.
- [ ] **T-17** (F-40) Make the pipeline honor the depth threshold; implement or remove "Auto" per D-03.
- [ ] **T-18** (F-41) Diameter method setting: MIC / min-Feret / both, per D-01.
- [ ] **T-19** (F-42) Probability threshold (ML default 0.5) and minimum polygon area
  (16 px²), if users need them.
- [ ] **T-20** Decide D-07..D-09 and update the install instructions and `weights/README.md`
  (which today describes only the SAM checkpoint layout).

## Phase C: Results and exports (MVP)

- [ ] **T-30** (F-64) Diameter histogram: Plotly, built from the measurement table, never from
  pixels (REQ-40). Update in place and keep zoom (REQ-42/43). Keep the active results tab
  across rebuilds (REQ-16).
- [ ] **T-31** (F-65) Advanced results panels: per-polygon table and an annotated overlay
  (MIC circles / Feret lines, like `ml/sam_polygon_diameters.py::draw_measurements`) as an
  `annotations` SVG layer on the Image tab.
- [ ] **T-32** (F-66) Wire the export buttons: per-polygon CSV, annotated PNG, stats JSON, ZIP of all.
- [ ] **T-33** Write each run's outputs to the output folder (masks, polygons, CSV, overlay).
  Decide whether Run requires an output folder; today it doesn't ask for one.
- [ ] **T-34** (F-80) On image switch, if results exist in the output folder, show "already
  processed" and the summary without re-running.
- [ ] **T-35** Tie the displayed result to the image it came from: clear it, or label it, when
  another image is selected (BUGS.md B-04).

## Phase D: Advanced views

- [ ] **T-40** (F-62) Depth map tab: original | depth map side by side, mask overlay toggle,
  live threshold preview (debounced). Build lazily (REQ-41).
- [ ] **T-41** (F-63) Segmentation tab: mask overlay on the image, polygon count badge,
  "mask only" toggle. Build lazily.
- [ ] **T-42** (F-53) Step-through mode: pause after each stage with "Next stage ▶". The
  switch exists but does nothing; hide it until this lands.
- [ ] **T-43** (F-52) Stop button: cooperative cancel between stages (and images, REQ-77).

## Phase E: Batch processing

The Scope toggle ("Whole folder") exists but does nothing; hide it until this lands.

- [ ] **T-50** (F-90) Batch preview table before starting: every image, its calibration (locked
  scale or saved per-image scale), and a checkbox to exclude it. Uncalibrated images in
  per-image mode are ineligible.
- [ ] **T-51** (REQ-70) The GUI talks to the backend through `submit / status / cancel /
  results`; the reconcile loop polls status.
- [ ] **T-52** (REQ-72) The batch spec (image list + content hashes, model id + weights hash,
  all params) is the key. Any change = a new batch.
- [ ] **T-53** (REQ-73/74) `<output_dir>/<batch>/manifest.json` tracks each image as
  pending/done/failed with its output path and error. Write each output atomically, then mark it done.
- [ ] **T-54** (REQ-75/76) Resume skips verified work; the Resume prompt shows "143 / 500 done
  (2 failed)". A manifest left `running` with no live worker shows as `interrupted`.
- [ ] **T-55** (REQ-77) Cooperative cancel between images leaves a resumable `cancelled` manifest (T-43).
- [ ] **T-56** (REQ-78) One bad image (decode error, OOM) is marked failed and the batch
  continues. Failed images can be retried.
- [ ] **T-57** (REQ-79) Partial results are viewable while the batch runs, refreshed on a cheap counter.
- [ ] **T-58** (F-91) Combined CSV for all images and a pass/fail summary.
- [ ] **T-59** (REQ-80/81) Key image edits (scale, ROI) by content hash; recompute derived
  measurements instead of storing them.

## Phase F: Retire the legacy scripts

- [ ] **T-70** Delete `scripts/` one tool at a time, per the checklist in `scripts/README.md`.
  `scale_pixel_calc.py` can go now; `depth_anything_remover.py` after T-15 and T-40;
  `background_remover.py` once intensity thresholding is confirmed unneeded.

---

## Smaller GUI items (any time)

- [ ] **T-60** (F-02) Settings dialog (gear). Contents TBD; nothing needs it yet.
- [ ] **T-61** (F-14) Refresh button to rescan the folder (REQ-47).
- [ ] **T-62** (F-13) Calibration status per image in the dropdown (green/amber dot), from the scale store.
- [ ] **T-63** (F-24) Clear/reset a confirmed scale.
- [ ] **T-64** (F-25) Key calibrations by content hash instead of filename (REQ-80), so renames
  keep them. Switch the preview cache key at the same time.
- [ ] **T-65** Optional preview CLI: `python -m fibersight.preview <dir>` for very large folders.
- [ ] **T-66** Show progress when the "Pipeline output" panel is collapsed (the progress bar
  lives inside it, closed by default).

## Testing

- [ ] **T-90** Remaining browser checks, once the real pipeline exists (numbered as in the old checklist):
  - 2b. Run is disabled on both tabs *while* a run is in progress.
  - 8. Refresh during a real (multi-second) run: progress continues live, results land.
  - 9. Background the tab > 60 s mid-run, return: same page.
  - 10. The websocket payload of a results refresh (dev tools → WS) doesn't grow with image size.
  - 11. (batch) Kill the server mid-batch, Resume → done images skipped; final results equal an uninterrupted run.
  - 12. (batch) Change one parameter, then Resume → treated as a new batch.
- [ ] **T-91** Unit tests for `AppState` scale logic (locked/per-image switching, folder change),
  which is where B-02 and B-03 live.

## v2 ideas

- Drawable rectangle/polygon ROI instead of the bottom-% slider (F-32).
- Results gallery and side-by-side comparison of two images.
- Node (crossover) detection, diameter profiles along fibers, porosity.
- Batch-level group statistics across samples.
- Performance profiling / GPU utilization feedback.
