# FiberSight TODO

Planned and unfinished work. What already works is in [SPEC.md](SPEC.md); defects are in
[BUGS.md](BUGS.md). Feature IDs (`F-xx`) and rule IDs (`REQ-xx`) match the spec, so an item
keeps its ID when it moves into SPEC.md as done.

**MVP** marks what the single-image MVP needs (SPEC §1). Everything else comes after it.

Updated 2026-12-16.

---

## Open decisions

The answers become F-requirements in SPEC.md. D-01, D-03, D-06 and D-07 were answered on
2026-12-05 and are recorded in SPEC.md §4.5 and §6.

| ID | Question | Notes |
|---|---|---|
| D-02 | **"Fiber count" vs polygon count.** Segmentation is semantic, so crossing fibers merge into one polygon. Call it "fiber count", relabel it "regions", or does the model need instance output? | Connor. Today the card reads "Regions measured" (GLOSSARY: Region) |
| D-04 | **Bottom-crop default.** GUI 0% vs ML 12%? | On both Zeiss test images the bar is the bottom 10.2%. Bar heights vary by instrument (the JPG sample has none), so auto-detecting the bar may beat any default. F-31 |
| D-05 | **Orientation and length.** The v0.2 GUI spec promised per-fiber orientation and length; the ML code computes neither. Future metric (needs skeletonization), or drop for good? | Interim (2026-12-05): dropped from `FiberMeasurement`; confirm |
| D-08 | **GPU on Windows.** The locked torch is CPU-only on Windows. Fast enough, or add a CUDA (or Intel XPU) torch index? | |
| D-09 | **Weights distribution.** Release download, Hugging Face, Git LFS? How big is the checkpoint? | The December 2026 SAM checkpoint is 1.03 GB |
| D-10 | **Paper scope.** Is the GUI a companion tool (appendix) or a core contribution? | Open since the v0.2 GUI spec |
| D-11 | **Which model and SHF method ship in the GUI?** `ml/` now trains six backbones × eight methods, for segmentation and classification. The GUI needs one segmentation checkpoint, and `weights/README.md` assumes SAM | New with the Dec 2026 ML rewrite. Testing so far uses SAM with `bth` at coverage 0.5, which misses too much to ship as is (B-70) |
| D-12 | **Does the GUI use classification at all?** `ml/infer_images.py` added image classification. Is there a GUI feature for it (e.g. flag images without fibers), or is it research-only? | New with the Dec 2026 ML rewrite |
| D-13 | **How were Connor's better-looking results made?** Which command, images and checkpoint, and were depth masking and tiling on? | Connor. With the app's old settings the CLI gives nearly the same mask as the app did, so the difference must be in the settings, images or weights |
| D-14 | **Is 256 px² the right minimum region area?** It drops specks, but also real fibers shorter or thinner than that (a 5 px fiber must be 52 px long to count) | Brenden/Connor. Adjustable in Pipeline settings (F-42). May be better set in µm² or relative to the fiber width |
| D-15 | **Should the model be trained on depth-masked images?** It would then expect masked input, and ADR 0005 would need revisiting | Connor |

---

## Phase 0: Validate the ML code with a real checkpoint (MVP)

- [ ] **T-01** Run a checkpoint trained on real tiles on real SEM images. Done 2026-12-16 for
  the masks, checked by eye on the six images in `test-images/` (B-70..B-73). Left: compare the
  diameters with a few hand measurements.
- [ ] **T-06** Label fibers by hand on a few of the `test-images/` and score the pipeline
  against them (mask IoU and diameter error). Every segmentation default was chosen without
  ground truth, from fewer specks and more repeatable masks, which is not the same as accuracy.
  **Open: who labels them, Brenden or Connor?**
- [ ] **T-07** With T-06's labels, re-test what was left out of the 2026-12-16 change:
  - Averaging each tile with its flipped copies: more repeatable than 25% overlap alone on all
    five images tried, but 4× slower, and worse than 50% overlap on `80-03-500x-101.tif`.
  - The 2–98 percentile contrast stretch used in training (B-24): better on `50-03-10um01.tif`,
    worse on both 500x `Sample` images and `80-03-500x-101.tif`.
  - Overlap, fiber confidence and minimum area defaults. `Sample 1_500x_1_04.tif` went from 88%
    of the top layer marked as fiber to 74%; find out whether that was real fiber.
- [ ] **T-02** Fix the ML bugs in BUGS.md (B-12 onward), Blockers first. Before training the
  checkpoint that will ship, fix at least the loss (B-20), split leakage (B-21), edge-tile
  stretching (B-22) and the train/inference preprocessing mismatch (B-24); a model trained
  with them would have to be retrained.
- [ ] **T-05** Fix the remaining measurement bugs (B-60..B-66). The GUI no longer has the
  filled holes or the stretching; both remain in the CLIs. It still has the quantization bias
  (B-63) and one diameter per merged region (B-61).
- [ ] **T-03** Add an automated ML smoke test under `tests/`: build each model with random
  weights on CPU, save a checkpoint in the training format, run inference on a synthetic
  image, check output shapes. Catches train/infer format drift without a GPU.
- [ ] **T-04** Vendor or document the Swin-Transformer dependency (BUGS.md B-12).

---

## Phase B: Finish wiring the model into the GUI

`run_pipeline` runs the real models since 2026-12-05 (SPEC §6). What's left:

- [ ] **T-13** (F-71) Log "loading model" on the first run, which can take a while (REQ-71).
  Lazy loading and caching are done.
- [ ] **T-14** (F-72) Re-check weights without a restart.
- [ ] **T-15** Fold duplicated helpers into one place: `GDTModelWrapper`,
  `reconstruct_batch_preds` and `_autocast_ctx` (inference and training),
  `get_scaling_params`/`scale_to_u8` (inference and tiling). Move `DepthAnythingPredictor`
  from `scripts/` into `ml/`. Stop the inference modules importing `ml.train.*`, so
  matplotlib and torchvision can leave the base install.
- [ ] **T-16** (F-31) Set the ROI crop default per D-04 (the pipeline already honors it).
- [ ] **T-18** (F-41) Diameter method setting, if users need it: the cards show MIC and
  min-Feret is computed per region but not shown.
- [ ] **T-21** Bring the CLIs in line with the GUI pipeline (mask after the model, blended
  tiles, pores kept), or move those steps from `pipeline.py` into `ml/` so both share them.
  Connor's call, since it changes `ml/`.
- [ ] **T-20** Decide D-08, D-09 and D-11, then update the install instructions and
  `weights/README.md` (which today describes only the SAM checkpoint layout).

## Phase C: Results and exports (MVP)

- [ ] **T-30** (F-64) Diameter histogram: Plotly, built from the measurement table, never from
  pixels (REQ-40). Update in place and keep zoom (REQ-42/43). Keep the active results tab
  across rebuilds (REQ-16).
- [ ] **T-31** (F-65) Advanced results panels: per-region table and an annotated overlay
  (MIC circles / Feret lines, like `ml/sam_polygon_diameters.py::draw_measurements`) as an
  `annotations` SVG layer on the Image tab.
- [ ] **T-33** Write each run's outputs to the output folder (masks, polygons, CSV, overlay).
  Decide whether Run requires an output folder; today it doesn't ask for one.
- [ ] **T-34** (F-80) On image switch, if results exist in the output folder, show "already
  processed" and the summary without re-running.
- [ ] **T-35** Tie the displayed result to the image it came from: clear it, or label it, when
  another image is selected (BUGS.md B-04).

## Phase D: Advanced views

- [ ] **T-40** (F-62) Depth map tab: live threshold preview (debounced), so the threshold can
  be tuned without a full run. The side-by-side view and removed-pixel overlay are built.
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

- [ ] **T-90** Remaining browser checks. Real weights are available now, so 2b and 8–10 can be
  run; 11 and 12 need batch processing (numbered as in the old checklist):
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
