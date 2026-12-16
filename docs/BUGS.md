# FiberSight bugs

Defects found in testing. Planned work is in [TODO.md](TODO.md); what works is in [SPEC.md](SPEC.md).

**Severity:** **Blocker** = crashes or can't run · **Wrong** = runs but gives silently wrong
results · **Risk** = likely problem or untested edge · **Minor**.
**Evidence:** *Reproduced* = triggered and observed · *Code* = found by reading the code.
Every entry is **open** unless marked otherwise. When you fix one, delete it (the commit is the record).

## How these were found (2026-12-06)

- **GUI:** the app was driven in headless Chromium against the stub pipeline, with synthetic
  8- and 16-bit TIFFs.
- **ML:** no trained checkpoint existed yet, so real checkpoints were made by running
  `ml/train/train_comparison.py` and `train_classification.py` on CPU on synthetic line
  images (light backbones, 256 px, 1–80 epochs). Those checkpoints were then run through
  `ml.infer_images` and `ml.sam_infer_diameters`. Diameter code was checked against
  synthetic masks of known width. Pretrained-weight downloads were blocked (offline).
- **What passed:** all six backbones train, save, load and run inference on CPU. Inference
  matches the training data pipeline (max probability difference 0.016 on a square image).
  Morton ordering, quadtree coverage, `roi_align` and mask reconstruction are correct.
  State-dict keys and stored SHF parameters round-trip.
- **Not tested:** real SEM data, GPU/flash-attention paths, pretrained weights, the legacy
  (pre-`shf_exp`) SAM loader.

**2026-12-16:** the December 2026 SAM checkpoint was run through the GUI pipeline and
`ml.infer_images` on the six real images in `test-images/`, on CPU. B-70 to B-73 and the
real-image notes on B-24, B-43, B-63 and B-67 come from that. There are no labeled masks for
those images, so accuracy wasn't measured.

---

## GUI (`fibersight/`)

### B-01 · Wrong · Reproduced: manual µm/px entry can't be confirmed
`ui/sidebar/scale_calibration.py`. The **Confirm** button only appears after a line is
drawn. Typing a value in the Scale field when idle does nothing, so "manual µm/px
entry" doesn't work, and a typed value looks applied but isn't.
*Expected:* Confirm is available whenever the Scale field holds a valid value.

### B-02 · Wrong · Reproduced: locked scale carries over to a different folder
`state.py::set_image_dir`. With "Apply to all images" on, opening a different folder keeps
the old scale, and Run is enabled on images from another instrument or magnification.
*Expected:* the locked scale belongs to its folder. Clear it on folder change (or ask).

### B-03 · Wrong · Reproduced: unlocking keeps the locked scale on uncalibrated images
`state.py` / `scale_calibration.py`. Turning "Apply to all images" off leaves the locked
value in `STATE`, so an image with no saved scale shows as calibrated and Run is enabled.
Nothing is saved for that image.
*Expected:* switching to per-image reloads the current image's saved scale (or "Not set").

### B-04 · Wrong · Reproduced: Results show the previous image's numbers
`state.py::select_image`. After running image A and selecting image B, the Results tab still
shows A's stats, with nothing saying which image they belong to. Misleading now that
the pipeline produces real results. See TODO T-35.

### B-05 · Minor · Reproduced: placeholder controls look live
Scope ("Whole folder") and Step-through respond to clicks but do nothing. Hide or disable
them until they're wired (TODO T-42, T-50).

---

## Packaging and cluster

| ID | Sev | Ev | Bug | Where |
|---|---|---|---|---|
| B-12 | Blocker | Reproduced | **swin/swinv2 need an external Microsoft Swin-Transformer checkout** that isn't vendored or a dependency: "Swin-Transformer repo not found" | `train_comparison.py:94-118`, `ml/model/swin.py:182` |
| B-13 | Blocker | Reproduced | **`tile_generator.py` imports tkinter at top level**, even with `--no-gui`; crashes on Pythons without Tk (this venv; possibly Compute Canada) | `ml/tile_generator.py:6` |
| B-14 | Blocker | Reproduced | **`batch-run.sh` has a syntax error**: unquoted `(…)` in an `echo`. The job runs prep and tiling, then dies before training (`bash -n` fails) | `ml/batch-run.sh:40` |
| B-15 | Risk | Code | **`batch-run.sh` logistics:** 2 h limit vs `--epochs 1000 --patience 100`; outputs and log live only in `$SLURM_TMPDIR` and are copied out at the end, so a timeout loses everything; `$SCRATCH/runs` and `/logs` are never created; the code is copied from `$HOME/sem_annotator` (lowercase) | `ml/batch-run.sh` |
| B-16 | Risk | Reproduced | **Training failures exit 0.** Every session exception is caught and printed, so SLURM reports success | `train_comparison.py:1776`, `train_classification.py:983` |

---

## Training (`ml/train/`, dataset prep)

| ID | Sev | Ev | Bug | Where |
|---|---|---|---|---|
| B-20 | Wrong | Reproduced | **Area-weighted Dice loss is wrong** (on by default). Prediction and target are both multiplied by the weights, so the intersection is weighted w² and the denominator w. The loss goes negative (a perfect prediction scores −0.78 to −2.9) and pushes small quadtree leaves, which sit on fiber edges and thin fibers, toward background. Fix: inter = Σw·p·g, denom = Σw·p + Σw·g. Workaround: `--no-area-weighted-loss` | `train_comparison.py:694-697` |
| B-21 | Wrong | Code | **Train/val/test split leaks.** Tiles are shuffled individually, so neighbouring tiles of one micrograph (`{src}_tile_{r}_{c}`) land in train, val and test. Val/test IoU, early stopping and best-checkpoint choice are all optimistic. Split by source image | `train_comparison.py:1123`, `train_classification.py:678` |
| B-22 | Wrong | Code | **Edge tiles are stretched.** `tile_generator` saves partial edge tiles (e.g. 1024×300) unpadded; the dataset resizes them to square, which changes fiber width along one axis | `tile_generator.py:153`, `train_comparison.py:363` |
| B-23 | Blocker | Reproduced | **Checkpoints can record the wrong architecture**, and inference then crashes ("size mismatch" / unexpected `blocks.8.*`). The builders quietly upgrade dims (dinov3 `--pretrained` → small, depth 12; classification sam `--pretrained` → base), but the checkpoint stores the requested preset | `train_comparison.py:1234,1382`, `train_classification.py:710,753`, `ml/model/dino.py:320` |
| B-24 | Wrong | Reproduced | **Intensity preprocessing differs between training and inference.** `tile_generator` stretches every tile 2–98 percentile (8-bit too); inference stretches only >8-bit input, so 8-bit images go in raw. A raw 16-bit image on the training path becomes all white. A 16-bit copy of a test image dropped IoU 0.90 → 0.79. Nothing in the checkpoint records the stretch. On real images (2026-12-16), adding the stretch at inference helped `50-03-10um01.tif` and hurt three others, so the GUI doesn't apply it (T-07) | `tile_generator.py:162`, `sam_infer_diameters.py:144`, `train_comparison.py:357` |
| B-25 | Wrong | Code | **`--method base --model vit` builds SAM-B**, so the "vit" pixel baseline is the SAM baseline. Affects model-comparison results | `train_comparison.py:1251` |
| B-26 | Wrong | Code | **`train_classification --val-split 0` validates on the training loader** (augmented), which also drives best-checkpoint choice and patience | `train_classification.py:707` |
| B-27 | Risk | Reproduced | **SAM-B download at the default `--backbone-scale base`, even without `--pretrained`.** Offline (compute nodes) it warns once and trains from scratch; the checkpoint doesn't record whether pretrained weights loaded | `train_comparison.py:1291` |
| B-28 | Risk | Code | **Pretrained loading is partial and silent.** `strict=False` and a shape filter, with no count logged. The SHF patch embedding never matches SAM's conv weights, so it always starts from scratch | `train_comparison.py:1298`, `train_classification.py:545` |
| B-29 | Risk | Reproduced | **`--resume` with a missing path silently trains from scratch.** A valid resume restores model, optimizer, epoch and best metrics, but not RNG state or `best_train_loss` (no-val mode), and is applied to every session in a sweep | `train_comparison.py:1347`, `train_classification.py:731` |
| B-30 | Risk | Code | **Missing data becomes empty masks silently:** an image without a mask gets an all-zero target; `yolo_to_mask` writes an empty mask for a missing label file and skips bbox-only lines. `yolo_to_mask` also ignores class ids (all classes → fiber) and saves masks in the source format, so JPEG sources give lossy masks (noise counts as positive in `mask_presence`) | `train_comparison.py:361`, `yolo_to_mask.py:275-333` |
| B-31 | Minor | Code | Val/test IoU and Dice are means of per-batch values, not dataset-level | `train_comparison.py:827,869` |
| B-32 | Minor | Reproduced | `--num-workers 0` means "auto", so 0 workers can't be forced (the checkpoint still records 0); under multi-GPU every rank takes cpus−1 workers | `train_comparison.py:121` |
| B-33 | Minor | Code | `--gpu <index>` is ignored (the Accelerator picks the device); only `--gpu cpu` works | `train_comparison.py:1727` |
| B-34 | Minor | Reproduced | Energy monitor: without an NVIDIA GPU it reports 0 W, so `--target-compute` never fires; classification never resets it, so per-epoch joules are cumulative | `energy_monitor.py`, `train_classification.py:776` |
| B-35 | Minor | Code | `final_model.pth` is written in `finally` even after a mid-epoch crash (resuming skips that epoch); with `--no-save-models` the final eval may load a stale `best_model_*.pth`; with no test split the final eval runs on val or train data | `train_comparison.py:1605-1610` |
| B-36 | Minor | Code | Patience tracks IoU even with `--best-checkpoint-metric dice`; `--fixed-lengths` uses only the first value (rfdetr ignores it); `--grid-size` doesn't follow `--target-size`; `--pretrained` is ignored for SHF vit and rfdetr | `train_comparison.py:1504,1762`, `rfdetr.py:613` |

---

## Models and SHF (`ml/model/`, `ml/shf/`)

| ID | Sev | Ev | Bug | Where |
|---|---|---|---|---|
| B-40 | Wrong | Reproduced | **Dense SAM-B drops its relative-position bias.** The fused SDPA path passes `attn_mask=None`, so the bias is computed and discarded and SAM-B's pretrained `rel_pos` weights are never used. Affects the `--method base` baselines | `ml/model/sam.py:210` |
| B-41 | Wrong | Reproduced | **DINO layer-scale is missing** (`layerscale_init=None`), so pretrained `ls1/ls2.gamma` (~1e-5) are dropped and blocks run at residual scale 1 | `ml/model/dino.py:90,104,155` |
| B-42 | Wrong | Reproduced | **Hugging Face DINOv3 weights don't load.** Key names don't match `blocks.*`; only `cls_token` loads (1/153), yet the log says "pretrained load complete". "auto" loads DINOv2, not v3 | `ml/model/dino.py:212-249,180` |
| B-43 | Wrong | Reproduced | **`bth` (the default method) gives a near-constant saliency map** with its default continuous saliency + invert, so its quadtree equals `uniform`'s. **Not seen on real SEM images** (2026-12-16): over 75 tiles from five test images only about 45% of bth's patches match `uniform`'s, with continuous saliency on or off. The December 2026 checkpoint was trained with it off. Whether bth's patches follow the fibers better than `uniform`'s is untested | `ml/shf/shf.py:349` |
| B-44 | Wrong | Reproduced | **`localvar`'s default invert refines background, not fibers** (opposite of canny/psd on synthetic data). May be intended; needs a decision on real SEM | `ml/shf/shf.py:370` |
| B-45 | Wrong | Code | **RF-DETR misregisters rows on non-square input**: positions are normalised to a square canvas, then stretched. Training is square, so only raw non-square inference is hit | `ml/model/rfdetr.py:134,163` |
| B-46 | Risk | Reproduced | `ImagePatchify`/`FixedQuadTree` don't snap `fixed_length` to 1+3k; other lengths drop leaves off the end of the Morton order and leave pixels uncovered (the training script snaps) | `ml/shf/shf.py:160,208` |
| B-47 | Risk | Code | Swin: ignores `--backbone-scale` (always Swin-T, 28M params vs 5M for other "light" models); window size collapses to 1–3 for some lengths; no key-padding mask; relative bias on the packed Morton grid has no image-space meaning | `ml/model/swin.py:29,91,146` |
| B-48 | Risk | Code | `PatchSpatialDecoder` places each leaf in one cell of a 64×64 canvas; ~70% of cells are zero, so BatchNorm statistics are dominated by zeros | `ml/model/vit.py:376` |
| B-49 | Risk | Code | "RF-DETR" shares nothing with RF-DETR (no pretrained weights; `--pretrained` ignored), yet its optimizer gives the random backbone lr/10; DINO's optimizer applies layer-wise LR decay without pretraining | `ml/model/rfdetr.py:584`, `dino.py` |
| B-50 | Minor | Mixed | Leaf size is width only, so non-square leaves are squashed; `deserialize_patches` is square-only; PSD map shifted ~3.5 px; `mask_mode="nearest"` has a half-pixel bias; `base` in `ImagePatchify` is an intensity quadtree while training's `base` is a uniform grid; SAM LayerNorm eps 1e-5 vs 1e-6; unknown SAM kwargs swallowed; `scatter_add_` is nondeterministic on CUDA | `ml/shf/shf.py`, `ml/model/sam.py`, `vit.py` |

---

## Inference and measurement (`ml/infer_images.py`, `ml/sam_infer_diameters.py`, `ml/sam_polygon_diameters.py`)

These matter most for the MVP: the GUI calls `infer_images.predict_segmentation` and the `sam_polygon_diameters` min-Feret function through `run_pipeline` (SPEC §6), so B-61, B-63, B-68 and B-70..B-73 reach it. The GUI no longer has B-60 (it keeps pores), B-64 (it mirrors short sides instead of stretching) or the depth-masking shift in B-67 (ADR 0005). Those, and B-62, B-65, B-66 and B-69, still affect the CLIs.

| ID | Sev | Ev | Bug | Where |
|---|---|---|---|---|
| B-60 | Wrong | Reproduced | **Enclosed holes are filled.** Contours use `RETR_EXTERNAL` and are filled, so pores enclosed by a fiber mesh become foreground and diameters are measured on the outline. A "#" mask of 10 px fibers reads MIC = 100 px | `sam_polygon_diameters.py:62`, `sam_infer_diameters.py:520`, `infer_images.py:606` |
| B-61 | Wrong | Reproduced | **A connected fiber network is one polygon with one diameter.** Two crossing 10 px fibers: MIC 14 (the junction), min-Feret 256. min-Feret is meaningless except for short, straight, isolated fibers. Ties to decision D-02 | `sam_polygon_diameters.py:303-337` |
| B-62 | Wrong | Reproduced | **min-Feret "instances" include the fiber's length.** All hull-edge orientations are sampled, so a straight fiber gives [width, length]; a 10 px stripe's per-polygon min-Feret mean is 184 px. Corrupts the per-polygon and per-image stats CSVs and the overlay label | `sam_polygon_diameters.py:253-288` |
| B-63 | Wrong | Reproduced | **~1 px quantization bias:** min-Feret (hull of pixel centres) reads w−1; MIC reads w (even) or w+1 (odd). A 5 px fiber reads 4 / 6 (±20%). Confirmed in the GUI pipeline 2026-12-16 | `sam_polygon_diameters.py:178-226` |
| B-64 | Wrong | Reproduced | **Untiled inference squashes the whole image to target_size²**, ignoring aspect ratio and native scale, while training used native-resolution 1024 tiles. 700×900 image: IoU 0.73 untiled vs 0.93 tiled. `--tile-size` still stretches tiles narrower than the tile size in one direction. Fixed in the GUI (`pipeline._predict_tiled`) | `sam_infer_diameters.py:708`, `infer_images.py:599` |
| B-65 | Wrong | Reproduced | **`sam_infer_diameters --tile_size` is broken:** no overlap, no stitched mask, tile-local polygon coordinates reported against the full image, `polygon_id` restarting per tile (15 polygons merged into 2 stats rows), fibers cut at tile edges. (`infer_images --tile-size` does stitch with overlap) | `sam_infer_diameters.py:666-706` |
| B-66 | Wrong | Reproduced | **`sam_infer_diameters` ignores the checkpoint's `fixed_length`** and recomputes it from coverage (training always stores coverage, so the branch never runs). A `--fixed-lengths 100` model ran at 76 (75 vs 94 polygons). Should crash swin, whose buffers depend on it | `sam_infer_diameters.py:892-905` |
| B-67 | Risk | Reproduced | **CLI depth preprocessing needs internet.** `--depth_model` defaults to the HF hub id, not the local `weights/depth_anything_v2_small` the GUI uses; offline it fails. `DepthAnythingPredictor` ignores `--device`. Training data wasn't depth-masked, so masking before the model is a distribution shift. On real images it broke fibers into a checkerboard of 8 px holes (ADR 0005); the GUI now masks the model's output, the CLIs still mask its input. Without it, and without `--depth_label_pct`, the metadata bar is segmented and measured | `sam_infer_diameters.py:828`, `infer_images.py:818`, `scripts/depth_anything_remover.py:33` |
| B-68 | Minor | Code | Resize mismatch: training uses PIL BICUBIC (antialiased), inference `cv2.INTER_CUBIC` (not); ~0.3–0.5% of pixels flip, more at large downscales | `sam_infer_diameters.py`, `infer_images.py` |
| B-69 | Minor | Mixed | `--depth_invert`/`--depth-invert` are `store_true` with default True (do nothing); overlay colours are BGR constants drawn on RGB (MIC shows blue, MinF red); `a.png` and `a.tif` outputs overwrite each other; `--classes` length isn't validated; method parsed from the path by substring (`/database/` → `base`, fallback only); `python ml/sam_infer_diameters.py` fails (use `-m`); legacy SAM loader untested | `infer_images.py`, `sam_infer_diameters.py`, `sam_polygon_diameters.py:16` |
| B-70 | Wrong | Reproduced | **The December 2026 checkpoint misses whole fibers and whole tiles.** On `24-eSpin-Aligned-Fibers-2000rpm.jpg` it marks about 8% of the top layer as fiber; on `80-03-500x-101.tif` the left third is nearly empty while other tiles are mostly fiber. Blending can't repair a tile the model gets wrong, so a hard edge can still appear there. Needs a better model: training used the settings in B-20, B-21, B-22 and B-24 | weights `sam_bth_cov0.5_seed42` |
| B-71 | Wrong | Reproduced | **Results depend on where the tiles fall.** Shifting the tile grid by (61, 37) px changes the mask: the two masks overlap with IoU 0.77–0.97 on five test images at 50% overlap. `24-eSpin` scored 0.49 before short sides were mirrored, and 0.57 with mirroring at 25% overlap; it was not re-measured at 50%. Before the 2026-12-16 pipeline change, moving the ROI crop 5 rows took one image from 120 to 144 regions. Small ROI changes can therefore change the statistics | `fibersight/pipeline.py::_predict_tiled`, model |
| B-72 | Risk | Reproduced | **Larger tile sizes can make the model call everything fiber**, background included (1536 and 2048 px on `80-03-500x-101.tif`, 2048 px on `Sample 1_500x_1_04.tif`). The result can look clean because the depth mask then draws the outlines. The GUI offers these sizes with a warning; consider a check that flags a run where nearly every pixel is fiber | `fibersight/pipeline.py`, model |
| B-73 | Risk | Reproduced | **The depth threshold can cut a fiber partway along.** A fiber that runs down into the mat crosses the threshold, so only its nearer part is kept (seen on a thin fiber in `50-03-10um01.tif` with Auto). It is then measured as a shorter region, or dropped if what's left is under the minimum area. Check "Show removed pixels" on the Depth map tab | `fibersight/pipeline.py` depth mask |
