# FiberSight

Measuring fiber diameters in scanning electron microscope (SEM) images: a researcher calibrates an image's scale, runs a pre-trained model over it, and gets diameter statistics in micrometres.

## Language

### Images and calibration

**SEM image**:
A single micrograph of a fiber sample, as produced by the microscope (TIFF, PNG or JPG).
_Avoid_: Micrograph, picture, frame

**Image folder**:
The folder of SEM images the user is working through.
_Avoid_: Data directory, input dir

**Output folder**:
The folder where measurements and annotated images are written.
_Avoid_: Results dir, export dir

**Scale bar**:
The reference bar the microscope burns into an SEM image, labelled with a known physical length.
_Avoid_: Ruler, micron marker

**Metadata bar**:
The strip along the bottom of an SEM image where the microscope prints instrument details and the scale bar; it is not sample.
_Avoid_: Info bar, label region, databar

**Scale**:
The physical size of one pixel in an SEM image, in micrometres per pixel (µm/px).
_Avoid_: Resolution, calibration factor, pixel size

**Calibration**:
Setting an image's scale by drawing a scale line over the scale bar and entering its known length.
_Avoid_: Scaling, measuring the bar

**Scale line**:
The line the user draws over the scale bar during calibration.

**Known length**:
The physical length, in µm, printed beside the scale bar.

**Locked scale**:
One scale applied to every image in the image folder, instead of a scale per image.
_Avoid_: Global scale, apply-to-all

**ROI crop**:
Removing the metadata bar from the bottom of an SEM image so only sample is processed, set as a percentage of the image's height. It is usually applied after calibration, because the scale bar sits inside the metadata bar, unless the scale is already known.
_Avoid_: Bottom crop, label pct, depth label

### Measurement

**Pipeline**:
The fixed sequence of stages that turns one SEM image into diameter measurements: depth, segmentation, diameters.
_Avoid_: Workflow, model run

**Stage**:
One step of the pipeline, which either succeeds or fails as a unit.

**Depth map**:
A per-pixel estimate of how far each point lies from the viewer, used to separate foreground fibers from the background.

**Depth threshold**:
The cut-off on the depth map at or below which pixels are treated as background.

**Top layer**:
The pixels above the depth threshold, meaning the fibers nearest the viewer; with depth masking on, only these are measured.
_Avoid_: Foreground (means fiber in the segmentation mask)

**Fiber confidence**:
The probability the model must reach before a pixel counts as fiber.
_Avoid_: Probability threshold (in user-facing text)

**Segmentation mask**:
A binary image marking which pixels are fiber and which are not; it does not tell individual fibers apart.
_Avoid_: Instance mask, label map

**Region**:
One connected area of the segmentation mask, which is hopefully a fiber. Regions and fibers don't match one to one: crossing fibers can merge into one region, and a fiber interrupted by another can split into several. Counts and per-item results are reported as regions, not fibers.
_Avoid_: Fiber (for a counted item), polygon (when talking to users), instance

**Fiber**:
One physical strand in the sample. The model can't yet tell individual fibers apart, so the app counts regions instead of fibers (see TODO D-02).
_Avoid_: Strand, filament

**Diameter**:
A fiber's width in µm, measured across a region by one of the diameter methods.
_Avoid_: Thickness, width

**MIC diameter**:
The diameter of the largest circle that fits entirely inside a region (maximum inscribed circle).
_Avoid_: Inscribed width

**Min-Feret diameter**:
The smallest distance between two parallel lines that touch a region on opposite sides (minimum caliper width).
_Avoid_: Caliper diameter

**Result**:
The measurements produced by one successful pipeline run on one SEM image.
_Avoid_: Output, analysis

### Model

**Weights**:
A trained model checkpoint shipped with the app; end users only run weights, they never train them.
_Avoid_: Model files, checkpoint (in user-facing text)

**Backbone**:
The pre-trained network family the segmentation model is built on (SAM, ViT, Swin, DINOv3, RF-DETR).

**SHF**:
The saliency-driven quadtree patching scheme the segmentation model uses to spend its patch budget on textured parts of the image.
_Avoid_: Patchify, tiling

**Coverage**:
The fraction of the image that SHF's patch budget covers.

**Tile**:
A fixed-size square piece (1024 px by default) of an SEM image, processed on its own and blended with its neighbors; distinct from an SHF patch.

**Tile seam**:
A straight cut in the segmentation mask along a tile edge, where neighboring tiles disagree.

### Working with the app

**Working set**:
What the user currently has open: image folder, selected image, scale, ROI crop and settings.
_Avoid_: Workspace, project

**Session**:
The saved copy of the working set that survives a server restart; it holds pointers and user edits, never results.
_Avoid_: Save file, project file

**Resume**:
Restoring the session after a restart, offered to the user and never done automatically.
_Avoid_: Restore, reload

**Run**:
One execution of the pipeline started from the GUI; only one run happens at a time.
_Avoid_: Job (in user-facing text), analysis

**Basic mode / Advanced mode**:
The two levels of the interface: Basic shows only what a typical researcher needs; Advanced adds ROI crop, pipeline settings and the intermediate depth map and segmentation views.
