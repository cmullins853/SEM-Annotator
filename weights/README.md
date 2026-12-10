# Model Weights

FiberSight checks two folders at startup. If either is missing or empty, an amber
banner appears and **Run Pipeline** stays disabled; image browsing and scale
calibration still work. Restart the app after adding weights.
`python main.py --debug` skips the check.

Everything in this folder except this README is git-ignored.

The paths are defined in one place: `fibersight/pipeline.py` (`DEPTH_MODEL_PATH`,
`SEG_MODEL_PATH`). If the layout below changes, change it there.

## Depth Estimation: `weights/depth_anything_v2_small/`

```
huggingface-cli download depth-anything/Depth-Anything-V2-Small-hf \
  --local-dir weights/depth_anything_v2_small
```

## Fiber Segmentation: `weights/fiber_segmentation/`

A trained SHF segmentation checkpoint (`best_model_<model>.pth` from
`ml/train/train_comparison.py`). The GUI looks under this folder for `best_model_*.pth`,
then `best_model.pth`, then any `*.pth` or `*.pt`, and refuses to run if the first kind it
finds matches more than one file (other files, such as a `final_model.pth` next to the
`best_model.pth`, are fine). `ml.infer_images.load_shf_checkpoint` reads the model, SHF
method and coverage from the checkpoint. Which model ships is open (docs/TODO.md D-11). Older
checkpoints without those fields fall back to parsing the path, so keep the run folder
name intact, e.g. `weights/fiber_segmentation/canny_cov0.3_s42/best_model_sam.pth`.
