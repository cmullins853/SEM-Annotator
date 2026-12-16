# The depth mask applies to the model's output, never its input

The app first followed the ML CLI's `--depth_preprocess`: black out everything below the depth threshold, then segment what is left. That broke fibers into fragments. SHF gives every tile a fixed number of patches (2,050 for the December 2026 weights) and spends almost none of them on black, so on a mostly black tile they crowd onto the remaining fiber at 8 px instead of the usual 16–32 px. None of 75 unmasked tiles from our test images contains an 8 px patch. The model gives patches that small a probability of about 0.45, just under the 0.5 threshold, which left a checkerboard of holes; in one tile, detected fiber fell from 92% to 60% of the top layer. The training images were not depth-masked either. So the model now always sees the original pixels, and the depth mask removes background from its answer.

## Consequences

- The GUI no longer matches `ml.infer_images --depth-preprocess` or `ml.sam_infer_diameters --depth_preprocess`, which still mask first (BUGS.md B-67). Compare the two with depth masking off.
- Revisit this if a model is trained on depth-masked images; it would then expect masked input.
- This reduces fragments, but there are no labeled masks for our test images, so it has not been shown to improve accuracy (TODO.md T-06).
