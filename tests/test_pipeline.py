"""run_pipeline end to end with stand-in models (no weights needed).

Exercises the real image loading, ROI crop, depth thresholding, tiled
`ml.infer_images.predict_segmentation`, contour extraction and MIC / min-Feret
measurement. Only the two networks are replaced: the "segmentation model" marks
bright pixels as fiber, the "depth model" returns brightness as depth.

Run: python -m tests.test_pipeline
"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from fibersight import pipeline
from fibersight.pipeline import PipelineConfig, run_pipeline

SCALE = 0.05            # µm/px
WIDTH_PX = 12           # fiber thickness drawn
H, W = 1400, 1800       # larger than TILE_SIZE, so the tiled path runs


def _synthetic_image(path: Path) -> None:
    img = np.full((H, W), 30, dtype=np.uint8)
    for y in (200, 500, 800, 1100):                                  # 4 horizontal fibers
        cv2.line(img, (100, y), (W - 100, y), 220, WIDTH_PX)
    img[int(H * 0.9):] = 255                                         # fake metadata bar
    cv2.imwrite(str(path), img)


class _FakeDepth:
    def predict(self, img_bgr):
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def _fake_seg_model():
    import torch
    from ml.infer_images import LoadedSHFModel

    class Bright(torch.nn.Module):
        def forward(self, batch):
            gray = batch['full_image'].mean(dim=1, keepdim=True)
            return {'logits': (gray - 0.5) * 40.0, 'pixel_space': True}

    return LoadedSHFModel(
        model=Bright().eval(), task='segmentation', model_name='fake', method='base',
        target_size=1024, patch_size=16, fixed_length=4096, coverage=1.0,
        classes=['background', 'foreground'], is_pixel_model=True, device=torch.device('cpu'))


def _install_fakes():
    pipeline._models['seg'] = _fake_seg_model()
    pipeline._models['depth'] = _FakeDepth()


def _run(config: PipelineConfig):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'fibers.png'
        _synthetic_image(path)
        stages = []
        result = run_pipeline(str(path), SCALE, config, lambda name, res: stages.append(name))
    return result, stages


def test_full_run_measures_drawn_fibers():
    _install_fakes()
    result, stages = _run(PipelineConfig(use_depth=True, roi_crop_bottom_pct=10.0))
    assert stages == list(pipeline.STAGES)
    assert result.fully_successful, (result.depth.error, result.segmentation.error, result.diameters.error)

    assert result.depth.data.depth_map.shape == (H, W)
    assert result.depth.data.depth_mask[int(H * 0.95)].sum() == 0    # bar excluded
    seg = result.segmentation.data
    assert seg.instance_mask.shape == (H, W) and seg.instance_mask.max() == seg.fiber_count
    assert seg.fiber_count == 4, seg.fiber_count                     # bar not segmented

    d = result.diameters.data
    expected = WIDTH_PX * SCALE
    assert abs(d.mean_diameter - expected) < 0.25 * expected, (d.mean_diameter, expected)
    assert all(f.min_feret_um >= f.diameter_um * 0.8 for f in d.fibers)


def test_depth_off_is_skipped_and_crop_still_applies():
    _install_fakes()
    result, _ = _run(PipelineConfig(use_depth=False, roi_crop_bottom_pct=10.0))
    assert result.depth.skipped and result.depth.success and result.depth.data is None
    assert result.fully_successful
    assert result.segmentation.data.fiber_count == 4


def test_model_sees_the_original_pixels_and_depth_mask_applies_after():
    """ADR 0005: blacking out the background before the model breaks its mask up."""
    _install_fakes()
    seen = []

    class LeftIsNear:
        def predict(self, img_bgr):
            depth = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
            depth[:, :W // 2] = 200
            return depth

    class Spy(type(pipeline._models['seg'].model)):
        def forward(self, batch):
            seen.append(float(batch['full_image'].min()))
            return super().forward(batch)

    pipeline._models['depth'] = LeftIsNear()
    pipeline._models['seg'].model = Spy().eval()
    result, _ = _run(PipelineConfig(roi_crop_bottom_pct=10.0))
    assert seen and min(seen) > 0.1, min(seen)                       # background is 30/255, never 0
    labels = result.segmentation.data.instance_mask
    assert labels[:, :W // 2].any() and not labels[:, W // 2:].any()


def test_tiles_that_disagree_blend_without_a_seam():
    _install_fakes()

    class Alternating(type(pipeline._models['seg'].model)):
        n = 0

        def forward(self, batch):
            import torch
            Alternating.n += 1
            logit = 10.0 if Alternating.n % 2 else -10.0
            return {'logits': torch.full_like(batch['full_image'][:, :1], logit), 'pixel_space': True}

    pipeline._models['seg'].model = Alternating().eval()
    prob = pipeline._predict_tiled(np.full((1024, 1792, 3), 90, np.uint8), 1024, 256)
    assert prob[:, 0].min() > 0.99 and prob[:, -1].max() < 0.01      # each tile alone at its far side
    assert np.abs(np.diff(prob, axis=1)).max() < 0.02                # no straight cut between them


def test_small_images_are_not_stretched():
    _install_fakes()
    shapes = []

    class Spy(type(pipeline._models['seg'].model)):
        def forward(self, batch):
            shapes.append(batch['full_image'][0, 0].numpy().copy())
            return super().forward(batch)

    pipeline._models['seg'].model = Spy().eval()
    image = np.full((300, 700, 3), 30, np.uint8)
    image[100:120] = 220                                             # 20 px fiber
    prob = pipeline._predict_tiled(image, 1024, 512)
    assert prob.shape == (300, 700) and (prob[:, 5] > 0.5).sum() == 20
    assert len(shapes) == 1 and (shapes[0][:300, 5] > 0.5).sum() == 20    # model saw it 20 px wide


def test_tiles_cover_every_pixel():
    for length in (700, 1024, 1025, 1792, 1793, 4096):
        for pct in (0, 25, 50):
            starts = pipeline._tile_starts(length, 1024, 1024 * pct // 100)
            covered = np.zeros(length, bool)
            for s in starts:
                assert s >= 0 and (s + 1024 <= length or s == 0)
                covered[s:s + 1024] = True
            assert covered.all() and len(set(starts)) == len(starts), (length, pct, starts)


def test_specks_dropped_gaps_filled_pores_kept():
    mask = np.zeros((300, 400), bool)
    for x in (50, 250):
        mask[50:250, x:x + 20] = True                                # a "#" of 20 px fibers
    for y in (70, 200):
        mask[y:y + 20, 30:290] = True
    mask[120:124, 58:62] = False                                     # a speck-sized gap in a fiber
    mask[5:12, 350:357] = True                                       # a 49 px² speck
    labels, n = pipeline._label_regions(mask, 256)
    assert n == 1 and labels[8, 352] == 0 and labels[122, 60] == 1
    assert labels[150, 150] == 0                                     # the enclosed pore isn't fiber
    assert pipeline._label_regions(mask, 0)[1] == 2

    d = pipeline._stage_diameters(labels, 1.0)
    assert len(d.fibers) == 1 and 18 <= d.mean_diameter <= 30, d.mean_diameter   # junction, not pore


def test_settings_reach_the_run():
    _install_fakes()
    result, _ = _run(PipelineConfig(use_depth=False, roi_crop_bottom_pct=10.0, min_area_px=1e6))
    assert result.segmentation.data.fiber_count == 0
    assert not result.diameters.success and 'No fiber regions' in result.diameters.error
    assert result.config.min_area_px == 1e6
    for tile in pipeline.TILE_SIZES:
        result, _ = _run(PipelineConfig(use_depth=False, roi_crop_bottom_pct=10.0, tile_size=tile,
                                        tile_overlap_pct=50))
        assert result.segmentation.data.fiber_count == 4, (tile, result.segmentation.error)


def test_failure_blocks_later_stages():
    _install_fakes()

    class Broken:
        def predict(self, img_bgr):
            raise RuntimeError('depth exploded')

    pipeline._models['depth'] = Broken()
    result, stages = _run(PipelineConfig(use_depth=True))
    assert stages == list(pipeline.STAGES)
    assert not result.depth.success and 'depth exploded' in result.depth.error
    assert not result.segmentation.success and not result.diameters.success
    assert not result.fully_successful


def test_checkpoint_search_refuses_ambiguity():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'last.pth').touch()
        assert pipeline._find_seg_checkpoint(root) == root / 'last.pth'
        (root / 'run1').mkdir()
        (root / 'run1' / 'best_model_vit.pth').touch()
        assert pipeline._find_seg_checkpoint(root) == root / 'run1' / 'best_model_vit.pth'
        (root / 'best_model_sam.pth').touch()
        try:
            pipeline._find_seg_checkpoint(root)
        except RuntimeError as exc:
            assert 'best_model_sam.pth' in str(exc) and 'keep only one' in str(exc)
        else:
            raise AssertionError('two best_model checkpoints should be refused')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
