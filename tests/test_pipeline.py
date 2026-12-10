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
