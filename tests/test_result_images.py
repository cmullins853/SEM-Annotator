"""PNG renderings for the Depth map and Segmentation tabs (fibersight/result_images.py).

Run: python -m tests.test_result_images
"""
import cv2
import numpy as np

from fibersight import result_images
from fibersight.pipeline import DepthOutput, PipelineResult, SegmentationOutput, StageResult

H, W = 60, 80


def _result(depth_ok=True, seg_ok=True) -> PipelineResult:
    depth_map = np.tile(np.linspace(0, 255, W, dtype=np.uint8), (H, 1))
    mask = (depth_map > 100).astype(np.uint8)
    labels = np.zeros((H, W), dtype=np.int32)
    labels[10:20, 10:70] = 1
    labels[40:50, 10:70] = 2
    depth = (StageResult(True, DepthOutput(depth_map, mask, 100)) if depth_ok
             else StageResult(False, error='boom'))
    seg = (StageResult(True, SegmentationOutput(labels, 2, np.zeros((H, W), np.float32))) if seg_ok
           else StageResult(False, error='not run, depth failed'))
    return PipelineResult(depth, seg, StageResult(False))


def _decode(png: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)


def test_renders_full_size_images():
    r = _result()
    assert _decode(result_images.render_png(r, 'depth')).shape == (H, W, 3)
    removed = _decode(result_images.render_png(r, 'depth_removed'))
    assert removed.shape == (H, W, 4)
    assert removed[0, 0, 3] == 255 and removed[0, W - 1, 3] == 0      # left removed, right kept
    regions = _decode(result_images.render_png(r, 'regions'))
    assert regions.shape == (H, W, 4)
    assert regions[0, 0, 3] == 0                                        # background transparent
    a, b = regions[15, 40], regions[45, 40]
    assert a[3] == b[3] == 255 and tuple(a[:3]) != tuple(b[:3])         # two regions, two colors


def test_missing_stage_or_kind_is_none():
    assert result_images.render_png(None, 'depth') is None
    assert result_images.render_png(_result(), 'nonsense') is None
    failed = _result(depth_ok=False, seg_ok=False)
    for kind in result_images.KINDS:
        assert result_images.render_png(failed, kind) is None


def test_cache_follows_the_current_result():
    first, second = _result(), _result()
    second.depth.data.depth_map[:] = 0
    png1 = result_images.render_png(first, 'depth')
    assert result_images.render_png(first, 'depth') is png1             # cached
    assert result_images.render_png(second, 'depth') != png1            # new result, new image


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
