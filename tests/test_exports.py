"""The Results tab's download files (fibersight/exports.py).

Run: python -m tests.test_exports
"""
import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fibersight import exports
from fibersight.pipeline import (
    DepthOutput, DiameterOutput, FiberMeasurement, PipelineConfig, PipelineResult, SegmentationOutput, StageResult)

H, W = 120, 160


def _result(depth=True) -> PipelineResult:
    labels = np.zeros((H, W), dtype=np.int32)
    labels[10:40, 10:150] = 1
    labels[70:100, 10:150] = 2
    fibers = [FiberMeasurement(1, 3.0, 3.1, 42.0, 80.0, 25.0), FiberMeasurement(2, 5.0, 5.1, 43.0, 80.0, 85.0)]
    keep = np.ones((H, W), dtype=np.uint8)
    keep[:, :10] = 0                                                         # left edge removed
    return PipelineResult(
        StageResult(True, DepthOutput(keep * 200, keep, 100)) if depth else StageResult(True, skipped=True),
        StageResult(True, SegmentationOutput(labels, 2, np.zeros((H, W), np.float32))),
        StageResult(True, DiameterOutput(fibers, mean_diameter=4.0, std_diameter=1.4, median_diameter=4.0)),
        PipelineConfig(min_area_px=64))


def _build(kind: str, size=(H, W), depth=True):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'sämple 1.tif'
        Image.fromarray(np.full(size, 1000, dtype=np.uint16)).save(path)     # 16-bit, like SEM TIFFs
        return exports.build(kind, _result(depth), str(path), 0.1)


def test_csv_has_one_row_per_region():
    name, _, data = _build('csv')
    assert name == 'sämple 1_measurements.csv'
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
    assert [(r['region_id'], float(r['mic_diameter_um'])) for r in rows] == [('1', 3.0), ('2', 5.0)]
    assert rows[0]['image'] == 'sämple 1.tif'


def test_annotated_image_is_full_size_and_tints_only_regions():
    image = cv2.imdecode(np.frombuffer(_build('annotated')[2], np.uint8), cv2.IMREAD_UNCHANGED)
    assert image.shape == (H, W, 3)
    assert len(set(image[55, 20])) == 1                                      # background stays gray
    assert len(set(image[20, 20])) > 1 and tuple(image[20, 20]) != tuple(image[80, 20])


DEPTH_FILES = {'depth_map.png', 'removed_pixels.png'}
ALL_FILES = DEPTH_FILES | {'measurements.csv', 'stats.json', 'annotated.png', 'image.png',
                           'segmentation.png', 'segmentation_mask.png'}


def _unzip(**kw) -> dict[str, bytes]:
    z = zipfile.ZipFile(io.BytesIO(_build('zip', **kw)[2]))
    assert all(n.startswith('sämple 1_') for n in z.namelist())
    return {n.removeprefix('sämple 1_'): z.read(n) for n in z.namelist()}


def test_zip_holds_the_tab_pictures():
    files = _unzip()
    assert set(files) == ALL_FILES
    px = {n: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
          for n, b in files.items() if n.endswith('.png')}
    assert all(p.shape == (H, W, 3) for p in px.values())
    plain, removed, seg, mask = (px[n] for n in ('image.png', 'removed_pixels.png', 'segmentation.png',
                                                 'segmentation_mask.png'))
    assert (removed[:, 10:] == plain[:, 10:]).all() and removed[0, 0, 2] > removed[0, 0, 0]   # red tint
    assert (mask[55, 20] == 0).all() and mask[20, 20].max() == 255           # regions on black
    assert (seg[55, 20] == plain[55, 20]).all() and (seg[20, 20] != plain[20, 20]).any()


def test_zip_without_depth_masking_has_no_depth_pictures():
    assert set(_unzip(depth=False)) == ALL_FILES - DEPTH_FILES


def test_zip_stats():
    stats = json.loads(_unzip()['stats.json'])
    assert stats['regions_measured'] == 2 and stats['scale_um_per_px'] == 0.1
    assert stats['settings']['min_area_px'] == 64 and stats['depth_threshold_applied'] == 100


def test_changed_image_is_an_error():
    try:
        _build('annotated', size=(H, W + 1))
    except ValueError:
        return
    raise AssertionError('expected ValueError')


def test_nothing_to_export_without_measurements():
    assert not exports.can_export(None)
    failed = _result()
    failed.diameters = StageResult(False, error='No fiber regions found to measure')
    assert not exports.can_export(failed)
    assert exports.can_export(_result())


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
