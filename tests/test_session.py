"""Session store checks (resilience spec §7). Run: python -m tests.test_session"""
import json
import tempfile
from pathlib import Path

from fibersight import session
from fibersight.state import AppState


def test_round_trip_and_validation():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        path = tmp / 'session.json'
        state = AppState(image_dir=str(tmp), selected_image='a.tif', scale_mode='locked',
                         scale_um_per_px=0.0123456789, roi_crop_bottom_pct=12.0)

        assert session.save_session(session.build_payload(state), path)
        loaded = session.load_session(path)
        assert loaded is not None
        assert loaded['scale_um_per_px'] == 0.0123456789          # lossless (REQ-48/53)
        assert not list(tmp.glob('*.tmp'))                        # atomic write cleaned up

        for bad in ('[]', '{"version": 999}', '{trunc'):          # REQ-52/57, R-G9
            path.write_text(bad)
            assert session.load_session(path) is None

        state.image_dir = str(tmp / 'gone')                       # folder deleted -> no offer
        session.save_session(session.build_payload(state), path)
        assert session.load_session(path) is None

        session.clear_session(path)
        assert not path.exists()
        assert session.load_session(path) is None                 # missing file: no crash


def test_image_scale_store_keeps_other_entries():
    with tempfile.TemporaryDirectory() as tmp:
        session.save_image_scale(tmp, 'a.tif', 0.5, 10.0, 20.0)
        session.save_image_scale(tmp, 'b.tif', 0.25, 5.0, 20.0)
        assert session.load_image_scale(tmp, 'a.tif')['scale_um_per_px'] == 0.5
        assert session.load_image_scale(tmp, 'b.tif')['scale_um_per_px'] == 0.25
        assert session.load_image_scale(tmp, 'missing.tif') is None
        data = json.loads((Path(tmp) / '.fibersight' / 'session.json').read_text())
        assert set(data['images']) == {'a.tif', 'b.tif'}


def test_rescan_finds_added_and_removed_images():
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('a.png', 'b.png'):
            (Path(tmp) / name).write_bytes(b'')
        state = AppState(image_dir=str(tmp), image_files=['a.png', 'b.png'], selected_image='b.png')
        (Path(tmp) / 'c.tif').write_bytes(b'')
        (Path(tmp) / 'notes.txt').write_bytes(b'')
        state.rescan_images()
        assert state.image_files == ['a.png', 'b.png', 'c.tif'] and state.selected_image == 'b.png'
        (Path(tmp) / 'b.png').unlink()
        state.rescan_images()
        assert state.image_files == ['a.png', 'c.tif'] and state.selected_image == 'a.png'


def test_restore_applies_locked_scale():
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('a.png', 'b.png'):                  # .png: no background preview work
            (Path(tmp) / name).write_bytes(b'')
        saved = {'version': session.SESSION_VERSION, 'image_dir': tmp, 'selected_image': 'b.png',
                 'scale_mode': 'locked', 'scale_um_per_px': 0.3, 'advanced_mode': True}
        state = AppState()
        state.restore(saved)
        assert state.image_files == ['a.png', 'b.png']
        assert state.selected_image == 'b.png'
        assert state.scale_um_per_px == 0.3 and state.advanced_mode


def test_segmentation_settings_survive_restart_and_reset():
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'a.png').write_bytes(b'')
        saved = session.build_payload(AppState(image_dir=tmp, seg_threshold=0.3, min_area_px=64,
                                               tile_size=2048, tile_overlap_pct=50))
        state = AppState()
        state.restore(saved)
        assert (state.seg_threshold, state.min_area_px, state.tile_size, state.tile_overlap_pct) == (0.3, 64, 2048, 50)
        state.reset_segmentation_settings()
        fresh = AppState()
        assert (state.seg_threshold, state.min_area_px, state.tile_size, state.tile_overlap_pct) == (
            fresh.seg_threshold, fresh.min_area_px, fresh.tile_size, fresh.tile_overlap_pct)
        old = {k: v for k, v in saved.items() if k not in ('seg_threshold', 'tile_size')}   # older file
        state.restore(old)
        assert state.seg_threshold == fresh.seg_threshold


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
