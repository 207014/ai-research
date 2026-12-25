import json

import numpy as np

import visual_learner_v2 as visual


def _reference_resize(gray_f, max_side=320):
    """Reference per-block-mean implementation kept for numeric equivalence."""
    h, w = gray_f.shape
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return gray_f, 1.0
    nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
    small = np.asarray(
        [gray_f[int(y * h / nh):int((y + 1) * h / nh),
                int(x * w / nw):int((x + 1) * w / nw)].mean()
         for y in range(nh) for x in range(nw)]).reshape(nh, nw).astype(np.float32)
    return small, scale


def test_resize_matches_reference():
    rng = np.random.default_rng(12345)
    for h, w in [(721, 1000), (1000, 631), (1440, 2560), (500, 500)]:
        gray = rng.random((h, w)).astype(np.float32)
        for max_side in [32, 100, 320, 700, 1200, max(h, w) + 1]:
            expected, expected_scale = _reference_resize(gray, max_side)
            actual, scale = visual._resize(gray, max_side)
            assert scale == expected_scale
            assert actual.shape == expected.shape
            assert np.allclose(actual, expected, atol=1e-6, rtol=1e-5), (
                f"resize mismatch h={h} w={w} max_side={max_side}")


def test_connected_regions_label_full_coverage():
    """label 主路径必须完整覆盖所有边缘像素，不做 8000 像素拆分。"""
    edge = np.zeros((64, 80), dtype=np.float32)
    edge[5:55, 7:73] = 1.0   # 3300 像素大区域（超 BFS 上限会拆分）
    regions = visual._connected_regions(edge, thr=0.10)
    covered = sum(int(m.sum()) for m in regions)
    assert covered == 3300, f"coverage {covered} != 3300"
    assert len(regions) == 1, "label 应将大区域识别为单一完整区域"
    assert regions[0].shape == edge.shape


def test_connected_regions_matches_bfs_on_small_regions():
    """离散小区域上 label 与 BFS 等价（均为 8 连通全覆盖）。"""
    edge = np.zeros((40, 40), dtype=np.float32)
    edge[2:6, 2:6] = 1.0
    edge[20:26, 25:31] = 1.0
    edge[30, 10] = 1.0
    regions = visual._connected_regions(edge, thr=0.10)
    sizes = sorted(int(m.sum()) for m in regions)
    assert sizes == [1, 16, 36], f"unexpected region sizes: {sizes}"
    total = sum(sizes)
    assert total == int((edge > 0.10).sum()), "label 必须完整覆盖全部边缘像素"


def test_connected_regions_fallback_bfs_when_no_scipy(monkeypatch):
    """scipy 不可用时回退 BFS，仍保持旧语义（含 8000 上限）。"""
    import visual_learner_v2 as module
    def raise_import(*args, **kwargs):
        raise ImportError("scipy unavailable")
    monkeypatch.setattr("scipy.ndimage.label", raise_import)
    edge = np.zeros((40, 40), dtype=np.float32)
    edge[2:6, 2:6] = 1.0
    regions = module._connected_regions(edge, thr=0.10)
    assert len(regions) == 1 and int(regions[0].sum()) == 16



def _frame_result(objects):
    return {
        "frame": {
            "objects": objects,
            "signature_64": [0.0] * visual.FEATURE_N_DIMS,
            "change_magnitude": 0.0,
            "has_motion": False,
            "roi_count": len(objects),
            "gabor_stats": {"mean_energy": 0.0, "max_energy": 0.0},
        },
        "appeared": [],
        "disappeared": [],
        "moved": [],
        "total_frames": 1,
        "corner_count": 0,
    }


def test_detect_restores_dict_objects_and_serializes_event(monkeypatch):
    sparse_object = {
        "id": 7,
        "bbox": [1, 2, 11, 12],
        "centroid_2d": [6.0, 7.0],
    }
    learner = visual.VisualLearnerV2()
    monkeypatch.setattr(learner, "feed_frame", lambda *args, **kwargs: _frame_result([sparse_object]))

    result = learner.detect_visual_event(np.zeros((4, 4), dtype=np.uint8), ts=1.0)

    assert isinstance(learner.events, list)
    assert result["event"]["features"]["visual"]["objects"][0]["id"] == 7
    restored = result["event"]["features"]["visual"]["objects"][0]
    assert restored["orientation_hist"] == [0.0] * visual.GABOR_DIRS
    assert restored["color_top"] == ""
    json.dumps(result["event"])


def test_all_does_not_export_module_build_visual_event():
    namespace = {}
    exec("from visual_learner_v2 import *", namespace)

    assert "build_visual_event" not in visual.__all__
    assert "build_visual_event" not in namespace


def test_empty_objects_without_tracks_do_not_report_disappearance(monkeypatch):
    learner = visual.VisualLearnerV2(disappear_frames=2)
    monkeypatch.setattr(
        visual,
        "extract_visual_features",
        lambda *args, **kwargs: visual.FrameObjects(
            objects=[], signature_64=[0.0] * visual.FEATURE_N_DIMS,
            change_magnitude=0.0, has_motion=False, roi_count=0,
            gabor_stats={},
        ),
    )

    result = learner.feed_frame(np.zeros((4, 4), dtype=np.uint8), ts=1.0)

    assert result["disappeared"] == []


def test_disappearance_waits_for_consecutive_missing_frames(monkeypatch):
    object_cand = visual.ObjectCand(
        object_id=1, bbox=[0, 0, 10, 10], centroid_2d=[5.0, 5.0],
        area_ratio=0.1, aspect=1.0, fill_ratio=1.0,
        orientation_hist=[0.0] * visual.GABOR_DIRS,
    )
    frames = iter([
        visual.FrameObjects(
            objects=[object_cand], signature_64=[0.0] * visual.FEATURE_N_DIMS,
            change_magnitude=0.0, has_motion=False, roi_count=1,
            gabor_stats={},
        ),
        visual.FrameObjects(
            objects=[], signature_64=[0.0] * visual.FEATURE_N_DIMS,
            change_magnitude=0.0, has_motion=False, roi_count=0,
            gabor_stats={},
        ),
        visual.FrameObjects(
            objects=[], signature_64=[0.0] * visual.FEATURE_N_DIMS,
            change_magnitude=0.0, has_motion=False, roi_count=0,
            gabor_stats={},
        ),
    ])
    monkeypatch.setattr(visual, "extract_visual_features", lambda *args, **kwargs: next(frames))
    learner = visual.VisualLearnerV2(disappear_frames=2)
    frame = np.zeros((4, 4), dtype=np.uint8)

    first = learner.feed_frame(frame, ts=1.0)
    missing_once = learner.feed_frame(frame, ts=2.0)
    missing_twice = learner.feed_frame(frame, ts=3.0)

    assert first["disappeared"] == []
    assert missing_once["disappeared"] == []
    assert missing_twice["disappeared"] == [1]
