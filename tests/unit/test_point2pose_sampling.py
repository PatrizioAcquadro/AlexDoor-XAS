"""Essential opt-in renewal gate semantics; no model inference."""

from types import SimpleNamespace

import numpy as np
import pytest

from alexdoor_xas.perception.point2pose.registration import install_prior_supported_recovery
from alexdoor_xas.perception.point2pose.renewal import ACTIVE_REFERENCE_BUDGET
from alexdoor_xas.perception.point2pose.sampling import (
    install_corner_fallback,
    install_reference_depth_edge_filter,
)
from alexdoor_xas.perception.point2pose.worker import configure_reference_renewal


def test_initial_corner_fallback_requires_texture_and_depth_and_preserves_native_sampling():
    torch = pytest.importorskip("torch")
    mask = np.zeros((80, 80), dtype=bool)
    mask[5:75, 5:75] = True
    depth = np.ones((80, 80), dtype=np.float32)
    depth[:, 45:] = np.nan
    frame = SimpleNamespace(
        id=0,
        rgb=np.zeros((80, 80, 3), dtype=np.uint8),
        mask=torch.as_tensor(mask[None, None]),
    )
    frame.rgb[20:34, 20:34] = 255
    frame.rgb[45:59, 45:59] = 255
    native = np.empty((0, 2), np.int32)
    sampler = SimpleNamespace(
        sample=lambda *args: native,
        num_points=30,
        min_separation_px=5,
        boundary_margin=2,
        sample_depth_edge_window=2,
        sample_depth_edge_thres=0.01,
        _frame_depth_meters=lambda frame: depth,
        _collect_existing_points_local=lambda *args: np.array([[20, 20]]),
    )
    install_corner_fallback(sampler, depth_interval_m=(0.1, 2), min_inliers=4)
    context = SimpleNamespace(frame=frame)
    fallback = sampler.sample(context, 0)
    assert len(fallback) == 4 and (fallback < 35).all()
    frame.id = 1
    native = np.array([[33, 20]])
    renewed = sampler.sample(context, 0)
    np.testing.assert_array_equal(renewed[0], native[0])
    assert len(renewed) > 1
    assert (np.linalg.norm(renewed[1:] - [20, 20], axis=1) > 5).all()
    assert (np.linalg.norm(renewed[1:] - native[0], axis=1) > 5).all()
    assert sampler.sample(context, 1) is native
    frame.id = 0
    native = np.empty((0, 2), np.int32)
    depth[:, 20:34] = 1.1
    with pytest.raises(ValueError, match="no_textured_initial_track_support"):
        sampler.sample(context, 0)
    depth[:, :45] = 1.0
    frame.rgb.fill(0)
    with pytest.raises(ValueError, match="no_textured_initial_track_support"):
        sampler.sample(context, 0)
    frame.id = 1
    assert sampler.sample(context, 0) is native
    frame.id = 0
    native = np.array([[1, 1]])
    assert sampler.sample(context, 0) is native


def test_depth_edge_gate_preserves_seed_order_and_never_restores_rejected_points():
    points = np.array([[20, 20], [8, 5], [12, 12]], dtype=np.int32)
    calls = []
    initialized = False

    def gate(**kwargs):
        calls.append(kwargs)
        return np.array([True, False, True]) if len(calls) == 1 else np.zeros(3, bool)

    depth = object()
    sampler = SimpleNamespace(
        sample=lambda context, obj_id: points,
        sample_filter_enable=True,
        sample_reject_depth_edge=True,
        sample_depth_edge_window=2,
        sample_depth_edge_thres=0.01,
        depth_fallback_to_unfiltered=True,
        _frame_depth_meters=lambda frame: depth,
        _depth_edge_keep_mask=gate,
    )
    context = SimpleNamespace(frame=SimpleNamespace(id=1868))
    install_reference_depth_edge_filter(sampler, lambda: initialized)
    assert sampler.sample(context, 0) is points  # Original initialization is exact.
    assert not calls
    initialized = True
    context.frame.id = 2133
    assert np.array_equal(sampler.sample(context, 0), points[[0, 2]])
    assert calls[0]["depth_m"] is depth and calls[0]["pts_global"] is points
    assert calls[0]["patch_radius"] == 2 and calls[0]["max_span_m"] == 0.01
    assert np.array_equal(sampler.reference_depth_edge_filter_event["keep"], [True, False, True])
    assert sampler.sample(context, 0).shape == (0, 2)
    assert np.array_equal(points, [[20, 20], [8, 5], [12, 12]])


def test_reference_renewal_uses_geometry_sampler_batch_size_and_preserves_default():
    config = SimpleNamespace(
        sampler=SimpleNamespace(params=SimpleNamespace(num_points=30)),
        criterion=SimpleNamespace(params=SimpleNamespace(min_num_pts=10)),
    )
    assert configure_reference_renewal(config, None) == ACTIVE_REFERENCE_BUDGET
    assert config.criterion.params.min_num_pts == 10
    assert configure_reference_renewal(config, 5) == 150
    assert config.criterion.params.min_num_pts == 30
    config.sampler.params.num_points = 20
    assert configure_reference_renewal(config, 4) == 80
    assert config.criterion.params.min_num_pts == 20
    for invalid in (True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            configure_reference_renewal(config, invalid)


def test_registration_retry_requires_fresh_native_consensus_and_preserves_remaining_ids():
    source = np.zeros((12, 3))
    current = source.copy()
    current[6:, 0] = 0.03
    seen = []

    def search(p0, tgt_pcd, weights, mask, init_pose):
        ids = np.flatnonzero(mask)
        seen.append(ids.tolist())
        if len(ids) != 6:
            return None
        actual = ids[:5]
        mask[actual] = False
        return {"inliers": actual, "ninliers": len(actual)}

    solver = SimpleNamespace(_RANSAC=search, _min_inliers=5, _sample_size=4, _inlier_thres=0.004)
    install_prior_supported_recovery(solver)
    pool = np.ones(12, dtype=bool)
    result = solver._RANSAC(source, current, None, pool, np.eye(4))
    assert result["prior_supported_recovery"]
    assert seen == [list(range(12)), list(range(6))]
    assert np.flatnonzero(pool).tolist() == list(range(5, 12))
    # No second recovery on the leftover pool, and no pose when current depth disagrees.
    assert solver._RANSAC(source, current, None, pool, np.eye(4)) is None
    assert solver._RANSAC(source, current + 0.04, None, np.ones(12, bool), np.eye(4)) is None
    assert solver._RANSAC(source, current, None, np.ones(12, bool), None) is None
    assert len(seen) == 5
