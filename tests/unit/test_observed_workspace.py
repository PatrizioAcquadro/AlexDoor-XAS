"""Static recorded rays never become fresh dynamic observations or truth geometry."""

import numpy as np
import pytest

from alexdoor_xas.perception.scan import ObservedSpace
from alexdoor_xas.perception.workspace import CommonWorkspace


def space(depth, timestamp):
    config = dict(inspection=dict(sample_times_s=[1, 2]), plane_tolerance_m=0.004)
    result = ObservedSpace(config)
    result.add(
        dict(
            time_s=np.asarray(timestamp),
            frame=np.asarray(1),
            camera_world=np.eye(4),
            intrinsics=np.array([[100.0, 0, 40], [0, 100.0, 40], [0, 0, 1]]),
            depth_m=np.full((80, 80, 1), depth),
            valid_depth=np.ones((80, 80, 1), bool),
        )
    )
    return result


def test_common_workspace_requires_all_calibration_conditions_and_keeps_source_clocks():
    a, b = space(2.0, 1.0), space(2.1, 2.0)
    common = CommonWorkspace([a, b], (0.001, 0.001))
    support = common.query_static([[0, 0, 1]], [0.01])
    assert support.collision_clearance_m > 0
    assert support.source_clocks == (((1.0, 1.0),), ((2.0, 2.0),))
    # A condition with an unobserved volume cannot be dropped in favor of another.
    blocked = CommonWorkspace([a, space(0.9, 2.0)], (0.001, 0.001))
    missing = blocked.query_static([[0, 0, 1]], [0.01])
    assert missing.unknown_in_envelope and missing.collision_clearance_m is None
    assert blocked.query_static([], []).unknown_in_envelope
    assert blocked.query_static([[0, 0, 1]], 0.01).unknown_in_envelope


def test_camera_uncertainty_erodes_static_space_without_filling_it():
    rays = space(2.0, 1.0)
    assert (
        CommonWorkspace([rays], (0.0, 0.0)).query_static([[0, 0, 1]], [0.01]).collision_clearance_m
        > 0
    )
    uncertain = CommonWorkspace([rays], (0.5, 0.5)).query_static([[0, 0, 1]], [0.01])
    assert uncertain.unknown_in_envelope and uncertain.collision_clearance_m is None


def test_cached_free_ball_retains_volume_and_calibration_margin(monkeypatch):
    workspace = CommonWorkspace([space(2.0, 1.0)], (0.001, 0.01))
    first = workspace.query_static([[0, 0, 1]], [0.01], cover_ids=["robot_cell"])
    original = workspace._query_uncached
    calls = []

    def counted(centers, radii):
        calls.append(True)
        return original(centers, radii)

    monkeypatch.setattr(workspace, "_query_uncached", counted)
    moved = workspace.query_static([[0.001, 0, 1]], [0.011], cover_ids=["robot_cell"])
    assert not calls and workspace.cache_hits == 1
    assert moved.collision_clearance_m < first.collision_clearance_m - 0.002
    assert moved.source_clocks == first.source_clocks
    outside = workspace.query_static([[2.0, 0, 1]], [0.01], cover_ids=["robot_cell"])
    assert calls and outside.unknown_in_envelope


def test_workspace_owns_static_input_and_does_not_cache_unknown_geometry():
    rays = space(2.0, 1.0)
    workspace = CommonWorkspace([rays], (0.0, 0.0))
    rays.views.clear()
    good = workspace.query_static([[0, 0, 1]], [0.01], cover_ids=["cell"])
    assert good.collision_clearance_m > 0
    assert workspace.query_static([[0, 0, 3]], [0.01], cover_ids=["unknown"]).unknown_in_envelope
    assert "unknown" not in workspace._free_covers


def test_recorded_workspace_normalizes_explicit_legacy_sampling_without_rewriting(
    tmp_path, monkeypatch
):
    import json

    import h5py
    import pytest

    path = tmp_path / "workspace.hdf5"
    raw = np.array([[100.0, 0, 40], [0, 100.0, 40], [0, 0, 1]])
    with h5py.File(path, "w") as source:
        source.attrs["complete"] = True
        metadata = source.create_group("metadata")
        metadata.attrs["calibration"] = json.dumps({"depth_interval_m": [0.1, 5]})
        metadata.attrs["camera_fk_error"] = json.dumps({"position_m": 0, "rotation_rad": 0})
        observed = source.create_group("observations")
        observed["time_s"] = [1.0]
        observed["frame"] = [0]
        observed["depth_m"] = np.ones((1, 80, 80, 1)) * 2
        observed["valid_depth"] = np.ones((1, 80, 80, 1), bool)
        observed["intrinsics"] = raw[None]
        observed["camera_world"] = np.eye(4)[None]
    config = dict(
        inspection=dict(sample_times_s=[1]),
        plane_tolerance_m=0.004,
        camera_pixel_center_offset_xy=[0.5, 0.5],
    )
    common = CommonWorkspace.from_recordings([path], config, [0, 0])
    view = next(iter(common.spaces[0].views.values()))
    np.testing.assert_array_equal(view["intrinsics"][:2, 2], raw[:2, 2] - 0.5)
    assert common.source_clocks == (((1.0, 1.0),),)
    from alexdoor_xas.perception.workspace import ObservedBackground

    indexed = []
    original_index = ObservedSpace.index_static_points

    def index(space):
        indexed.append(len(space.views))
        return original_index(space)

    monkeypatch.setattr(ObservedSpace, "index_static_points", index)
    background = ObservedBackground.from_recording_groups(
        [[dict(path=str(path), sample_times_s=[1.0])]], config, [0, 0], [1, 2]
    )
    assert indexed == [1]  # Only the final condition bank is indexed.
    assert not next(iter(background.spaces[0].views.values()))["depth_m"].flags.writeable
    supported = background.query_background([[0, 0, 1]], [0.01], current_foreground_margin_m=0.1)
    assert supported.collision_clearance_m > 0
    assert supported.source_clocks == (((str(path.resolve()), 1.0, 1.0),),)
    with h5py.File(path, "r+") as source:
        np.testing.assert_array_equal(source["observations/intrinsics"][0], raw)
        source["metadata"].attrs["calibration"] = json.dumps(
            {"depth_interval_m": [0.1, 5], "pixel_center_offset_xy": [0, 0]}
        )
    with pytest.raises(ValueError, match="mismatch"):
        CommonWorkspace.from_recordings([path], config, [0, 0])


def test_constructive_ray_pyramid_covers_original_radius_despite_raster_padding():
    observed = space(2.0, 1.0)
    view = next(iter(observed.views.values()))
    view["valid_depth"][35, 40] = False
    workspace = CommonWorkspace([observed], (0.0, 0.0))
    # The large raster rectangle includes an unnecessary unknown border pixel.
    direct = workspace.query_static([[0, 0, 1]], [0.03])
    assert direct.unknown_in_envelope and direct.collision_clearance_m is None
    smaller = workspace.query_static([[0, 0, 1]], [0.0285])
    assert smaller.collision_clearance_m > 0.0015
    full = workspace.query_static([[0, 0, 1]], [0.03], cover_ids=["whole_sweep"])
    assert not full.unknown_in_envelope and full.collision_clearance_m > 0
    assert full.collision_clearance_m <= smaller.collision_clearance_m - 0.0015 + 1e-12
    assert workspace._free_covers["whole_sweep"][1] == 0.03
    assert full.source_clocks == workspace.source_clocks


@pytest.mark.parametrize("occupied", [False, True])
def test_constructive_cover_never_fills_actual_unknown_or_occupied_volume(occupied):
    observed = space(2.0, 1.0)
    view = next(iter(observed.views.values()))
    if occupied:
        view["depth_m"][40, 40] = 1.0
    else:
        view["valid_depth"][40, 40] = False
    workspace = CommonWorkspace([observed], (0.0, 0.0))
    full = workspace.query_static([[0, 0, 1]], [0.03], cover_ids=["whole_sweep"])
    assert full.collision_clearance_m is None
    assert "whole_sweep" not in workspace._free_covers


def test_subcover_certifies_whole_ball_beside_oblique_surface_and_keeps_unknown_holes():
    observed = space(2.0, 1.0)
    view = next(iter(observed.views.values()))
    u = np.arange(80)[None, :, None]
    # Measured plane z - x = 1.18, normal distance 0.18/sqrt(2) from the center.
    view["depth_m"][:] = 1.18 / (1 - (u - 40) / 100)
    workspace = CommonWorkspace([observed], (0.0, 0.0))
    direct = workspace.query_static([[0, 0, 1]], [0.1])
    assert direct.collision_clearance_m is None and not direct.occupied
    full = workspace.query_static([[0, 0, 1]], [0.1], cover_ids=["complete_ball"])
    assert full.collision_clearance_m > 0
    assert full.collision_clearance_m < 0.18 / np.sqrt(2) - 0.1
    assert workspace._free_covers["complete_ball"][1] == 0.1
    # An off-center missing ray traverses the actual sphere; subdivisions cannot fill it.
    view["valid_depth"][40, 48] = False
    unknown = CommonWorkspace([observed], (0.0, 0.0))
    assert unknown.query_static([[0, 0, 1]], [0.1], cover_ids=["hole"]).unknown_in_envelope
    assert "hole" not in unknown._free_covers


def test_moving_scaled_subcover_reuses_complete_partition_and_rejects_new_unknown(monkeypatch):
    observed = space(2.0, 1.0)
    view = next(iter(observed.views.values()))
    u = np.arange(80)[None, :, None]
    view["depth_m"][:] = 1.18 / (1 - (u - 40) / 100)
    view["valid_depth"][40, 60] = False
    workspace = CommonWorkspace([observed], (0.0, 0.0))
    first = workspace.query_static([[0, 0, 1]], [0.1], cover_ids=["ball"])
    assert first.collision_clearance_m > 0 and workspace._subcovers["ball"]
    calls = []
    original = workspace._query_uncached

    def counted(centers, radii):
        calls.append(True)
        return original(centers, radii)

    monkeypatch.setattr(workspace, "_query_uncached", counted)
    # Translation exceeds the old root margin. Retained leaves still cover the
    # WHOLE translated/scaled sphere, with each leaf paying its own growth.
    moved = workspace.query_static([[0.004, 0, 1.004]], [0.101], cover_ids=["ball"])
    assert moved.collision_clearance_m > 0 and workspace.cache_hits == 1
    assert moved.collision_clearance_m < 0.18 / np.sqrt(2) - 0.101
    assert moved.source_clocks == first.source_clocks
    reused_calls = len(calls)
    fresh = CommonWorkspace([observed], (0.0, 0.0))
    fresh_calls = []
    fresh_original = fresh._query_uncached

    def fresh_counted(centers, radii):
        fresh_calls.append(True)
        return fresh_original(centers, radii)

    monkeypatch.setattr(fresh, "_query_uncached", fresh_counted)
    assert (
        fresh.query_static([[0.004, 0, 1.004]], [0.101], cover_ids=["ball"]).collision_clearance_m
        > 0
    )
    assert reused_calls < len(fresh_calls)
    unknown = workspace.query_static([[0.15, 0, 1.15]], [0.101], cover_ids=["ball"])
    assert unknown.unknown_in_envelope and unknown.collision_clearance_m is None


@pytest.mark.parametrize("occupied", [False, True])
def test_failed_subcover_rechecks_moved_and_scaled_volume(monkeypatch, occupied):
    observed = space(2.0, 1.0)
    view = next(iter(observed.views.values()))
    if occupied:
        view["depth_m"][40, 40] = 0.9
    else:
        view["valid_depth"][40, 40] = False
    workspace = CommonWorkspace([observed], (0.0, 0.0))
    fresh = CommonWorkspace([observed], (0.0, 0.0))
    center = np.array([0.0, 0.0, 1.0])
    assert workspace._subcover_margin(center, 0.03, key="finger") is None
    assert "finger" in workspace._unresolved_leaves

    original = workspace._query_uncached
    probes = []

    def counted(centers, radii):
        probes.append(centers.copy())
        return original(centers, radii)

    monkeypatch.setattr(workspace, "_query_uncached", counted)
    assert workspace._subcover_margin(center, 0.03, key="finger") is None
    assert len(probes) == 7
    probes.clear()
    moved = center + [0.0001, 0, 0]
    assert workspace._subcover_margin(moved, 0.031, key="finger") is None
    assert fresh._subcover_margin(moved, 0.031, key="finger") is None
    np.testing.assert_array_equal(probes[0][0], moved)
    # Once the whole region clears the ray, the old hole cannot veto motion.
    clear = center + [0.09, 0, 0]
    margin = workspace._subcover_margin(clear, 0.02, key="finger")
    assert margin == fresh._subcover_margin(clear, 0.02, key="finger")
    assert margin > 0 and "finger" not in workspace._unresolved_leaves


def test_static_point_index_preserves_direct_occupancy_free_and_unknown_queries():
    from copy import deepcopy

    observed = space(2.0, 1.0)
    view = next(iter(observed.views.values()))
    u = np.arange(80)[None, :, None]
    view["depth_m"][:] = 1.18 / (1 - (u - 40) / 100)
    view["valid_depth"][40, 48] = False
    indexed = deepcopy(observed)
    indexed.index_static_points()
    rng = np.random.default_rng(37)
    for center, radius in zip(
        rng.uniform([-0.3, -0.2, 0.8], [0.3, 0.2, 1.4], (80, 3)),
        rng.uniform(0.001, 0.12, 80),
        strict=True,
    ):
        direct = observed.query(center[None], np.array([radius]))
        fast = indexed.query(center[None], np.array([radius]))
        assert fast == direct
    assert not next(iter(indexed.views.values()))["depth_m"].flags.writeable


def test_static_point_index_keeps_inclusive_occupancy_at_float_boundaries():
    from copy import deepcopy

    observed = space(2.0, 1.0)
    indexed = deepcopy(observed)
    indexed.index_static_points()
    for z in [np.nextafter(2.014, 0.0), 2.014, np.nextafter(2.014, np.inf)]:
        assert observed.query([[0, 0, z]], [0.01]) == indexed.query([[0, 0, z]], [0.01])


def test_coarse_stop_queries_defer_constructive_work_without_caching_unknown():
    observed = space(2.0, 1.0)
    view = next(iter(observed.views.values()))
    u = np.arange(80)[None, :, None]
    view["depth_m"][:] = 1.18 / (1 - (u - 40) / 100)
    workspace = CommonWorkspace([observed], (0.0, 0.0))
    coarse = workspace.query_static([[0, 0, 1]], [0.1], cover_ids=["box"], constructive=False)
    assert coarse.unknown_in_envelope and "box" not in workspace._free_covers
    full = workspace.query_static([[0, 0, 1]], [0.1], cover_ids=["box"])
    assert full.collision_clearance_m > 0
    reused = workspace.query_static([[0, 0, 1]], [0.1], cover_ids=["box"], constructive=False)
    assert reused.collision_clearance_m == full.collision_clearance_m
    assert reused.source_clocks == coarse.source_clocks


def test_historical_free_background_never_replaces_current_foreground_or_drops_a_condition():
    from alexdoor_xas.perception.workspace import ObservedBackground

    moving = space(0.9, 1.0)
    moving.views.update(space(2.0, 2.0).views)
    background = ObservedBackground([moving, space(2.1, 1.0)], (0.001, 0.001))
    with pytest.raises(ValueError, match="requires_current_foreground"):
        background.query_static([[0, 0, 1]], [0.01])
    for margin in [None, -0.001, 0.0, float("nan")]:
        with pytest.raises(ValueError, match="missing_current_foreground"):
            background.query_background([[0, 0, 1]], [0.01], current_foreground_margin_m=margin)
    good = background.query_background([[0, 0, 1]], [0.01], current_foreground_margin_m=0.02)
    assert 0 < good.collision_clearance_m <= 0.02
    assert good.source_clocks[0] == (("calibration-0", 1.0, 1.0), ("calibration-0", 2.0, 2.0))
    blocked = ObservedBackground([moving, space(0.9, 1.0)], (0.001, 0.001))
    unknown = blocked.query_background([[0, 0, 1]], [0.01], current_foreground_margin_m=0.02)
    assert unknown.unknown_in_envelope and unknown.collision_clearance_m is None


def test_background_reuses_largest_valid_ray_certificate_within_each_condition():
    from alexdoor_xas.perception.workspace import ObservedBackground

    # Reverse traversal sees the shallow positive witness first. A deeper valid
    # witness provides a larger real margin, avoiding unnecessary future rebuilds.
    observed = space(3.0, 1.0)
    observed.views.update(space(1.05, 2.0).views)
    result = ObservedBackground([observed], (0.0, 0.0)).query_background(
        [[0, 0, 1]],
        [0.01],
        current_foreground_margin_m=1.0,
    )
    shallow = ObservedBackground([space(1.05, 2.0)], (0.0, 0.0)).query_background(
        [[0, 0, 1]],
        [0.01],
        current_foreground_margin_m=1.0,
    )
    deep = ObservedBackground([space(3.0, 1.0)], (0.0, 0.0)).query_background(
        [[0, 0, 1]],
        [0.01],
        current_foreground_margin_m=1.0,
    )
    assert result.collision_clearance_m == deep.collision_clearance_m
    assert result.collision_clearance_m > shallow.collision_clearance_m


def test_neighboring_cover_keys_reuse_only_complete_containing_free_balls(monkeypatch):
    workspace = CommonWorkspace([space(2.0, 1.0)], (0.001, 0.01))
    first = workspace.query_static([[0, 0, 1]], [0.01], cover_ids=["first"])
    original = workspace._query_uncached
    calls = []

    def counted(centers, radii):
        calls.append(True)
        return original(centers, radii)

    monkeypatch.setattr(workspace, "_query_uncached", counted)
    nearby = workspace.query_static([[0.001, 0, 1]], [0.012], cover_ids=["different_cell"])
    assert nearby.collision_clearance_m > 0 and not calls
    assert nearby.source_clocks == first.source_clocks
    unknown = workspace.query_static([[0.8, 0, 1]], [0.1], cover_ids=["outside_free_ball"])
    assert unknown.collision_clearance_m is None and calls


def test_camera_pose_error_bounds_farthest_point_of_the_entire_sphere(monkeypatch):
    workspace = CommonWorkspace([space(2.0, 1.0)], (0.001, 0.01))
    owned = workspace.spaces[0]
    query = owned.query
    radii_seen = []

    def measured(centers, radii):
        radii_seen.extend(radii)
        return query(centers, radii)

    monkeypatch.setattr(owned, "query", measured)
    workspace.query_static([[0, 0, 1]], [0.1])
    # Rotate the farthest point [0,0,1.1] around the camera's Y axis.
    farthest_displacement = 2 * 1.1 * np.sin(0.01 / 2)
    assert radii_seen[0] - 0.1 >= 0.001 + farthest_displacement - 1e-12


def test_background_convex_cover_preserves_complete_interiors_and_side_planes():
    from itertools import product

    from alexdoor_xas.perception.workspace import ObservedBackground

    observed = space(2.0, 1.0)
    corners = np.array(list(product(*[[-0.3, 0.3], [-0.01, 0.01], [1.8, 1.85]])))
    background = ObservedBackground([observed], (0.001, 0.001))
    good = background.query_convex_background(corners, 0.005, current_foreground_margin_m=0.1)
    assert 0 < good.collision_clearance_m <= 0.1
    cached = background.query_cached_background(
        [[0.0, 0.0, 1.8]], [0.005], current_foreground_margin_m=0.1
    )
    assert cached.collision_clearance_m > 0
    assert cached.source_clocks == good.source_clocks
    assert background.query_cached_background(
        [[0.0, 0.0, 1.99]], [0.02], current_foreground_margin_m=0.1
    ).unknown_in_envelope
    center = corners.mean(0)
    radius = np.linalg.norm(corners - center, axis=1).max() + 0.005
    assert background.query_background(
        [center], [radius], current_foreground_margin_m=0.1, constructive=False
    ).unknown_in_envelope
    # A missing INTERIOR ray prevents a complete box certificate.
    next(iter(observed.views.values()))["valid_depth"][40, 40] = False
    missing = ObservedBackground([observed], (0.001, 0.001))
    assert missing.query_convex_background(
        corners, 0.005, current_foreground_margin_m=0.1
    ).unknown_in_envelope
    outside = corners + [2, 0, 0]
    assert background.query_convex_background(
        outside, 0.005, current_foreground_margin_m=0.1
    ).unknown_in_envelope
    for guard in [None, 0, -1, float("nan")]:
        with pytest.raises(ValueError, match="foreground"):
            background.query_convex_background(corners, 0.005, current_foreground_margin_m=guard)


def test_convex_witness_bounds_motion_from_original_and_requires_current_guard():
    from alexdoor_xas.perception.workspace import ObservedBackground

    background = ObservedBackground([space(2.0, 1.0)], (0.001, 0.001))
    vertices = np.array([[-0.1, 0, 1.8], [0.1, 0, 1.8], [0, 0.1, 1.8]])

    def query(v, radius=0.005, guard=1.0):
        return background.query_convex_background(
            v, radius, current_foreground_margin_m=guard, cover_id="forearm"
        )

    initial = query(vertices)
    assert initial.collision_clearance_m > 0.003
    moved = vertices + [0, 0, 0.001]
    assert 0 < query(moved).collision_clearance_m < initial.collision_clearance_m
    assert query(moved, guard=0.0005).collision_clearance_m == 0.0005
    with pytest.raises(ValueError, match="foreground"):
        query(moved, guard=None)
    for dz in np.arange(0.005, 0.22, 0.005):
        last = query(vertices + [0, 0, dz])
    assert last.unknown_in_envelope
    outside = vertices.copy()
    outside[-1, 2] = 2.1
    assert query(outside).unknown_in_envelope
    assert query(vertices, radius=0.25).unknown_in_envelope


def test_parallel_indexes_publish_only_complete_results_and_join_failed_builds(monkeypatch):
    from threading import Event

    import scipy.spatial

    observed = space(2.0, 1.0)
    observed.views.update(space(1.0, 2.0).views)
    original = scipy.spatial.cKDTree
    completed = Event()

    def build(cloud):
        if cloud[0, 2] > 1.5:
            raise ValueError("injected_static_index_failure")
        result = original(cloud)
        completed.set()
        return result

    monkeypatch.setattr(scipy.spatial, "cKDTree", build)
    with pytest.raises(ValueError, match="injected_static_index_failure"):
        observed.index_static_points()
    assert observed._static_points == {}
    assert completed.is_set()


def test_static_rectangle_index_matches_full_pixels_at_edges_and_unknown_holes():
    from alexdoor_xas.perception.scan import _DepthRectangles

    rng = np.random.default_rng(173)
    depth = rng.uniform(0.1, 4, (79, 113)).astype(np.float32)
    valid = np.ones(depth.shape, bool)
    depth[16, 32], depth[40, 70], depth[61, 3] = np.nan, 0, -1
    valid[7, 90] = False
    indexed = _DepthRectangles(depth, valid)
    rectangles = [
        ([0, 0], [112, 78]),
        ([16, 16], [31, 31]),
        ([112, 78], [112, 78]),
        ([32, 16], [32, 16]),
    ]
    for _ in range(300):
        a, b = rng.integers([0, 0], [113, 79], size=(2, 2))
        rectangles.append((np.minimum(a, b), np.maximum(a, b)))
    for lower, upper in rectangles:
        x0, y0 = lower
        x1, y1 = np.asarray(upper) + 1
        region = depth[y0:y1, x0:x1]
        good = valid[y0:y1, x0:x1] & np.isfinite(region) & (region > 0)
        count, minimum = indexed.query(lower, upper)
        assert count == good.sum()
        if good.all():
            assert minimum == region.min()
        else:
            assert minimum is None


def test_background_view_filter_keeps_boundary_and_nonstandard_projection():
    from alexdoor_xas.perception.workspace import ObservedBackground

    background = ObservedBackground([space(2.0, 1.0)], (0.001, 0.001))
    # The old reader pads floor/ceil by one pixel. Keep exact boundaries and
    # immediate representable neighbors, including a zero-depth center.
    for x in [-0.39, np.nextafter(-0.39, -np.inf), 0.38, np.nextafter(0.38, np.inf)]:
        assert background._background_view_candidates(np.array([x, 0, 1.0]), 0)[0]
    assert background._background_view_candidates(np.zeros(3), 0)[0]
    for center in [[2, 0, 1], [0, -2, 1], [0, 0, -1]]:
        assert not background._background_view_candidates(np.array(center), 0)[0]
    # The padded-image proof applies only to the conventional pinhole denominator.
    background._background_cameras[0][2][0, 2] = [0.1, 0, 1]
    assert background._background_view_candidates(np.array([2, 0, 1]), 0)[0]


def test_background_view_filter_preserves_original_ray_reader_on_perturbed_views(monkeypatch):
    from scipy.spatial.transform import Rotation

    from alexdoor_xas.perception.workspace import ObservedBackground

    rng = np.random.default_rng(2711)
    observed = space(2.0, 1.0)
    for i in range(12):
        sensor = next(iter(space(float(rng.uniform(0.8, 3)), 1.0).views.values()))
        sensor["camera_world"][:3, :3] = Rotation.from_rotvec(rng.normal(0, 0.8, 3)).as_matrix()
        sensor["camera_world"][:3, 3] = rng.normal(0, 0.5, 3)
        sensor["intrinsics"][0, 1] = rng.uniform(-10, 10)
        sensor["valid_depth"][20:24, 30:33] = False
        observed.views[i + 2] = sensor
    background = ObservedBackground([observed, space(2.1, 1.0)], (0.001, 0.002))
    original = background._background_view_candidates
    skipped = 0
    centers = np.r_[rng.uniform([-2, -2, -1], [2, 2, 3], (160, 3)), [[0, 0, 1]]]
    for center in centers:
        radius = float(rng.uniform(0, 0.08))
        for condition, views in enumerate(background.views_by_condition):
            for candidate, view in zip(original(center, condition), views, strict=True):
                if candidate:
                    continue
                sensor = next(iter(view.views.values()))
                lever = np.linalg.norm(center - sensor["camera_world"][:3, 3]) + radius
                enlarged = radius + 0.001 + 2 * lever * np.sin(0.002 / 2)
                assert view.query(center[None], np.array([enlarged])).collision_clearance_m is None
                skipped += 1
        actual = background._query_uncached(center[None], np.array([radius]))
        monkeypatch.setattr(
            background,
            "_background_view_candidates",
            lambda c, i: [True] * len(background.views_by_condition[i]),
        )
        expected = background._query_uncached(center[None], np.array([radius]))
        monkeypatch.setattr(background, "_background_view_candidates", original)
        assert actual == expected
    assert skipped > 500


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
def test_occupied_batch_keeps_later_unknown_support_and_source_clocks(indexed, order):
    observed = space(2.0, 1.0)
    observed.views.update(space(2.1, 2.0).views)
    if indexed:
        observed.index_static_points()
    centers = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 1.0], [20.0, 0.0, 1.0]])
    separate = [observed.query(center[None], [0.01]) for center in centers]
    combined = observed.query(centers[list(order)], [0.01] * 3)
    assert combined.occupied == any(s.occupied for s in separate)
    assert combined.unknown_in_envelope == any(s.unknown_in_envelope for s in separate)
    assert combined.occupied and combined.unknown_in_envelope
    assert combined.collision_clearance_m is None
    assert combined.reason == "observed_occupied_space"
    assert combined.support.acquired_s == 1.0
    assert combined.support.available_s == combined.support.supported_s == 2.0


@pytest.mark.parametrize(
    ("depth", "center", "radius", "hole", "has_witness", "occupied"),
    [
        (2.0, [0, 0, 1], 0.01, False, True, False),
        (1.0, [0, 0, 1], 0.01, False, False, True),
        (2.0, [0, 0, 1], 0.01, True, False, False),
        (2.0, [-0.39, 0, 1], 0.001, False, False, False),
        (2.0, [0, 0, 0], 0.001, False, False, False),
    ],
)
def test_historical_view_checks_occupancy_for_positive_witnesses(
    depth, center, radius, hole, has_witness, occupied
):
    from alexdoor_xas.perception.workspace import ObservedBackground

    observed = space(depth, 1.0)
    if hole:
        next(iter(observed.views.values()))["valid_depth"][40, 40] = False
    background = ObservedBackground([observed], (0.0, 0.0))
    (view,) = background.views_by_condition[0]
    (key,) = view.views
    tree, pixels = view._static_points[key]
    calls = []

    class CountedTree:
        data = tree.data

        def query_ball_point(self, *args):
            calls.append(True)
            return tree.query_ball_point(*args)

    view._static_points[key] = CountedTree(), pixels
    center = np.asarray(center, dtype=float)
    direct = view.query(center[None], [radius])
    assert direct.occupied is occupied
    assert (direct.collision_clearance_m is not None) is has_witness
    calls.clear()
    assert view._historical_clearance(center, radius) == direct.collision_clearance_m
    assert len(calls) == int(has_witness)


def test_historical_occupancy_can_veto_a_positive_ray_witness():
    from scipy.spatial import cKDTree

    from alexdoor_xas.perception.workspace import ObservedBackground

    background = ObservedBackground([space(2.0, 1.0)], (0.0, 0.0))
    (view,) = background.views_by_condition[0]
    (key,) = view.views
    center = np.array([0.0, 0.0, 1.0])
    assert view._historical_clearance(center, 0.01) > 0
    # Supply a conflicting return to exercise the occupied-point veto even when
    # the depth rectangle would otherwise prove positive clearance.
    view._static_points[key] = cKDTree([center]), np.array([[40, 40]])
    assert view.query(center[None], [0.01]).occupied
    assert view._historical_clearance(center, 0.01) is None
    support = background.query_background(center[None], [0.01], current_foreground_margin_m=0.1)
    assert support.unknown_in_envelope and support.collision_clearance_m is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_historical_planes_preserve_exact_margins_at_camera_and_depth_boundaries(dtype):
    from alexdoor_xas.perception.workspace import ObservedBackground

    observed = space(2.0, 1.0)
    sensor = next(iter(observed.views.values()))
    sensor["intrinsics"] = np.array([[100, 2.3, 40], [0, 110, 40], [0.03, 0.02, 1]], dtype=dtype)
    background = ObservedBackground([observed], (0.0, 0.0))
    (view,) = background.views_by_condition[0]
    rng = np.random.default_rng(491)
    for center in np.r_[
        rng.uniform([-0.4, -0.4, 0.5], [0.4, 0.4, 2.1], (150, 3)),
        [[-0.39, 0, 1], [np.nextafter(-0.39, 0), 0, 1], [0, 0, 1.986]],
    ]:
        for radius in (0.0, 0.01, 0.1):
            expected = view.query(center[None], [radius]).collision_clearance_m
            assert view._historical_clearance(center, radius) == expected


def test_historical_reader_stops_at_first_invalid_expansion():
    from alexdoor_xas.perception.workspace import ObservedBackground

    observed = space(2.0, 1.0)
    next(iter(observed.views.values()))["valid_depth"][40, 46] = False
    background = ObservedBackground([observed], (0.0, 0.0))
    (view,) = background.views_by_condition[0]
    (key,) = view.views
    rectangles = view._depth_rectangles[key]
    calls = []

    class CountedRectangles:
        def query(self, lower, upper, *, minimum=True):
            if minimum:
                calls.append((tuple(lower), tuple(upper)))
            return rectangles.query(lower, upper, minimum=minimum)

    view._depth_rectangles[key] = CountedRectangles()
    center = np.array([0.0, 0.0, 1.0])
    reference = view.query(center[None], [0.01]).collision_clearance_m
    assert reference > 0 and len(calls) == 4
    calls.clear()
    assert view._historical_clearance(center, 0.01) == reference
    assert len(calls) == 2


def test_historical_reader_depth_bound_keeps_only_strict_improvements():
    from alexdoor_xas.perception.workspace import ObservedBackground

    background = ObservedBackground([space(1.08, 1.0)], (0.0, 0.0))
    (view,) = background.views_by_condition[0]
    center = np.array([0.0, 0.0, 1.0])
    reference = view.query(center[None], [0.01]).collision_clearance_m
    assert reference > 0
    assert view._historical_clearance(center, 0.01, incumbent=reference) is None
    assert (
        view._historical_clearance(center, 0.01, incumbent=np.nextafter(reference, 0.0))
        == reference
    )


def test_batched_historical_projections_preserve_scalar_boxes_and_margins(monkeypatch):
    from scipy.spatial.transform import Rotation

    from alexdoor_xas.perception.admission import rotational_travel
    from alexdoor_xas.perception.workspace import ObservedBackground

    observed = space(2.0, 1.0)
    second = next(iter(space(2.5, 2.0).views.values()))
    second["camera_world"][:3, :3] = Rotation.from_rotvec([0.03, -0.1, 0.02]).as_matrix()
    second["camera_world"][:3, 3] = [0.05, -0.02, 0.01]
    second["intrinsics"][0, 1] = 2.7
    observed.views[2] = second
    background = ObservedBackground([observed], (0.001, 0.002))
    views = background.views_by_condition[0]
    centers = np.array(
        [
            [0, 0, 1],
            [-0.39, 0, 1],
            [np.nextafter(-0.39, 0), 0, 1],
            [0.38, 0, 1],
            [np.nextafter(0.38, np.inf), 0, 1],
            [0, 0, 0],
            [0, 0, 1.987],
        ]
    )
    checked = 0
    for center in centers:
        for radius in (0.0, 0.01, 0.1):
            expected = []
            for i, view in enumerate(views):
                sensor = next(iter(view.views.values()))
                camera, intrinsics = sensor["camera_world"], sensor["intrinsics"]
                delta = center - camera[:3, 3]
                enlarged = radius + 0.001 + rotational_travel(np.linalg.norm(delta) + radius, 0.002)
                optical = delta @ camera[:3, :3]
                if optical[2] <= enlarged:
                    continue
                signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
                projected = (optical + enlarged * signs) @ intrinsics.T
                uv = projected[:, :2] / projected[:, 2, None]
                lower = np.floor(uv.min(0)).astype(int) - 1
                upper = np.ceil(uv.max(0)).astype(int) + 1
                if (lower >= 0).all() and (upper < [80, 80]).all():
                    expected.append((i, enlarged, (optical, lower, upper)))
            projections = list(background._background_projections(center, radius, 0, [True, True]))
            for actual, scalar in zip(projections, expected, strict=True):
                assert actual[:2] == scalar[:2]
                for left, right in zip(actual[2], scalar[2], strict=True):
                    np.testing.assert_array_equal(left, right)
                checked += 1
            actual = background._query_uncached(center[None], np.array([radius]))
            with monkeypatch.context() as patch:
                patch.setattr(background, "_batchable_cameras", [False])
                expected_support = background._query_uncached(center[None], np.array([radius]))
            assert actual == expected_support
    assert checked > 0


@pytest.mark.parametrize("nonstandard", ["projective", "float32"])
def test_batched_historical_projections_keep_scalar_path_for_other_camera_layouts(nonstandard):
    from alexdoor_xas.perception.workspace import ObservedBackground

    observed = space(2.0, 1.0)
    second = next(iter(space(2.5, 2.0).views.values()))
    if nonstandard == "projective":
        second["intrinsics"][2, 0] = 0.03
    else:
        second["intrinsics"] = second["intrinsics"].astype(np.float32)
    observed.views[2] = second
    background = ObservedBackground([observed], (0.0, 0.0))
    center = np.array([0.0, 0.0, 1.0])
    assert background._background_projections(center, 0.01, 0, [True, True]) is None
    support = background.query_background(center[None], [0.01], current_foreground_margin_m=0.1)
    assert support.collision_clearance_m > 0


def test_batched_background_keeps_owned_camera_depth_and_source_clocks():
    from alexdoor_xas.perception.workspace import ObservedBackground

    observed = space(2.0, 1.0)
    observed.views.update(space(2.1, 2.0).views)
    background = ObservedBackground([observed], (0.001, 0.002))
    center, radius = np.array([[0.0, 0.0, 1.0]]), np.array([0.01])
    original = background._query_uncached(center, radius)
    assert original.collision_clearance_m > 0
    assert background._batchable_cameras == [True]
    # Later observations must not mutate a published historical ray volume or
    # give its cached projection a new clock. A new bank sees the changed input.
    for sensor in observed.views.values():
        sensor["camera_world"][:3, 3] += 0.1
        sensor["intrinsics"][0, 0] *= 2
        sensor["valid_depth"][:] = False
        sensor["time_s"] += 10
        sensor["available_s"] += 10
    assert background._query_uncached(center, radius) == original
    assert (
        ObservedBackground([observed], (0.001, 0.002))
        ._query_uncached(center, radius)
        .unknown_in_envelope
    )
