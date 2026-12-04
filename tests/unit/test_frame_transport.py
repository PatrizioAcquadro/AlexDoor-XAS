from types import SimpleNamespace
from unittest.mock import DEFAULT, patch

import cv2
import numpy as np

from alexdoor_xas.perception.frame_transport import FrameTransport
from alexdoor_xas.perception.geometry import deproject


def native_pair_images():
    h, w = 120, 180
    gray = np.random.default_rng(5).integers(0, 255, (h, w), dtype=np.uint8)
    mask = np.ones_like(gray, bool)
    k = np.array([[140.0, 0, 90], [0, 140, 60], [0, 0, 1]])
    sensor = dict(
        time_s=1.0,
        frame=1,
        intrinsics=k,
        rgb=np.repeat(gray[..., None], 3, axis=2),
        depth_m=np.ones((h, w, 1)),
        valid_depth=mask[..., None],
    )
    y, x = np.mgrid[15 : h - 15 : 10, 15 : w - 15 : 10]
    points = deproject(np.ones(x.size), np.c_[x.ravel(), y.ravel()], k, np.eye(4))
    yes = np.ones(len(points), bool)
    packet = dict(
        identity=dict(present=True, returned_same_id=False, sam3_id=3),
        objects=[
            dict(
                object_id=9,
                lost=False,
                camera_from_map=np.eye(4),
                source_points=points,
                current_points=points,
                inliers=yes,
                measured_correspondences=yes,
            )
        ],
        cue=dict(available_s=1.35, shape=(h, w), ids=[3], masks=[np.packbits(mask).tobytes()]),
    )
    current = dict(
        sensor,
        time_s=1.4,
        frame=2,
        rgb=cv2.warpAffine(sensor["rgb"], np.float32([[1, 0, 2], [0, 1, 0]]), (w, h)),
    )
    return sensor, packet, current


def test_current_depth_transports_original_native_pairs_only_after_anchor_arrival():
    sensor, native, current = native_pair_images()
    transport = FrameTransport()
    transport.observe_native(sensor, native, 0.004)
    assert transport.packet(current, 1.34, 0.004) is None
    result = transport.packet(current, 1.4, 0.004)
    pose = result["objects"][0]["camera_from_map"]
    np.testing.assert_allclose(pose[:3, 3], [2 / 140, 0, 0], atol=0.001)
    assert result["anchor_s"] == 1 and result["capture_s"] == 1.4 and result["material_roi"][0] == 3
    assert (
        transport.packet(
            dict(current, valid_depth=np.zeros_like(current["valid_depth"])), 1.4, 0.004
        )
        is None
    )
    native["identity"]["returned_same_id"] = True
    transport.observe_native(sensor, native, 0.004)
    assert transport.packet(current, 1.4, 0.004) is None


def test_completed_update_stays_private_until_its_measured_finish_time():
    transport = FrameTransport()
    before = SimpleNamespace(config={"plane_tolerance_m": 0.004}, candidates=[])
    after = SimpleNamespace(config=before.config, candidates=[])
    transport.pending = 2.04, after
    assert transport.step({}, 2.03, before, 0) is before
    assert transport.step({}, 2.04, before, 0) is after
    assert transport.pending is None and transport.count == 1


def test_continuous_identity_keeps_available_anchor_until_replacement_is_ready():
    sensor, native, current = native_pair_images()
    transport = FrameTransport()
    transport.observe_native(sensor, native, 0.004)
    newer = dict(sensor, time_s=1.2, frame=2)
    native["cue"]["available_s"] = 1.45
    transport.observe_native(newer, native, 0.004)
    assert transport.packet(current, 1.4, 0.004)["anchor_s"] == 1.0
    assert transport.packet(dict(current, time_s=1.5), 1.5, 0.004)["anchor_s"] == 1.2
    native["identity"]["returned_same_id"] = True
    transport.observe_native(newer, native, 0.004)
    assert transport.packet(current, 1.4, 0.004) is None


def test_occluded_native_samples_can_use_visible_tracks_from_another_measured_view():
    sensor, native, current = native_pair_images()
    transport = FrameTransport()
    transport.observe_native(sensor, native, 0.004)
    obj = native["objects"][0]
    obj["inliers"] = obj["current_points"][:, 0] < -0.05
    transport.observe_native(dict(sensor, time_s=1.2), native, 0.004)
    current["valid_depth"] = current["valid_depth"].copy()
    current["valid_depth"][:, :90] = False
    assert transport.anchor[0]["time_s"] == 1.2
    assert transport.packet(current, 1.4, 0.004)["anchor_s"] == 1.0
    current["valid_depth"][:] = False
    assert transport.packet(current, 1.4, 0.004) is None


def test_alternate_panel_fit_requires_current_pixels_and_depth_to_agree():
    sensor, native, current = native_pair_images()
    original_fit = cv2.findHomography
    for offset in ([0, 0, 0], [0.05, 0, 0], [0, 0, 0.025]):
        transport = FrameTransport()
        transport.observe_native(sensor, native, 0.004)
        obj = dict(native["objects"][0])
        newer = dict(sensor, time_s=1.2)
        transport.observe_native(newer, dict(native, objects=[obj]), 0.004)
        # A misregistered second map must veto a fit even if the first map is sound.
        transport.anchor[-1][:] += np.asarray(offset)
        with patch.object(cv2, "findHomography", wraps=original_fit) as fit:
            fit.side_effect = [(None, None), DEFAULT]
            result = transport.packet(current, 1.4, 0.004)
        if any(offset):
            assert result is None and transport.reason == "native_views_disagree"
        else:
            assert result["anchor_s"] == 1.0 and result["capture_s"] == 1.4
            assert transport.view_check["agreeing"] >= 8
