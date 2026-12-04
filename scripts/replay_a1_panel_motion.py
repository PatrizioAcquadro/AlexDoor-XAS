"""Replay a measured native door pose and transport it to fresh head-camera captures.

This shadow diagnostic never dispatches a command. It reports both anchor and
relative fit bounds, each acquisition time and the measured publication costs.
"""

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from alexdoor_xas.assets.purdue import ARM_JOINTS  # noqa: E402
from alexdoor_xas.kinematics.urdf_geometry import RobotGeometry  # noqa: E402
from alexdoor_xas.perception.geometry import deproject, integer_center_intrinsics  # noqa: E402
from alexdoor_xas.perception.ipc import unpack_array  # noqa: E402
from alexdoor_xas.perception.point2pose.tracking import (  # noqa: E402
    measured_registration,
    metric_registration_bound,
)
from alexdoor_xas.perception.provider import load_recipe  # noqa: E402
from alexdoor_xas.perception.session import PerceptionSession  # noqa: E402
from alexdoor_xas.recording.b1 import OBS_KEYS  # noqa: E402


def rigid_fit(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, b - rotation @ a
    return result


def measure_points(sensor, pixels):
    u, v = np.rint(pixels).astype(int).T
    return deproject(
        sensor["depth_m"][v, u, 0], pixels, sensor["intrinsics"], sensor["camera_world"]
    )


def seed_points(sensor, gray, mask, tolerance, rng):
    """Retain textured points on the dominant measured face of this semantic instance."""
    mask = cv2.erode(mask.astype("uint8"), np.ones((7, 7), "uint8")).astype(bool)
    depth = sensor["depth_m"][..., 0]
    mask &= sensor["valid_depth"][..., 0] & np.isfinite(depth) & (depth > 0)
    y, x = np.nonzero(mask)
    if len(x) < 100:
        return None
    selected = rng.choice(len(x), min(1024, len(x)), replace=False)
    cloud = measure_points(sensor, np.column_stack((x[selected], y[selected])))
    pixels = cv2.goodFeaturesToTrack(gray, 256, 0.005, 8, mask=mask.astype("uint8"))
    if pixels is None:
        return None
    pixels = pixels.reshape(-1, 2)
    points = measure_points(sensor, pixels)
    plane, votes = None, len(cloud) // 2
    for a, b, c in cloud[rng.integers(len(cloud), size=(32, 3))]:
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm <= 1e-8:
            continue
        normal /= norm
        offset = normal @ a
        count = int((np.abs(cloud @ normal - offset) < tolerance).sum())
        if count > votes:
            plane, votes = (normal, offset), count
    if plane is None:
        return None
    normal, offset = plane
    on_face = np.abs(points @ normal - offset) < tolerance
    if on_face.sum() < 8:
        return None
    return gray, pixels[on_face], points[on_face]


def transport(seed, sensor, gray, tolerance, rng):
    reference, pixels, points = seed
    flow = dict(winSize=(21, 21), maxLevel=3)
    current, forward, _ = cv2.calcOpticalFlowPyrLK(reference, gray, pixels, None, **flow)
    reverse, backward, _ = cv2.calcOpticalFlowPyrLK(gray, reference, current, None, **flow)
    current, reverse = current.reshape(-1, 2), reverse.reshape(-1, 2)
    u, v = np.rint(current).astype(int).T
    height, width = gray.shape
    keep = (
        (forward.ravel() != 0)
        & (backward.ravel() != 0)
        & (np.linalg.norm(reverse - pixels, axis=1) <= 1)
    )
    keep &= (u >= 0) & (v >= 0) & (u < width) & (v < height)
    u, v = u.clip(0, width - 1), v.clip(0, height - 1)
    z = sensor["depth_m"][v, u, 0]
    keep &= sensor["valid_depth"][v, u, 0] & np.isfinite(z) & (z > 0)
    if keep.sum() < 8:
        return None
    source, target = points[keep], measure_points(sensor, current[keep])
    best = np.zeros(len(source), bool)
    for index in rng.integers(len(source), size=(48, 3)):
        if len(set(index)) != 3:
            continue
        pose = rigid_fit(source[index], target[index])
        matches = np.linalg.norm(source @ pose[:3, :3].T + pose[:3, 3] - target, axis=1) < tolerance
        if matches.sum() > best.sum():
            best = matches
    if best.sum() < 8 or best.mean() <= 0.5:
        return None
    pose = rigid_fit(source[best], target[best])
    pos, ang = metric_registration_bound(source[best], target[best], pose, tolerance)
    if pos is None or pos > 0.01 or ang > np.deg2rad(5):
        return None
    return pose, pos, ang


def replay(run, config, output, period):
    if not torch.cuda.is_available():
        raise RuntimeError("Native perception and self-masking require CUDA")
    op = json.loads(config.read_text())
    recipe = load_recipe(op["geometry_recipe"], Path.cwd())
    geometry = recipe.config
    tolerance = geometry["plane_tolerance_m"]
    inspection = geometry["inspection"]["sample_times_s"]
    robot = RobotGeometry(Path(json.loads((run / "runtime.json").read_text())["urdf"]), ARM_JOINTS)
    rng = np.random.default_rng(31)
    anchors = deque(maxlen=16)
    output.mkdir(parents=True, exist_ok=False)
    with h5py.File(run / "rollout.hdf5") as data, (output / "transports.jsonl").open("x") as log:
        meta = json.loads(data["metadata"].attrs["episode"])
        if meta["split"] not in ("train", "development") or not data.attrs["complete"]:
            raise ValueError("Expected a complete training or development recording")
        cal = json.loads(data["metadata"].attrs["calibration"])
        capture, control = data["captures"], data["control"]
        times = control["time_s"][:]
        worker = PerceptionSession(
            op["perception_models"], recipe, cal, output / "session", inspection_samples_only=True
        )
        base_camera = None
        identity_lost = False
        next_key = busy_until = 0.0
        try:
            for i, t in enumerate(capture["time_s"][:]):
                required = any(abs(t - s) < 1e-8 for s in inspection)
                due = required or (t + 1e-8 >= next_key and t + 1e-8 >= busy_until)
                if not due and t < inspection[-1]:
                    continue
                sensor = {key: capture[key][i] for key in OBS_KEYS}
                start = time.perf_counter()
                sensor["intrinsics"] = integer_center_intrinsics(
                    sensor["intrinsics"], cal["pixel_center_offset_xy"]
                )
                j = int(np.searchsorted(times, t - 1e-8))
                if j == len(times) or abs(times[j] - t) > 1e-8:
                    raise ValueError("Unsynchronized robot mask")
                joints = dict(
                    zip(meta["robot_joint_names"], control["robot_joint_position"][j], strict=True)
                )
                raw = dict(
                    sensor,
                    **{
                        k: torch.as_tensor(sensor[k], device="cuda")
                        for k in ("depth_m", "valid_depth")
                    },
                )
                removed = robot.occluded_pixels(raw, joints, cal["root_world"], op["camera_bound"])
                sensor["valid_depth"][removed] = False
                gray = cv2.cvtColor(sensor["rgb"], cv2.COLOR_RGB2GRAY)
                ingress = time.perf_counter() - start
                if due:
                    started = time.perf_counter()
                    packet = worker.infer(sensor)
                    if packet["initial_candidates"] and t <= inspection[-1] + 1e-8:
                        base_camera = sensor["camera_world"].copy()
                    anchor = None
                    identity = packet["identity"]
                    if base_camera is not None and not identity["present"]:
                        identity_lost = True
                    if (
                        base_camera is not None
                        and identity["present"]
                        and not identity_lost
                        and not identity["returned_same_id"]
                        and len(packet["objects"]) == 1
                    ):
                        obj = {
                            k: unpack_array(v) if isinstance(v, dict) and "data" in v else v
                            for k, v in packet["objects"][0].items()
                        }
                        _, pos, ang = measured_registration(obj, tolerance)
                        if not obj["lost"] and pos is not None:
                            idx = packet["cue"]["ids"].index(identity["sam3_id"])
                            features = seed_points(
                                sensor, gray, worker.sam.all_masks[idx], tolerance, rng
                            )
                            if features is not None:
                                motion = (
                                    sensor["camera_world"]
                                    @ obj["camera_from_map"]
                                    @ np.linalg.inv(base_camera)
                                )
                                anchor = (features, motion, pos, ang)
                    busy_until = max(t + ingress, busy_until) + time.perf_counter() - started
                    anchors.append((float(t), float(busy_until), anchor))
                    next_key = t + period
                if t < inspection[-1]:
                    continue
                available = [a for a in anchors if a[1] <= t and t - a[0] <= 1.8]
                started = time.perf_counter()
                result = None
                for stamp, arrival, anchor in reversed(available[-2:]):
                    if anchor is None:
                        break
                    features, motion, pos, ang = anchor
                    fit = transport(features, sensor, gray, tolerance, rng)
                    if fit is not None:
                        transform, p, a = fit
                        result = dict(
                            anchor_s=stamp,
                            slow_arrival_s=arrival,
                            absolute=(transform @ motion).tolist(),
                            native_bound_m=pos,
                            native_bound_rad=ang,
                            relative_bound_m=p,
                            relative_bound_rad=a,
                        )
                        break
                print(
                    json.dumps(
                        dict(
                            capture_s=float(t),
                            result=result,
                            fast_ms=1000 * (ingress + time.perf_counter() - started),
                        )
                    ),
                    file=log,
                    flush=True,
                )
        finally:
            worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--operational-recipe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--anchor-period-s", type=float, default=0.4)
    args = parser.parse_args()
    if not np.isfinite(args.anchor_period_s) or args.anchor_period_s <= 0:
        parser.error("Positive anchor period required")
    cv2.setNumThreads(2)
    replay(args.recording, args.operational_recipe, args.output, args.anchor_period_s)
