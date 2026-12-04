"""Current RGB-D correspondences for a previously identified native panel."""

import time
from collections import deque
from copy import copy, deepcopy
from dataclasses import replace

import cv2
import numpy as np

from alexdoor_xas.perception.geometry import deproject, project
from alexdoor_xas.perception.ipc import unpack_array
from alexdoor_xas.perception.point2pose.tracking import (
    measured_registration,
    metric_registration_bound,
)


class FrameTransport:
    def __init__(self):
        self.anchor = self.previous_anchor = self.pending = None
        self.count = 0
        self.recent = deque(maxlen=32)
        self.reason = "waiting_for_native_identity"
        self.view_check = None

    def observe_native(self, sensor, packet, tolerance):
        prior = self.anchor
        self.anchor = self.previous_anchor = None
        ident = packet["identity"]
        if (
            not ident["present"]
            or ident["returned_same_id"]
            or len(packet["objects"]) != 1
            or packet.get("semantic_absent", False)
        ):
            return
        obj = {
            k: unpack_array(v) if isinstance(v, dict) and "data" in v else v
            for k, v in packet["objects"][0].items()
        }
        if obj["lost"] or measured_registration(obj, tolerance)[1] is None:
            return
        cue = packet["cue"]
        if cue["ids"].count(ident["sam3_id"]) != 1:
            return
        mask = (
            np.unpackbits(
                np.frombuffer(cue["masks"][cue["ids"].index(ident["sam3_id"])], np.uint8),
                count=np.prod(cue["shape"]),
            )
            .reshape(cue["shape"])
            .astype(bool)
        )
        if (
            obj["inliers"].shape != obj["measured_correspondences"].shape
            or obj["inliers"].dtype != bool
        ):
            return
        m = obj["inliers"] & obj["measured_correspondences"]
        current = obj["current_points"][m]
        uv, z = project(current, sensor["intrinsics"], np.eye(4))
        h, w = mask.shape
        keep = (
            np.isfinite(uv).all(1)
            & (z > 0)
            & (uv >= 0).all(1)
            & (uv[:, 0] < w - 1)
            & (uv[:, 1] < h - 1)
        )
        ids = np.flatnonzero(keep)
        x, y = np.rint(uv[ids]).astype(int).T
        ids = ids[
            mask[y, x]
            & sensor["valid_depth"][y, x, 0]
            & (abs(sensor["depth_m"][y, x, 0] - z[ids]) <= 2 * tolerance)
        ]
        if len(ids) >= 8:
            # A valid replacement still needs publication time. Its predecessor
            # can supply original pairs for a fresh fit while that work finishes.
            if (
                prior is not None
                and not packet.get("initial_candidates")
                and prior[2:4] == (ident["sam3_id"], obj["object_id"])
            ):
                self.previous_anchor = prior
            self.anchor = (
                sensor,
                cue["available_s"],
                ident["sam3_id"],
                obj["object_id"],
                cv2.cvtColor(sensor["rgb"], cv2.COLOR_RGB2GRAY),
                mask,
                uv[ids].astype(np.float32),
                obj["source_points"][m][ids],
            )

    def packet(self, sensor, now, tolerance):
        self.view_check = None
        if self.anchor is None:
            self.reason = "no_measured_native_pairs"
            return None
        anchor = self.anchor
        if anchor[1] > now and self.previous_anchor is not None:
            anchor = self.previous_anchor
        packet, unresolved = self._fit(anchor, sensor, now, tolerance)
        if (
            packet is None
            and (unresolved is not None or self.reason == "insufficient_bidirectional_depth_tracks")
            and self.previous_anchor is not None
            and anchor is not self.previous_anchor
        ):
            # The latest map sample can be sparse behind the hand. Try the
            # other sample's original pixels against this same fresh RGB-D view.
            packet, _ = self._fit(self.previous_anchor, sensor, now, tolerance)
            if packet is not None and unresolved is not None:
                # A weak image fit can also indicate conflicting motion. Require
                # the independent pose to explain this view's fresh pixels AND depth.
                source, target, uv = unresolved
                pose = packet["objects"][0]["camera_from_map"]
                expected = source @ pose[:3, :3].T + pose[:3, 3]
                projected, z = project(expected, sensor["intrinsics"], np.eye(4))
                agree = (z > 0) & (np.linalg.norm(projected - uv, axis=1) <= 1.5)
                agree &= np.linalg.norm(expected - target, axis=1) <= 2 * tolerance
                self.view_check = dict(tracks=len(agree), agreeing=int(agree.sum()))
                if agree.sum() < 8 or agree.mean() <= 0.5:
                    self.reason = "native_views_disagree"
                    return None
        return packet

    def _fit(self, anchor, sensor, now, tolerance):
        original, ready, sid, oid, gray, mask, pixels, source = anchor
        if ready > now or not 0 < now - float(original["time_s"]) <= 1.8:
            self.reason = "native_anchor_outside_window"
            return None, None
        current_gray = cv2.cvtColor(sensor["rgb"], cv2.COLOR_RGB2GRAY)
        options = dict(winSize=(21, 21), maxLevel=3)
        current, forward, _ = cv2.calcOpticalFlowPyrLK(gray, current_gray, pixels, None, **options)
        reverse, backward, _ = cv2.calcOpticalFlowPyrLK(
            current_gray, gray, current, None, **options
        )
        current = current.reshape(-1, 2)
        x, y = np.rint(current).astype(int).T
        h, w = mask.shape
        valid = (
            (forward.ravel() != 0)
            & (backward.ravel() != 0)
            & (np.linalg.norm(reverse.reshape(-1, 2) - pixels, axis=1) <= 1)
        )
        valid &= (x >= 0) & (y >= 0) & (x < w) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        z = sensor["depth_m"][y, x, 0]
        valid &= sensor["valid_depth"][y, x, 0] & np.isfinite(z) & (z > 0)
        if valid.sum() < 8:
            self.reason = "insufficient_bidirectional_depth_tracks"
            return None, None
        old_uv, uv, source = pixels[valid], current[valid], source[valid]
        target = deproject(z[valid], uv, sensor["intrinsics"], np.eye(4))
        # The fitted homography limits the material search region only. The
        # pose and its bounds use original map coordinates and fresh 3D depth.
        warp, inliers = cv2.findHomography(old_uv, uv, cv2.RANSAC, 1.5)
        if warp is None or inliers.sum() < 8 or inliers.mean() <= 0.5:
            self.reason = "inconsistent_panel_tracks"
            return None, (source, target, uv)
        use = inliers.ravel().astype(bool)
        a, b = source[use], target[use]
        for _ in range(2):
            u, _, v = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
            rot = v.T @ u.T
            if np.linalg.det(rot) < 0:
                v[-1] *= -1
                rot = v.T @ u.T
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rot, b.mean(0) - rot @ a.mean(0)
            # Refit once after rejecting metric outliers. Keep a majority of
            # the original correspondences to prevent a tiny fit on clutter.
            keep = np.linalg.norm(source @ rot.T + pose[:3, 3] - target, axis=1) <= 2 * tolerance
            keep &= use
            if keep.sum() < 8 or keep.mean() <= 0.5:
                self.reason = "inconsistent_metric_tracks"
                return None, None
            a, b = source[keep], target[keep]
        p, r = metric_registration_bound(a, b, pose, tolerance)
        if p is None or r is None:
            self.reason = "unconditioned_metric_tracks"
            return None, None
        roi = cv2.warpPerspective(
            mask.astype(np.uint8), warp, (w, h), flags=cv2.INTER_NEAREST
        ).astype(bool)
        measured = np.ones(len(a), bool)
        packet = dict(
            frame=int(sensor["frame"]),
            capture_s=float(sensor["time_s"]),
            latency_s=0.0,
            material_roi=(sid, roi),
            anchor_s=float(original["time_s"]),
            objects=[
                dict(
                    object_id=oid,
                    lost=False,
                    camera_from_map=pose,
                    source_points=a,
                    current_points=b,
                    inliers=measured,
                    measured_correspondences=measured,
                )
            ],
        )
        return packet, None

    def step(self, sensor, now, tracking, started):
        if self.pending is not None:
            ready, proposal = self.pending
            if ready > now:
                return tracking
            tracking = proposal
            self.pending = None
            self.count += 1
        fit_start = time.perf_counter()
        packet = self.packet(sensor, now, tracking.config["plane_tolerance_m"])
        if packet is None or len(tracking.candidates) != 1:
            return tracking
        # Only swap a complete tracking state after its measured finish time.
        # Inspection maps and read-only geometry are shared across snapshots.
        registration_start = time.perf_counter()
        proposal = copy(tracking)
        proposal.candidates = [copy(c) for c in tracking.candidates]
        proposal.diagnostics = deepcopy(tracking.diagnostics)
        proposal.motion_samples = {k: v.copy() for k, v in tracking.motion_samples.items()}
        proposal.consume(sensor, packet, now)
        local_start = time.perf_counter()
        proposal.constrain_local(sensor, packet)
        ready = now + (time.perf_counter() - started)
        stamp = float(sensor["time_s"])
        proposal.publish_normal_support(stamp, ready)
        for c in proposal.candidates:
            if c.support is not None and c.support.acquired_s == stamp:
                c.support = replace(c.support, available_s=ready)
        proposal.diagnostics.update(available_s=ready, latency_s=ready - stamp)
        self.recent.append(
            dict(
                capture_s=stamp,
                available_s=ready,
                anchor_s=packet["anchor_s"],
                view_check=self.view_check,
                ingress_ms=1000 * (fit_start - started),
                pairs_ms=1000 * (registration_start - fit_start),
                registration_ms=1000 * (local_start - registration_start),
                local_ms=1000 * (ready - now - (local_start - started)),
            )
        )
        self.pending = ready, proposal
        self.reason = proposal.candidates[0].local_constraint_reason or "measured"
        return tracking
