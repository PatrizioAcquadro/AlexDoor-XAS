"""Point2Pose seed and renewal adapters for measured RGB-D."""

import numpy as np


def install_corner_fallback(sampler, *, depth_interval_m, min_inliers):
    """Seed weak imagery and propose fresh corners through ordinary renewal."""
    native_sample = sampler.sample
    corner_seeded = set()

    def sample(context, obj_id):
        frame = context.frame
        points = native_sample(context, obj_id)
        initial = frame.id == 0
        if initial:
            corner_seeded.discard(obj_id)
        if (initial and len(points)) or (
            not initial and (obj_id not in corner_seeded or len(points) >= min_inliers)
        ):
            return points

        import cv2

        depth = sampler._frame_depth_meters(frame)
        if depth is None:
            if initial:
                raise ValueError("missing_initial_track_depth")
            return points
        near, far = depth_interval_m
        valid = np.isfinite(depth) & (depth >= near) & (depth <= far)
        mask = (frame.mask[obj_id, 0] > 0).cpu().numpy() & valid
        # A corner's image and depth neighborhoods must both lie on the observed face.
        radius = max(2, sampler.boundary_margin, sampler.sample_depth_edge_window)
        core = cv2.erode(
            mask.astype(np.uint8),
            np.ones((2 * radius + 1, 2 * radius + 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        depth_radius = sampler.sample_depth_edge_window
        depth_span = sampler.sample_depth_edge_thres
        if depth_radius > 0 and depth_span > 0:
            # Exclude depth edges before corner ranking so they cannot spend the seed budget.
            kernel = np.ones((2 * depth_radius + 1, 2 * depth_radius + 1), np.uint8)
            measured = np.where(valid, depth, 0)
            span = cv2.dilate(measured, kernel) - cv2.erode(measured, kernel)
            core &= span <= depth_span
        separation = max(1, sampler.min_separation_px)
        remaining = sampler.num_points - len(points)
        if remaining <= 0:
            return points
        if not initial:
            existing = sampler._collect_existing_points_local(context, obj_id, core, False, 0, 0)
            for x, y in np.rint(np.vstack((existing, points))).astype(np.int32):
                cv2.circle(core, (x, y), int(np.ceil(separation)), 0, -1)
        corners = cv2.goodFeaturesToTrack(
            cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY),
            maxCorners=remaining,
            qualityLevel=0.01,
            minDistance=separation,
            mask=core,
        )
        if corners is None:
            if initial:
                raise ValueError("no_textured_initial_track_support")
            return points
        corners = np.rint(corners[:, 0]).astype(np.int32)
        if initial:
            if len(corners) < min_inliers:
                raise ValueError("insufficient_measured_initial_track_support")
            corner_seeded.add(obj_id)
        stage = "initial" if initial else "renewal"
        print(
            f"Point2Pose {stage} corner fallback proposed {len(corners)} tracks for object {obj_id}"
        )
        return np.vstack((points, corners)) if len(points) else corners

    sampler.sample = sample


def install_reference_depth_edge_filter(sampler, is_initialized):
    """Filter selected renewal points, preserving the original seed and order.

    The balanced sampler bypasses its inherited depth-discontinuity gate. Apply
    only that gate, before bounded admission; do not refill, re-rank, change the
    mask, or activate the other inherited candidate filters.
    """
    if not sampler.sample_filter_enable or not sampler.sample_reject_depth_edge:
        raise ValueError("reference_depth_edge_filter_requires_enabled_native_config")
    native_sample = sampler.sample

    def sample(context, obj_id):
        points = native_sample(context, obj_id)
        if not is_initialized() or not len(points):
            return points
        depth = sampler._frame_depth_meters(context.frame)
        if depth is None:
            raise ValueError("reference_depth_edge_filter_requires_measured_depth")
        keep = sampler._depth_edge_keep_mask(
            depth_m=depth,
            pts_global=points,
            patch_radius=sampler.sample_depth_edge_window,
            max_span_m=sampler.sample_depth_edge_thres,
        )
        sampler.reference_depth_edge_filter_event = dict(
            native_index=context.frame.id,
            object_id=obj_id,
            selected_points=points.copy(),
            keep=keep.copy(),
            radius_px=sampler.sample_depth_edge_window,
            max_span_m=sampler.sample_depth_edge_thres,
        )
        return points[keep]

    sampler.sample = sample
