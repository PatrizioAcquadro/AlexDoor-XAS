"""Retry missing or rejected panel poses using current RGB-D correspondences."""

from functools import wraps

import numpy as np


def install_prior_supported_recovery(register, *, jump_guard=None):
    native = register._RANSAC

    def nearby_cluster(p0, tgt_pcd, w, remaining, init_pose):
        if init_pose is None or not remaining.all():
            return None

        # p0 is the map projected by the previous pose. Use its residual only to
        # select measurements for a fresh fit with the standard native solver.
        near = np.linalg.norm(p0 - tgt_pcd, axis=1) <= register._inlier_thres
        if near.sum() < max(register._min_inliers, register._sample_size) or near.all():
            return None
        rng_state = np.random.get_state()
        try:
            candidate = native(p0, tgt_pcd, w, near, init_pose)
        finally:
            np.random.set_state(rng_state)
        if candidate is not None:
            remaining[candidate["inliers"]] = False
            candidate["prior_supported_recovery"] = True
            print("prior_supported_registration_cluster", candidate["ninliers"], flush=True)
        return candidate

    def search(p0, tgt_pcd, w, remaining, init_pose):
        candidate = native(p0, tgt_pcd, w, remaining, init_pose)
        if candidate is not None:
            return candidate
        return nearby_cluster(p0, tgt_pcd, w, remaining, init_pose)

    register._RANSAC = search
    if jump_guard is None:
        return
    solve = register.register

    @wraps(solve)
    def solve_frame(*args, **kwargs):
        previous_selection = register._last_selected_T
        pose, stats = solve(*args, **kwargs)
        previous = kwargs.get("prev_T")
        if kwargs.get("mode") != "f2m" or previous is None or not stats.get("clusters"):
            return pose, stats
        _, rejected, _ = jump_guard(
            T_candidate=pose, T_prev=previous, stats=stats, obj=kwargs["obj"]
        )
        if not rejected:
            return pose, stats

        # A bad cluster can win even with good measurements available. Rerun
        # the native fit with one local hypothesis and the full input table so
        # the frontend still checks support, residuals and jumps on every pair.
        register._last_selected_T = previous_selection
        register._RANSAC = nearby_cluster
        try:
            return solve(*args, **kwargs)
        finally:
            register._RANSAC = search

    register.register = solve_frame
