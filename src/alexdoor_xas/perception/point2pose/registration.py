"""Recover a missing native RGB-D registration hypothesis from current correspondences."""

import numpy as np


def install_prior_supported_recovery(register):
    native = register._RANSAC

    def search(p0, tgt_pcd, w, remaining, init_pose):
        candidate = native(p0, tgt_pcd, w, remaining, init_pose)
        if candidate is not None or init_pose is None or not remaining.all():
            return candidate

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

    register._RANSAC = search
