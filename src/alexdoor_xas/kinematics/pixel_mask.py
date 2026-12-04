"""Evaluate the full calibrated robot occlusion boxes per camera pixel on CUDA."""

import numpy as np
import torch
import warp as wp


@wp.kernel(
    enable_backward=False,
    module="unique",
    module_options={"enable_backward": False, "fuse_fp": False},
)
def _contained(
    depth: wp.array2d(dtype=wp.float64),
    valid: wp.array2d(dtype=wp.bool),
    inverse_k: wp.mat33d,
    camera_rotation: wp.mat33d,
    camera_origin: wp.vec3d,
    rotations: wp.array(dtype=wp.mat33d),
    origins: wp.array(dtype=wp.vec3d),
    lower: wp.array(dtype=wp.vec3d),
    upper: wp.array(dtype=wp.vec3d),
    position_error: wp.float64,
    rotation_chord: wp.float64,
    result: wp.array2d(dtype=wp.bool),
):
    v, u = wp.tid()
    z = depth[v, u]
    result[v, u] = False
    if valid[v, u] and wp.isfinite(z) and z > wp.float64(0):
        ray = inverse_k @ wp.vec3d(wp.float64(u), wp.float64(v), wp.float64(1))
        point = camera_rotation @ (z * ray) + camera_origin
        e = position_error + rotation_chord * wp.length(point - camera_origin)
        for j in range(origins.shape[0]):
            local = wp.transpose(rotations[j]) @ (point - origins[j])
            if (
                local[0] >= lower[j][0] - e
                and local[0] <= upper[j][0] + e
                and local[1] >= lower[j][1] - e
                and local[1] <= upper[j][1] + e
                and local[2] >= lower[j][2] - e
                and local[2] <= upper[j][2] + e
            ):
                result[v, u] = True
                break


def cuda_pixel_mask(depth, valid, sensor, occluders, matrices, bounds):
    wp.init()
    camera = np.asarray(sensor["camera_world"])
    poses = np.asarray([matrices[name] for name, _, _ in occluders])
    boxes = np.asarray([(lo, hi) for _, lo, hi in occluders])
    result = torch.empty(depth.shape, dtype=torch.bool, device=depth.device)

    def upload(values, dtype):
        tensor = torch.as_tensor(
            np.ascontiguousarray(values), dtype=torch.float64, device=depth.device
        )
        return wp.from_torch(tensor, dtype=dtype)

    if depth.numel() and len(poses):
        wp.launch(
            _contained,
            dim=tuple(depth.shape),
            inputs=[
                wp.from_torch(depth.double()),
                wp.from_torch(valid),
                wp.mat33d(np.linalg.inv(sensor["intrinsics"])),
                wp.mat33d(camera[:3, :3]),
                wp.vec3d(camera[:3, 3]),
                upload(poses[:, :3, :3], wp.mat33d),
                upload(poses[:, :3, 3], wp.vec3d),
                upload(boxes[:, 0], wp.vec3d),
                upload(boxes[:, 1], wp.vec3d),
                bounds[0],
                2 * np.sin(min(bounds[1], np.pi) / 2),
            ],
            outputs=[wp.from_torch(result)],
            stream=wp.stream_from_torch(depth.device),
        )
    else:
        result.zero_()
    return result.cpu().numpy()
