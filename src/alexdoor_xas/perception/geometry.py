"""Metric RGB-D surface and rigid-motion fits; no simulator or asset dependencies."""

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree


def metric_registration_bound(source, current, transform, depth_error_m):
    """Conditioned residual/depth envelope, not the dimensionless TAPIR uncertainty.

    This is a diagnostic correspondence bound; hardware sensor/calibration errors
    remain separate and unmeasured unless the caller supplies them explicitly.
    """
    if len(source) < 5 or source.shape != current.shape:
        return None, None
    relative = source - source.mean(0)
    singular = np.linalg.svd(relative, compute_uv=False)
    # A planar distributed cloud observes rotation; a line does not.
    lever = float(singular[1] / np.sqrt(len(source)))
    if lever <= 2 * depth_error_m:
        return None, None
    residual = np.linalg.norm(source @ transform[:3, :3].T + transform[:3, 3] - current, axis=1)
    # The initial-map depth belongs to local_geometry in the composite budget.
    # Include only this acquisition's depth and registration residual here.
    error = float(residual.max() + depth_error_m)
    return error, float(2 * np.arcsin(min(1.0, error / (2 * lever))))


def pixel_center_offset(config, calibration=None):
    """Resolve the declared source sampling convention; never infer it from a fit."""
    configured = config.get("camera_pixel_center_offset_xy")
    recorded = (calibration or {}).get("pixel_center_offset_xy")
    values = [np.asarray(v, float) for v in (configured, recorded) if v is not None]
    if any(v.shape != (2,) or not np.isfinite(v).all() for v in values):
        raise ValueError("invalid_pixel_center_offset")
    if len(values) == 2 and not np.array_equal(values[0], values[1]):
        raise ValueError("pixel_center_offset_mismatch")
    return values[0].copy() if values else np.zeros(2)


def integer_center_intrinsics(intrinsics, sample_offset_xy):
    """Convert source K once for integer-index geometry, retaining the raw SDK K."""
    matrix, offset = np.asarray(intrinsics, float), np.asarray(sample_offset_xy, float)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix[2], [0, 0, 1])
        or matrix[0, 0] <= 0
        or matrix[1, 1] <= 0
        or offset.shape != (2,)
        or not np.isfinite(offset).all()
    ):
        raise ValueError("invalid_camera_intrinsics")
    result = matrix.copy()
    # K^-1 [u+offset_x, v+offset_y, 1] equals K_integer^-1 [u, v, 1].
    result[:2, 2] -= offset
    return result


def deproject(depth, pixels, intrinsics, camera):
    """Optical-axis depth in ROS optical coordinates, transformed into calibrated world."""
    pixels = np.asarray(pixels, dtype=float)
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(intrinsics).T
    return (rays * np.asarray(depth)[:, None]) @ camera[:3, :3].T + camera[:3, 3]


def project(points, intrinsics, camera):
    optical = (points - camera[:3, 3]) @ camera[:3, :3]
    image = optical @ intrinsics.T
    return image[:, :2] / image[:, 2, None], optical[:, 2]


def voxel_points(points, size, limit=40000):
    _, indices = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)
    indices = np.sort(indices)
    if len(indices) > limit:
        indices = indices[np.linspace(0, len(indices) - 1, limit, dtype=int)]
    return points[indices]


def normal_frame(normal):
    x = np.asarray(normal).copy()
    x[2] = 0
    if np.linalg.norm(x) < 1e-8:
        raise ValueError("Horizontal panel required for a vertical revolute axis")
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, 1.0])
    return np.column_stack((x, np.cross(z, x), z))


def plane_fit(points, tolerance, minimum, rng):
    """RANSAC followed by a robust SVD; retain the measured support and residual."""
    if len(points) < minimum:
        return None
    triples = points[rng.integers(len(points), size=(64, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-9
    if not keep.any():
        return None
    normals = normals[keep] / lengths[keep, None]
    offsets = np.sum(normals * triples[keep, 0], axis=1)
    distances = np.abs(sum(points[:, i, None] * normals[:, i] for i in range(3)) - offsets)
    index = (distances <= tolerance).sum(0).argmax()
    support = distances[:, index] <= tolerance
    if support.sum() < minimum:
        return None
    for _ in range(2):
        center = points[support].mean(0)
        _, _, vt = np.linalg.svd(points[support] - center, full_matrices=False)
        normal = vt[-1]
        residual = np.abs((points - center) @ normal)
        support = residual <= tolerance
        if support.sum() < minimum:
            return None
    return normal, float(center @ normal), support, float(np.quantile(residual[support], 0.95))


@dataclass
class SurfaceObservation:
    frame: int
    acquired_s: float
    available_s: float
    mask_index: int
    shape: tuple
    support_mask: bytes
    intrinsics: np.ndarray
    camera_world: np.ndarray
    boundary_points: np.ndarray
    edge_status: dict
    semantic_id: int | None = None

    def mask(self):
        return (
            np.unpackbits(np.frombuffer(self.support_mask, np.uint8), count=np.prod(self.shape))
            .reshape(self.shape)
            .astype(bool)
        )


@dataclass
class Surface:
    points: np.ndarray
    normal: np.ndarray
    offset: float
    residual_m: float
    support_fraction: float
    views: set = field(default_factory=set)
    edges: dict = field(default_factory=dict)
    edge_points: dict = field(default_factory=dict)
    extent_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    surface_id: str = ""
    ownership: str = "unresolved"
    observations: tuple[SurfaceObservation, ...] = ()

    @property
    def basis(self):
        return (
            normal_frame(self.normal) if abs(self.normal[2]) < 0.3 else contact_frame(self.normal)
        )

    @property
    def bounds(self):
        local = self.points @ self.basis
        bounds = np.quantile(local, [0.002, 0.998], axis=0)
        if len(self.extent_points):
            dense_bounds = np.quantile(self.extent_points @ self.basis, [0.002, 0.998], axis=0)
            bounds[0] = np.minimum(bounds[0], dense_bounds[0])
            bounds[1] = np.maximum(bounds[1], dense_bounds[1])
        for axis, name in ((1, "width"), (2, "height")):
            for side in (0, 1):
                key = f"{name}_{side}"
                if key in self.edge_points:
                    coordinate = np.median(self.edge_points[key] @ self.basis[:, axis])
                    # A boundary of a partial view cannot trim material measured
                    # beyond it in another view (e.g. an internal recess edge).
                    bounds[side, axis] = (min if side == 0 else max)(bounds[side, axis], coordinate)
        return bounds

    @property
    def center(self):
        return self.bounds.mean(0) @ self.basis.T


# Same 4-neighbor footprint and zero image border as scipy.ndimage.
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def open_material_mask(mask, iterations=1):
    return cv2.morphologyEx(
        mask.astype(np.uint8),
        cv2.MORPH_OPEN,
        CROSS,
        iterations=iterations,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def extent_edges(
    points,
    normal,
    mask,
    sensor,
    tolerance,
    *,
    return_points=False,
    return_support=False,
    foreground_reference=None,
):
    """Keep measured RGB-D silhouette lines independently of interior point sampling.

    The SAM mask can include a frame: plane membership and a measured depth
    discontinuity establish the silhouette. Image clipping never establishes an edge.
    """
    basis = normal_frame(normal)
    depth = np.asarray(sensor["depth_m"]).squeeze(-1)
    valid = np.asarray(sensor["valid_depth"]).squeeze(-1)
    h, w = depth.shape
    v, u = np.nonzero(mask & valid & np.isfinite(depth) & (depth > 0))
    if not len(u):
        return ({}, {}, np.empty((0, 3))) if return_support else ({}, {}) if return_points else {}
    cloud = deproject(depth[v, u], np.c_[u, v], sensor["intrinsics"], sensor["camera_world"])
    offset = np.median(points @ normal)
    view_side = np.sign(offset - sensor["camera_world"][:3, 3] @ normal)
    reference = None if foreground_reference is None else foreground_reference @ basis
    on_plane = abs(cloud @ normal - offset) <= tolerance
    support = np.zeros((h, w), bool)
    support[v[on_plane], u[on_plane]] = True
    # A floor/frame can intersect the fitted plane in a thin line. It is not
    # two-dimensional leaf support, even when its pixels fall inside a SAM mask.
    support = open_material_mask(support, iterations=2)
    boundary = support & ~cv2.erode(support, CROSS, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    v, u = np.nonzero(boundary)
    cloud = deproject(depth[v, u], np.c_[u, v], sensor["intrinsics"], sensor["camera_world"])
    local = cloud @ basis
    dense_extents = []
    for axis in (1, 2):
        for side in (0, 1):
            extreme = (min if side == 0 else max)(local[:, axis]) if len(local) else 0.0
            take = np.flatnonzero(abs(local[:, axis] - extreme) < 3 * tolerance)
            if len(take) > 512:
                take = take[np.linspace(0, len(take) - 1, 512, dtype=int)]
            dense_extents.append(cloud[take])
    extent_points = np.concatenate(dense_extents)
    edges, edge_points = {}, {}
    for axis, name in ((1, "width"), (2, "height")):
        for side, sign in ((0, -1), (1, 1)):
            outside, optical = project(
                cloud + sign * 0.025 * basis[:, axis],
                sensor["intrinsics"],
                sensor["camera_world"],
            )
            outside = np.rint(outside).astype(int)
            inside = (optical > 0) & (u >= 4) & (v >= 4) & (u < w - 4) & (v < h - 4)
            inside &= (outside >= 4).all(1) & (outside[:, 0] < w - 4) & (outside[:, 1] < h - 4)
            indices = np.flatnonzero(inside)
            uu, vv = outside[inside].T
            good = valid[vv, uu] & np.isfinite(depth[vv, uu]) & (depth[vv, uu] > 0)
            indices, uu, vv = indices[good], uu[good], vv[good]
            beyond = deproject(
                depth[vv, uu], np.c_[uu, vv], sensor["intrinsics"], sensor["camera_world"]
            )
            distance = beyond @ normal - offset
            discontinuity = abs(distance) > 2 * tolerance
            if reference is not None:
                # Foreground can border a material edge (e.g. a door frame).
                # If the seed extends beyond the line, it is an interior occlusion.
                outer = (min if side == 0 else max)(reference[:, axis])
                near_reference_edge = sign * (outer - local[indices, axis]) <= 3 * tolerance
                discontinuity &= (view_side * distance > 0) | near_reference_edge
            indices = indices[discontinuity]
            # Horizontal/vertical metric edge lines must span observable support.
            # Search the outermost supported line, rather than an area-weighted quantile.
            coordinates = local[indices, axis]
            bins = np.floor(coordinates / (2 * tolerance)).astype(int)
            other = 2 if axis == 1 else 1
            extreme = (min if side == 0 else max)(local[:, axis]) if len(local) else 0.0
            for cell in sorted(set(bins), reverse=side == 1):
                chosen = indices[abs(coordinates - (cell + 0.5) * 2 * tolerance) <= 2 * tolerance]
                if len(chosen) < 10 or np.ptp(local[chosen, other]) < 0.2:
                    continue
                center = np.median(local[chosen, axis])
                if abs(center - extreme) > 3 * tolerance:
                    continue
                chosen = chosen[abs(local[chosen, axis] - center) <= tolerance]
                if len(chosen) >= 10 and np.ptp(local[chosen, other]) >= 0.2:
                    key = f"{name}_{side}"
                    edges[key] = float(np.median(local[chosen, axis]))
                    edge_points[key] = cloud[chosen]
                    break
    return (
        (edges, edge_points, extent_points)
        if return_support
        else (edges, edge_points)
        if return_points
        else edges
    )


def contact_frame(normal):
    x = np.asarray(normal) / np.linalg.norm(normal)
    up = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    z = up - (up @ x) * x
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


def surfaces(cue, sensor, config, *, dominant_only=False):
    """Measured mask/depth components; optional first-plane local query only.

    Dominant-only queries keep the largest connected measured part of the first
    robust plane. They preserve invalid depth/holes and do not assert ownership.
    """
    from scipy.ndimage import binary_erosion, binary_fill_holes, binary_opening, label

    h, w = cue["shape"]
    depth = np.asarray(sensor["depth_m"]).reshape(h, w)
    valid = np.asarray(sensor["valid_depth"]).reshape(h, w)
    rng = np.random.default_rng(int(sensor["frame"]))
    result = []
    for mask_index, packed in enumerate(cue["masks"]):
        mask = (
            np.unpackbits(np.frombuffer(packed, np.uint8), count=h * w).reshape(h, w).astype(bool)
        )
        interior = binary_erosion(mask, iterations=1)
        v, u = np.nonzero(interior & valid & np.isfinite(depth) & (depth > 0))
        if len(u) < config["min_points"]:
            continue
        cloud = deproject(depth[v, u], np.c_[u, v], sensor["intrinsics"], sensor["camera_world"])
        # SAM membership seeds a surface; enclosed omissions can still contain
        # measured material. Only valid metric plane inliers restore support,
        # so real apertures, missing depth and the outer silhouette stay unknown.
        vv, uu = np.nonzero(binary_fill_holes(mask) & valid & np.isfinite(depth) & (depth > 0))
        dense = deproject(
            depth[vv, uu], np.c_[uu, vv], sensor["intrinsics"], sensor["camera_world"]
        )
        remaining = cloud
        while len(remaining) >= config["min_points"]:
            # Re-sample measured residuals after each fit. Narrow connectors can
            # have ample dense support but vanish from the initial global sample.
            take = np.linspace(
                0, len(remaining) - 1, min(len(remaining), config["max_points"]), dtype=int
            )
            sampled = remaining[take]
            fitted = plane_fit(sampled, config["plane_tolerance_m"], config["min_points"], rng)
            if fitted is None:
                break
            normal, offset, support, residual = fitted
            points = sampled[support]
            if normal @ (points.mean(0) - sensor["camera_world"][:3, 3]) < 0:
                normal, offset = -normal, -offset
            member = abs(dense @ normal - offset) <= config["plane_tolerance_m"]
            raster = np.zeros((h, w), bool)
            raster[vv[member], uu[member]] = True
            raster = binary_opening(raster, iterations=1)
            components, count = label(raster)
            chosen_components = (
                [int(np.argmax(np.bincount(components.ravel())[1:])) + 1]
                if dominant_only and count
                else range(1, count + 1)
            )
            for component in chosen_components:
                part = components == component
                pv, pu = np.nonzero(part)
                if len(pu) < config["min_points"]:
                    continue
                # Split disconnected coplanar support before reducing the interior.
                dense_part = deproject(
                    depth[pv, pu], np.c_[pu, pv], sensor["intrinsics"], sensor["camera_world"]
                )
                take = np.linspace(0, len(pu) - 1, min(len(pu), config["max_points"]), dtype=int)
                part_points = dense_part[take]
                edges, edge_points, extent_points = (
                    extent_edges(
                        part_points,
                        normal,
                        part,
                        sensor,
                        config["plane_tolerance_m"],
                        return_support=True,
                    )
                    if abs(normal[2]) < 0.3
                    else ({}, {}, np.empty((0, 3)))
                )
                boundary = part & ~binary_erosion(part)
                bv, bu = np.nonzero(boundary)
                border = deproject(
                    depth[bv, bu], np.c_[bu, bv], sensor["intrinsics"], sensor["camera_world"]
                )
                status = {}
                if abs(normal[2]) < 0.3:
                    local = border @ normal_frame(normal)
                    for axis, name in ((1, "width"), (2, "height")):
                        for side in (0, 1):
                            key = f"{name}_{side}"
                            extreme = (min if side == 0 else max)(local[:, axis])
                            chosen = (
                                abs(local[:, axis] - extreme) <= 3 * config["plane_tolerance_m"]
                            )
                            clipped = (
                                (bu[chosen] <= 2)
                                | (bu[chosen] >= w - 3)
                                | (bv[chosen] <= 2)
                                | (bv[chosen] >= h - 3)
                            ).any()
                            status[key] = (
                                "observed"
                                if key in edges
                                else "clipped"
                                if clipped
                                else "unobserved"
                            )
                observation = SurfaceObservation(
                    int(sensor["frame"]),
                    float(sensor["time_s"]),
                    float(cue.get("available_s", float(sensor["time_s"]) + cue["latency_s"])),
                    mask_index,
                    (h, w),
                    np.packbits(part).tobytes(),
                    np.array(sensor["intrinsics"], copy=True),
                    np.array(sensor["camera_world"], copy=True),
                    voxel_points(border, config["voxel_m"], 4096),
                    status,
                )
                observation.semantic_id = cue.get("ids", [None] * len(cue["masks"]))[mask_index]
                result.append(
                    Surface(
                        part_points,
                        normal.copy(),
                        offset,
                        residual,
                        1.0,
                        edges=edges,
                        edge_points=edge_points,
                        extent_points=extent_points,
                        observations=(observation,),
                    )
                )
            if dominant_only:
                break
            remaining = remaining[abs(remaining @ normal - offset) > config["plane_tolerance_m"]]
    return result


def similar_surface(a, b, config):
    cosine = float(a.normal @ b.normal)
    if cosine < np.cos(np.deg2rad(config["association_angle_deg"])):
        return False
    if abs(b.points.mean(0) @ a.normal - a.offset) > config["association_distance_m"]:
        return False
    aa, bb = a.bounds[:, 1:], np.quantile(b.points @ a.basis, [0.002, 0.998], axis=0)[:, 1:]
    lo, hi = np.maximum(aa[0], bb[0]), np.minimum(aa[1], bb[1])
    overlap = np.maximum(0, hi - lo)
    if np.prod(overlap) <= 0.1 * min(np.prod(aa[1] - aa[0]), np.prod(bb[1] - bb[0])):
        return False
    # Association requires registered depth overlap.
    local = b.points @ a.basis
    common = ((local[:, 1:] >= lo) & (local[:, 1:] <= hi)).all(1)
    if common.sum() < config["min_points"]:
        return False
    distance, index = cKDTree(a.points).query(b.points[common])
    normal_distance = abs((a.points[index] - b.points[common]) @ a.normal)
    return bool(
        np.mean(
            (distance <= config["association_distance_m"])
            & (normal_distance <= 2 * config["plane_tolerance_m"])
        )
        >= 0.6
    )


def fuse_surface(a, b, config, view):
    points = voxel_points(np.r_[a.points, b.points], config["voxel_m"])
    if len(a.points) + len(b.points):
        normal = a.normal * len(a.points) + b.normal * len(b.points)
        normal /= np.linalg.norm(normal)
    basis = normal_frame(normal) if abs(normal[2]) < 0.3 else contact_frame(normal)
    edge_points = dict(a.edge_points)
    for key, observed in b.edge_points.items():
        axis = 1 if key.startswith("width") else 2
        old = edge_points.get(key)
        if (
            old is None
            or (np.median(observed @ basis[:, axis]) - np.median(old @ basis[:, axis]))
            * (-1 if key.endswith("_0") else 1)
            > 0
        ):
            edge_points[key] = observed
    measured = np.r_[points, a.extent_points, b.extent_points] @ basis
    extremes = np.quantile(measured, [0.002, 0.998], axis=0)
    edge_points = {
        key: value
        for key, value in edge_points.items()
        if (
            np.median(value @ basis[:, 1 if key.startswith("width") else 2])
            - extremes[int(key[-1]), 1 if key.startswith("width") else 2]
        )
        * (1 if key.endswith("_0") else -1)
        <= 3 * config["plane_tolerance_m"]
    }
    edges = {
        key: float(np.median(value @ basis[:, 1 if key.startswith("width") else 2]))
        for key, value in edge_points.items()
    }
    return Surface(
        points,
        normal,
        float(np.median(points @ normal)),
        max(a.residual_m, b.residual_m),
        min(a.support_fraction, b.support_fraction),
        a.views | {view},
        edges,
        edge_points,
        voxel_points(np.r_[a.extent_points, b.extent_points], config["voxel_m"]),
        a.surface_id,
        a.ownership,
        a.observations + b.observations,
    )
