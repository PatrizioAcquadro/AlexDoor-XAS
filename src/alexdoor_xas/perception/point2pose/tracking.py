"""Point2Pose adapter: independent rigid candidates and panel-fixed material zones."""

import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from alexdoor_xas.action.frames import ObjectFrame
from alexdoor_xas.perception.admission import rotational_travel
from alexdoor_xas.perception.contact_geometry import observed_front_extent, rank_away_from_relief
from alexdoor_xas.perception.contracts import (
    MAX_DYNAMIC_AGE_S,
    TIME_ROUNDOFF_S,
    AxisRotationBounds,
    FieldSupport,
    LocalContactSelection,
    LocalMaterialState,
    LocalPatchState,
    NormalAlignmentEvidence,
    validate_local_transition,
)
from alexdoor_xas.perception.geometry import (
    contact_frame,
    deproject,
    metric_registration_bound,
    project,
    similar_surface,
    surfaces,
)
from alexdoor_xas.perception.ipc import unpack_array
from alexdoor_xas.perception.local_surface import (
    SurfacePose,
    constrained_surface_pose,
    intersect_normal_cones,
    measured_material_surface,
    measured_planar_core_mask,
    observed_basis,
)
from alexdoor_xas.perception.material_zone import (
    BoundSource,
    ContactBudget,
    contact_depth_supported,
    normal_uncertainty_terms,
    object_frame,
    pose_matrix,
    query_slip,
    transported_zone,
)
from alexdoor_xas.perception.observed_articulation import (
    MotionObservation,
    StaticReference,
    current_angle,
    fit_motion_axis,
)
from alexdoor_xas.perception.point2pose.seed import candidate_references, verify_candidate
from alexdoor_xas.perception.scan import (
    footprint_support,
    object_members,
    observed_material_surface,
    registered_support,
    static_material_witnesses,
    supported_material_zone,
    surface_support,
)


@dataclass(frozen=True)
class LocalSurfaceCertificate:
    """One measured constraint with its actual camera, support and reference."""

    constraint: SurfacePose
    camera_world: np.ndarray
    support: FieldSupport
    initial_world: np.ndarray
    map_from_object: np.ndarray
    object_from_zone: np.ndarray
    sam3_id: int | None
    selection: LocalContactSelection | None


@dataclass
class PanelCandidate:
    candidate_id: str
    surface: object
    initial_world: np.ndarray
    map_from_object: np.ndarray
    object_from_zone: np.ndarray
    geometry: FieldSupport
    pose: np.ndarray | None = None
    support: FieldSupport | None = None
    ownership: str = "ambiguous_leaf_candidate"
    registration_position_m: float | None = None
    registration_rotation_rad: float | None = None
    state: str = "initializing"
    registration_origin_map: np.ndarray | None = None
    camera_world: np.ndarray | None = None
    static_reference: StaticReference | None = None
    sam3_id: int | None = None
    p2p_object_id: int | None = None
    material_recovery_unverified: bool = False
    static_material_witnesses: tuple = ()
    local_constraint: SurfacePose | None = None
    local_constraint_reason: str = "local_surface_not_processed"
    local_certificate: LocalSurfaceCertificate | None = None
    current_alternative: LocalSurfaceCertificate | None = None
    local_surface: object | None = None
    material_cover: object | None = None
    normal_observations: tuple[tuple[tuple[float, float, float], float, FieldSupport], ...] = ()


def measured_registration(obj, depth_error_m):
    """The integration's measured inlier support, shared with offline diagnosis."""
    source, current = obj["source_points"], obj["current_points"]
    inliers = obj["inliers"]
    measured = obj.get("measured_correspondences", np.zeros(len(source), bool))
    if inliers.dtype == bool and len(inliers) == len(source):
        source, current, measured = source[inliers], current[inliers], measured[inliers]
    source, current = source[measured], current[measured]
    p, a = metric_registration_bound(source, current, obj["camera_from_map"], depth_error_m)
    return source, p, a


class PanelTracking:
    def __init__(
        self,
        engine,
        config,
        *,
        calibration=None,
        tool_fk=None,
        distal_faces=None,
        calibration_bound=None,
        relative_speed_bound=None,
        rank_contact_points=None,
    ):
        self.engine, self.config = engine, config
        constraint = config.get("local_surface_constraint")
        if constraint is not None and (
            not isinstance(constraint, dict)
            or constraint.keys() - {"refine_direct_seed"}
            != {"point_error_m", "normal_model_bound_rad"}
            or not isinstance(constraint.get("refine_direct_seed", False), bool)
            or not np.isfinite(
                [constraint["point_error_m"], constraint["normal_model_bound_rad"]]
            ).all()
            or constraint["point_error_m"] <= 0
            or constraint["normal_model_bound_rad"] < 0
        ):
            raise ValueError("invalid_local_surface_constraint_recipe")
        if (
            config.get("reference_selection")
            in ("largest_conditioned_surface", "best_conditioned_surface")
            and constraint is None
        ):
            raise ValueError("conditioned_reference_requires_local_surface_recipe")
        self.calibration, self.tool_fk, self.distal_faces = calibration, tool_fk, distal_faces
        self.calibration_bound = calibration_bound
        self.relative_speed_bound = relative_speed_bound
        self.rank_contact_points = rank_contact_points
        self.generation = -1
        self.reset()

    def reset(self, generation=None):
        self.generation = self.generation + 1 if generation is None else generation
        self.candidates, self.selection = [], None
        self.last_submitted = self.last_result = None
        self.selection_counter = 0
        self.initialization_options = []
        self.motion_samples = {}
        self.diagnostics = dict(
            state="acquiring_automatic_candidates", loaded_contact_admitted=False
        )
        self.engine.reset()

    def eligible_surfaces(self, candidates, sensor, whole_leaf_mask=None):
        """Measured seed alternatives, without starting P2P or resolving ownership."""
        self.diagnostics["seed_state"] = "insufficient_geometry"
        self.diagnostics["initialization_rejections"] = []
        self.initialization_options = []
        conditioned = self.config.get("reference_selection") in (
            "largest_conditioned_surface",
            "best_conditioned_surface",
        )
        # Conditioned selectors measure plane/edge uncertainty below. Fixed
        # dimensions are only the legacy initialization proxy, not contact limits.
        roots = [
            s
            for s in candidates
            if abs(s.normal[2]) < 0.3
            and (
                conditioned
                or (
                    np.ptp(s.points @ s.basis, axis=0)[1] > 0.2
                    and np.ptp(s.points @ s.basis, axis=0)[2] > 0.3
                )
            )
        ]
        identifiers = {id(s): f"candidate-{i}" for i, s in enumerate(roots)}
        eligible = []
        for surface in roots:
            observation = surface.observations[0]
            if observation.frame != int(sensor["frame"]) or observation.acquired_s != float(
                sensor["time_s"]
            ):
                raise ValueError("unsynchronized_candidate_initialization")
            try:
                references = candidate_references(
                    observation.mask(),
                    sensor["depth_m"],
                    sensor["valid_depth"],
                    sensor["intrinsics"],
                    self.config["plane_tolerance_m"],
                )
                if whole_leaf_mask is not None:
                    verify_candidate(observation.mask(), whole_leaf_mask, references)
                if conditioned:
                    observed_basis(
                        surface, self.config["local_surface_constraint"]["point_error_m"]
                    )
            except ValueError as error:
                self.diagnostics.setdefault("initialization_rejections", []).append(
                    dict(
                        candidate_id=identifiers[id(surface)],
                        frame=int(sensor["frame"]),
                        reason=str(error),
                    )
                )
            else:
                eligible.append(surface)
        roots = eligible
        unique = []
        for surface in roots:
            duplicate = any(
                similar_surface(old, surface, self.config)
                and similar_surface(surface, old, self.config)
                and registered_support(old, surface.observations[0])
                and registered_support(surface, old.observations[0])
                for old in unique
            )
            if not duplicate:
                unique.append(surface)
        self.diagnostics["redundant_observations"] = len(roots) - len(unique)
        roots = unique
        groups = [(s, object_members(s, candidates, self.config)) for s in roots]
        roots = [
            s
            for s, _ in groups
            if not any(
                s is not other and any(s is member for member in members)
                for other, members in groups
            )
        ]
        self.initialization_options = roots
        return roots, identifiers

    def initialize(
        self, candidates, sensor, *, start_s=None, whole_leaf_mask=None, allow_ambiguous_seed=False
    ):
        if self.candidates:
            return False
        processing_started = time.perf_counter()
        if whole_leaf_mask is not None and whole_leaf_mask.shape != sensor["rgb"].shape[:2]:
            raise ValueError("whole_leaf_mask_shape_changed")
        roots, identifiers = self.eligible_surfaces(candidates, sensor, whole_leaf_mask)
        if whole_leaf_mask is not None:
            # One semantic leaf identity can have several measured plane faces.
            # The first eligible face supplies a zone; the native object receives
            # the unchanged whole-leaf mask, without another segmentation.
            if len(roots) > 1 and not allow_ambiguous_seed:
                self.diagnostics["seed_state"] = "ambiguous_geometry"
                return False
            roots = roots[:1]
        masks = []
        for surface in roots:
            observation = surface.observations[0]
            if observation.frame != int(sensor["frame"]) or observation.acquired_s != float(
                sensor["time_s"]
            ):
                raise ValueError("unsynchronized_candidate_initialization")
            mask = observation.mask()
            # The reference is a measured point. No panel size/area identifies a leaf.
            world = pose_matrix(
                ObjectFrame(surface.points[len(surface.points) // 2], contact_frame(surface.normal))
            )
            self.candidates.append(
                PanelCandidate(
                    identifiers[id(surface)],
                    deepcopy(surface),
                    world,
                    np.linalg.inv(sensor["camera_world"]) @ world,
                    np.eye(4),
                    surface_support(surface, self.generation, self.config),
                )
            )
            self.candidates[-1].sam3_id = observation.semantic_id
            self.candidates[-1].p2p_object_id = len(self.candidates) - 1
            self.candidates[-1].static_reference = StaticReference.observed(
                world, self.candidates[-1].geometry
            )
            masks.append(mask if whole_leaf_mask is None else whole_leaf_mask)
        if not masks:
            return False
        started = max(o.available_s for s in roots for o in s.observations)
        self.engine.submit(
            sensor,
            masks,
            start_s=max(started, start_s or started) + time.perf_counter() - processing_started,
        )
        self.last_submitted = int(sensor["frame"])
        return True

    def adopt_candidates(
        self, candidates, sensor, scan_memory=None, *, available_s=None, material_views=()
    ):
        """Attach finite support at its actual publication time; preserve acquisition."""
        available_s = float(sensor["time_s"]) if available_s is None else float(available_s)
        if not np.isfinite(available_s) or available_s < float(sensor["time_s"]):
            raise ValueError("invalid_material_adoption_clock")
        self.candidates = candidates
        for candidate in candidates:
            candidate.static_material_witnesses = ()
            if candidate.ownership == "observed_rigid_material":
                candidate.ownership = "ambiguous_leaf_candidate"
        if self.distal_faces is None:
            return
        near_tool = None
        preference = self.config.get("material_zone_preference")
        rank_points = None
        relief_aware = preference in (
            "reachable_clear_of_relief",
            "reachable_with_fingertip_clearance",
        )
        footprint_radius = None
        if preference == "reachable_with_fingertip_clearance":
            footprint_radius = np.linalg.norm(
                np.concatenate(self.distal_faces)[:, 1:], axis=1
            ).max()
        if relief_aware or preference in ("nearest_to_parked_tool", "reachable_from_parked_tool"):
            near_tool = self.tool_fk(sensor["joint_position"], self.calibration).origin
        if relief_aware or preference == "reachable_from_parked_tool":
            if self.rank_contact_points is None:
                raise ValueError("missing_calibrated_joint_reachability")

            def rank_points(points, rotation):
                return self.rank_contact_points(points, rotation, sensor["joint_position"])

        for candidate in candidates:
            if candidate.geometry.acquired_s != float(sensor["time_s"]):
                raise ValueError("unsynchronized_material_zone_initialization")
            zone_surface = candidate.surface
            if rank_points is not None and scan_memory is not None:
                # A parked hand can occlude a reachable part in the final
                # view. Use earlier coplanar measurements that overlap the
                # current seed. The finger footprints still need real pixels.
                current = candidate.surface.observations[0]
                registered = [s for s in scan_memory.surfaces if registered_support(s, current)]
                zone_surface = observed_material_surface(
                    candidate.surface, registered, candidate.sam3_id, self.config
                )
                if max(o.available_s for o in zone_surface.observations) > available_s:
                    raise ValueError("future_material_zone_surface")
            candidate_rank = rank_points
            if relief_aware:
                if not material_views or any(
                    float(v["available_s"]) > available_s for v in material_views
                ):
                    raise ValueError("missing_causal_target_relief_views")
                front = observed_front_extent(candidate.surface, material_views, self.config)

                def candidate_rank(
                    points, rotation, front=front, axes=candidate.surface.basis[:, 1:]
                ):
                    reachable = rank_points(points, rotation)
                    return rank_away_from_relief(
                        points, reachable, near_tool, axes, front, footprint_radius=footprint_radius
                    )

            zone = supported_material_zone(
                zone_surface,
                self.distal_faces,
                self.config,
                near_tool=near_tool,
                rank_points=candidate_rank,
            )
            self.diagnostics.setdefault("initial_material_zone", {})[candidate.candidate_id] = (
                "reachable_clear_of_observed_relief"
                if relief_aware and zone is not None
                else "supported_calibrated_joint_approach"
                if rank_points is not None and zone is not None
                else "nearest_supported_to_parked_tool"
                if near_tool is not None and zone is not None
                else "maximum_observed_two_finger_margin"
                if zone is not None
                else "no_supported_finite_material_zone"
            )
            if zone is None:
                continue
            if scan_memory is not None and self.calibration_bound is not None:
                p, a = self.calibration_bound
                if p is not None and a is not None:

                    def witnesses(zone, candidate=candidate, p=p, a=a):
                        radius = np.linalg.norm(zone.origin - sensor["camera_world"][:3, 3])
                        error = candidate.geometry.position_bound_m + p + 2 * radius * np.sin(a / 2)
                        return static_material_witnesses(
                            scan_memory.observed_surfaces,
                            zone,
                            self.distal_faces,
                            self.config,
                            candidate.sam3_id,
                            error,
                        )

                    # A broad current-only zone can hide an independently
                    # supported material anchor elsewhere on the same surface.
                    # Prefer such an observed anchor; never manufacture views
                    # or use task geometry to select it. If none exists, keep
                    # the original ambiguous diagnostic candidate.
                    if len(witnesses(zone)) < 3:
                        supported = supported_material_zone(
                            zone_surface,
                            self.distal_faces,
                            self.config,
                            near_tool=near_tool,
                            rank_points=candidate_rank,
                            support_filter=lambda pose, witnesses=witnesses: (
                                len(witnesses(pose)) >= 3
                            ),
                        )
                        if supported is not None:
                            zone = supported
            candidate.initial_world = pose_matrix(zone)
            candidate.map_from_object = (
                np.linalg.inv(sensor["camera_world"]) @ candidate.initial_world
            )
            candidate.object_from_zone = np.eye(4)
            candidate.static_reference = StaticReference.observed(
                candidate.initial_world, candidate.geometry
            )
            if scan_memory is not None and self.calibration_bound is not None:
                p, a = self.calibration_bound
                if p is not None and a is not None:
                    radius = np.linalg.norm(zone.origin - sensor["camera_world"][:3, 3])
                    error = candidate.geometry.position_bound_m + p + 2 * radius * np.sin(a / 2)
                    candidate.static_material_witnesses = static_material_witnesses(
                        scan_memory.observed_surfaces,
                        zone,
                        self.distal_faces,
                        self.config,
                        candidate.sam3_id,
                        error,
                    )
                    if any(
                        w["available_s"] > available_s for w in candidate.static_material_witnesses
                    ):
                        raise ValueError("future_static_material_witness")
            self.diagnostics.setdefault("static_material_witnesses", {})[candidate.candidate_id] = (
                candidate.static_material_witnesses
            )
            if scan_memory is not None:
                candidate.local_surface = observed_material_surface(
                    candidate.surface, scan_memory.surfaces, candidate.sam3_id, self.config
                )
                if max(o.available_s for o in candidate.local_surface.observations) > available_s:
                    raise ValueError("future_local_material_surface")

    def attach_material_cover(self, views):
        """Frozen observed inspection relief; no runtime pose/identity replacement."""
        from alexdoor_xas.perception.material_zone import MaterialCover

        if self.config.get("material_depth_cover") is None:
            return
        for candidate in self.candidates:
            candidate.material_cover = MaterialCover.from_inspection(
                candidate.surface,
                views,
                candidate.sam3_id,
                self.config,
                generation=self.generation,
            )
            self.diagnostics.setdefault("material_cover", {})[candidate.candidate_id] = (
                candidate.material_cover.diagnostics
            )

    def select_zone(self, patch_id, now, *, source):
        if source not in ("diagnostic", "policy") or patch_id not in [
            c.candidate_id for c in self.candidates
        ]:
            raise ValueError("invalid_explicit_zone_selection")
        self.selection_counter += 1
        selection = LocalContactSelection(
            f"zone-{self.generation}-{self.selection_counter}",
            patch_id,
            float(now),
            source,
            self.selection.selection_id if self.selection else None,
        )
        validate_local_transition(self.selection, selection)
        self.selection = selection
        for candidate in self.candidates:
            candidate.normal_observations = ()
            candidate.current_alternative = None

    def surface_registration_bound(self, candidate, captured, obj, current_surfaces):
        """Bound the unchanged native pose using measured orientation and pairs.

        Collinear native points can constrain translation once a measured
        plane/edge basis supplies rotation. Transport that complete certificate
        to the native pose at the same registration origin; never substitute a
        semantic mask, frozen pose or unmeasured point for metric evidence.
        """
        constraint = self.config.get("local_surface_constraint")
        if (
            constraint is None
            or candidate.material_recovery_unverified
            or len(obj["source_points"]) < 5
        ):
            return None, None
        measured = (
            obj.get("measured_correspondences", np.zeros(len(obj["source_points"]), bool))
            & obj["inliers"]
        )
        initial_camera = candidate.initial_world @ np.linalg.inv(candidate.map_from_object)
        points = (candidate.surface.points - initial_camera[:3, 3]) @ initial_camera[:3, :3]
        native = obj["camera_from_map"]
        bounds = []
        for current in current_surfaces or ():
            observation = current.observations[0]
            if (
                observation.semantic_id != candidate.sam3_id
                or observation.frame != int(captured["frame"])
                or observation.acquired_s != float(captured["time_s"])
            ):
                continue
            try:
                fit = constrained_surface_pose(
                    candidate.surface,
                    current,
                    initial_camera,
                    captured["camera_world"],
                    obj["source_points"][measured],
                    obj["current_points"][measured],
                    constraint["point_error_m"],
                    map_anchor=(candidate.map_from_object @ candidate.object_from_zone)[:3, 3],
                )
                pose = transported_zone(
                    captured["camera_world"],
                    fit.camera_from_map,
                    candidate.map_from_object,
                    candidate.object_from_zone,
                )
                if not self.root_consistent(replace(candidate, pose=pose), captured):
                    continue
                origin = np.r_[fit.registration_origin_map, 1.0]
                position = fit.position_bound_m + np.linalg.norm(
                    (native @ origin - fit.camera_from_map @ origin)[:3]
                )
                relative = native[:3, :3] @ fit.camera_from_map[:3, :3].T
                angle = np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))
                rotation = min(np.pi, fit.rotation_bound_rad + angle)
                lever = np.linalg.norm(points - fit.registration_origin_map, axis=1).max()
                bounds.append((position + rotational_travel(lever, rotation), position, rotation))
            except ValueError:
                continue
        if not bounds:
            return None, None
        scores = [bound[0] for bound in bounds]
        if scores.count(min(scores)) != 1:
            return None, None
        _, position, rotation = bounds[int(np.argmin(scores))]
        return float(position), float(rotation)

    def consume(self, captured, result, ready, *, clock=None):
        started = time.perf_counter()
        if len(result["objects"]) != len(self.candidates):
            raise ValueError("point2pose_candidate_identity_count_changed")
        expected_ids = [
            c.p2p_object_id if c.p2p_object_id is not None else i
            for i, c in enumerate(self.candidates)
        ]
        if [obj["object_id"] for obj in result["objects"]] != expected_ids:
            raise ValueError("point2pose_candidate_identity_changed")
        self.last_result = result
        for candidate, raw in zip(self.candidates, result["objects"], strict=True):
            obj = {
                k: unpack_array(v) if isinstance(v, dict) and "data" in v else v
                for k, v in raw.items()
            }
            if result.get("semantic_absent", False):
                candidate.material_recovery_unverified = True
            transform = obj["camera_from_map"]
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                candidate.state = "tracking_lost"
                continue
            # Distributed native references estimate candidate pose. The uniform
            # contact face does not need its own visual features or point tracks.
            source, p, a = measured_registration(obj, self.config["plane_tolerance_m"])
            bound_source = "native_pairs"
            if (
                (p is None or a is None)
                and not obj["lost"]
                and not result.get("semantic_absent", False)
            ):
                p, a = self.surface_registration_bound(
                    candidate, captured, obj, result.get("local_surfaces")
                )
                if p is not None and a is not None:
                    bound_source = "native_pairs_and_observed_surface"
            self.diagnostics.setdefault("support_by_candidate", {})[candidate.candidate_id] = dict(
                registration_bound_source=bound_source,
                measured_candidate_pairs=len(source),
                native_lost=bool(obj["lost"]),
                registration_position_m=p,
                registration_rotation_rad=a,
            )
            if obj["lost"] or p is None or a is None or result.get("semantic_absent", False):
                candidate.state = "tracking_lost"
                articulation = self.diagnostics.setdefault("observed_articulation", {}).get(
                    candidate.candidate_id
                )
                if articulation is not None:
                    articulation["angle"] = None
                    articulation["current_reason"] = "tracking_lost"
                continue  # Frozen native pose never renews acquisition/support.
            candidate.pose = transported_zone(
                captured["camera_world"],
                transform,
                candidate.map_from_object,
                candidate.object_from_zone,
            )
            candidate.registration_position_m, candidate.registration_rotation_rad = p, a
            candidate.registration_origin_map = source.mean(0)
            candidate.camera_world = np.array(captured["camera_world"], copy=True)
            candidate.support = FieldSupport(
                float(captured["time_s"]), ready, float(captured["time_s"]), self.generation, p, a
            )
            candidate.state = "tracked"
            samples = self.motion_samples.setdefault(candidate.candidate_id, deque(maxlen=32))
            initial_camera = candidate.initial_world @ np.linalg.inv(candidate.map_from_object)
            anchor = (initial_camera @ np.r_[source.mean(0), 1])[:3]
            observation = MotionObservation(candidate.pose.copy(), candidate.support, anchor)
            if not samples or np.linalg.norm(candidate.pose[:3, 3] - samples[-1].pose[:3, 3]) > p:
                samples.append(observation)
            fit_detail = {}
            axis = fit_motion_axis(
                candidate.static_reference,
                list(samples),
                self.config.get("floor_z_m", 0.0),
                floor_bound_m=self.config.get("floor_bound_m"),
                diagnostics=fit_detail,
            )
            self.diagnostics.setdefault("observed_articulation", {})[candidate.candidate_id] = dict(
                static_reference=dict(
                    rotation=candidate.static_reference.rotation.copy(),
                    support=vars(candidate.static_reference.support),
                    closed_by_protocol=candidate.static_reference.closed_by_protocol,
                ),
                hinge=axis,
                angle=current_angle(candidate.static_reference, observation),
                fit=fit_detail,
                ownership=candidate.ownership,
                operational_reference_published=False,
            )
            # Verify root geometry independently of semantic mask membership.
            # Tangential handle motion on a fixed plane cannot certify the leaf.
            initial_n, current_n = candidate.initial_world[:3, 0], candidate.pose[:3, 0]
            plane_angle = float(np.arccos(np.clip(initial_n @ current_n, -1, 1)))
            normal_travel = abs(
                float(initial_n @ (candidate.pose[:3, 3] - candidate.initial_world[:3, 3]))
            )
            consistent = self.root_consistent(candidate, captured)
            self.diagnostics["support_by_candidate"][candidate.candidate_id][
                "root_geometry_consistent"
            ] = consistent
            if consistent and (normal_travel > 2 * p or plane_angle > 2 * a):
                candidate.ownership = "observed_moving_rigid_candidate"
            elif (
                candidate.ownership != "observed_moving_rigid_candidate"
                and consistent
                and self.selection is not None
                and self.selection.patch_id == candidate.candidate_id
                and len(candidate.static_material_witnesses) >= 3
            ):
                candidate.ownership = "observed_rigid_material"
            elif candidate.ownership == "observed_rigid_material" and not consistent:
                candidate.ownership = "ambiguous_leaf_candidate"
        result["adapter_latency_s"] = time.perf_counter() - started
        ready = (
            max(ready, float(clock())) if clock is not None else ready + result["adapter_latency_s"]
        )
        for candidate in self.candidates:
            if candidate.state == "tracked":
                candidate.support = replace(candidate.support, available_s=ready)
                axis = self.diagnostics.get("observed_articulation", {}).get(candidate.candidate_id)
                if axis is not None and axis.get("angle") is not None:
                    axis["angle"]["available_s"] = ready
                    # Hinge support retains the times of its actual motion samples.
                    samples = self.motion_samples[candidate.candidate_id]
                    if samples and samples[-1].support.supported_s == float(captured["time_s"]):
                        samples[-1] = replace(samples[-1], support=candidate.support)
                    if axis["hinge"] is not None:
                        axis["hinge"]["available_s"] = max(axis["hinge"]["available_s"], ready)
        self.diagnostics.update(
            state="tracked"
            if any(c.state == "tracked" for c in self.candidates)
            else "tracking_lost",
            latency_s=ready - float(captured["time_s"]),
            inference_latency_s=result["latency_s"],
            captured_s=result["capture_s"],
            available_s=ready,
            candidates=len(self.candidates),
        )

    def _score_seed_fit(self, candidate, captured, current, fit, reference_points, points):
        if points is None:
            # Correspondences locate the seed. Its current depth supports the fit.
            proposal = replace(
                self._constrained_candidate(candidate, fit()), surface=candidate.surface
            )
            points = self.reobserved_material_points(
                proposal, captured, current.observations[0].mask()
            )
        constraint = fit(current_normal_points=points)
        local = replace(
            self._constrained_candidate(candidate, constraint), surface=candidate.surface
        )
        if not self.root_consistent(local, captured):
            raise ValueError("local_surface_material_inconsistent")
        lever = np.linalg.norm(reference_points - constraint.registration_origin_map, axis=1).max()
        error = constraint.position_bound_m + rotational_travel(
            lever, constraint.rotation_bound_rad
        )
        return error, constraint, len(points)

    def _constrain_from_components(self, captured, result):
        """Constrain only A1/A2 local pose; native/A3/A4 diagnostics stay unchanged."""
        config = self.config.get("local_surface_constraint")
        if config is None:
            return
        self.diagnostics["local_surface_query"] = dict(
            expanded="local_surface_expansion_reason" in result,
            reason=result.get("local_surface_expansion_reason"),
            surfaces=len(result.get("local_surfaces") or []),
        )
        for candidate, raw in zip(self.candidates, result["objects"], strict=True):
            previous = getattr(candidate, "local_certificate", None)
            candidate.current_alternative = None
            candidate.local_constraint = candidate.local_certificate = None
            normal_points = pending_normal = None
            refined_direct = False
            try:
                if candidate.state != "tracked" or candidate.material_recovery_unverified:
                    raise ValueError("unavailable_native_material_identity")
                normal_points = self.reobserved_material_points(candidate, captured)
                choices = [
                    s
                    for s in (result.get("local_surfaces") or [])
                    if s.observations[0].semantic_id == candidate.sam3_id and abs(s.normal[2]) < 0.3
                ]
                if not choices:
                    raise ValueError("missing_or_ambiguous_current_surface")
                obj = {
                    k: unpack_array(v) if isinstance(v, dict) and "data" in v else v
                    for k, v in raw.items()
                }
                measured = obj["measured_correspondences"] & obj["inliers"]
                initial_camera = candidate.initial_world @ np.linalg.inv(candidate.map_from_object)
                reference_points = (
                    candidate.surface.points - initial_camera[:3, 3]
                ) @ initial_camera[:3, :3]
                consistent, failures = [], []
                # Every candidate must independently retain the original material.
                # Rank complete pose uncertainty over the entire observed root,
                # rather than optimizing only the current fingertip normal. The
                # original normal and full-pose gates still consume their own
                # unchanged bounds at each actual action and response.
                direct, relocate = [], []
                for current in sorted(
                    choices, key=lambda s: int(s.observations[0].mask().sum()), reverse=True
                ):
                    observation = current.observations[0]
                    if observation.frame != int(
                        captured["frame"]
                    ) or observation.acquired_s != float(captured["time_s"]):
                        failures.append("unsynchronized_local_surface")
                        continue
                    core = measured_planar_core_mask(
                        normal_points, current.normal, current.offset, config["point_error_m"]
                    )
                    (relocate if core is None else direct).append(current)
                # Only a complete direct fit can take precedence over remeasuring
                # the seed on another component. Five coplanar points alone cannot.
                for relocate_seed, group in ((False, direct), (True, relocate)):
                    for current in group:
                        try:
                            fit = partial(
                                constrained_surface_pose,
                                candidate.surface,
                                current,
                                initial_camera,
                                captured["camera_world"],
                                obj["source_points"][measured],
                                obj["current_points"][measured],
                                config["point_error_m"],
                                use_pair_heading=self.config.get("use_measured_pair_heading")
                                is True,
                                map_anchor=(candidate.map_from_object @ candidate.object_from_zone)[
                                    :3, 3
                                ],
                            )
                            points = None if relocate_seed else normal_points
                            score = self._score_seed_fit(
                                candidate, captured, current, fit, reference_points, points
                            )
                            consistent.append((*score, current, fit))
                        except (ValueError, KeyError) as error:
                            # A thin strip can pass the plane-distance check without
                            # spanning a normal. Remeasure the seed on this component
                            # too, but only if no direct fit succeeds.
                            if not relocate_seed and str(error) == "unconditioned_observed_plane":
                                relocate.append(current)
                            failures.append(str(error))
                    if consistent:
                        break
                if not consistent:
                    raise ValueError(failures[0])
                errors = [entry[0] for entry in consistent]
                if errors.count(min(errors)) != 1:
                    raise ValueError("missing_or_ambiguous_current_surface")
                error, constraint, selected_count, current, fit = consistent[int(np.argmin(errors))]
                if config.get("refine_direct_seed") and not relocate_seed:
                    # Keep the unique winning component and the original seed identity.
                    try:
                        refined = self._score_seed_fit(
                            candidate, captured, current, fit, reference_points, None
                        )
                    except (ValueError, KeyError):
                        refined = None
                    if (
                        refined is not None
                        and refined[0] < error
                        and refined[1].normal_rotation_bound_rad
                        <= constraint.normal_rotation_bound_rad
                    ):
                        _, constraint, selected_count = refined
                        refined_direct = True
                candidate.local_constraint = constraint
                pending_normal = (current.normal, constraint.normal_rotation_bound_rad)
                self.retain_local_certificate(candidate, previous, captured)
                candidate.local_constraint_reason = ""
                if relocate_seed:
                    # Preserve successful reobservations after later frames replace the local fit.
                    now = float(captured["time_s"])
                    recovery = self.diagnostics.setdefault("material_seed_recovery", {}).setdefault(
                        candidate.candidate_id,
                        dict(captures=0, first_s=now, last_s=None),
                    )
                    if recovery["last_s"] != now:
                        recovery.update(captures=recovery["captures"] + 1, last_s=now)
                        recovery["last_depth_points"] = selected_count
                        if any(current is surface for surface in direct):
                            recovery["narrow_captures"] = recovery.get("narrow_captures", 0) + 1
                        elif len(normal_points) >= 5:
                            recovery["off_plane_captures"] = (
                                recovery.get("off_plane_captures", 0) + 1
                            )
                            recovery["last_off_plane_s"] = now
            except (ValueError, KeyError) as error:
                if (
                    candidate.state == "tracked"
                    and not candidate.material_recovery_unverified
                    and result.get("local_surfaces_dominant", False)
                    and result.get("cue") is not None
                ):
                    # Relief may hide the selected material from the first-plane
                    # query. Reuse every current measured component, retaining
                    # the same conditioning, identity and ambiguity checks.
                    self.diagnostics["local_surface_query_expansions"] = (
                        self.diagnostics.get("local_surface_query_expansions", 0) + 1
                    )
                    result["local_surfaces"] = surfaces(result["cue"], captured, self.config)
                    result["local_surfaces_dominant"] = False
                    result["local_surface_expansion_reason"] = str(error)
                    return self.constrain_local(captured, result)
                candidate.local_constraint_reason = str(error)
            self.record_alignment_normal(candidate, pending_normal, float(captured["time_s"]))
            self.diagnostics.setdefault("local_surface_constraint", {})[candidate.candidate_id] = {
                "available": candidate.local_constraint is not None,
                "reason": candidate.local_constraint_reason,
                "native_pose_unchanged": True,
                "orientation_source": candidate.local_constraint.orientation_source
                if candidate.local_constraint is not None
                else None,
                "reobserved_normal_points": 0 if normal_points is None else len(normal_points),
                "fitted_seed_depth_points": selected_count if candidate.local_constraint else 0,
                "refined_direct_seed": refined_direct,
                "alignment_normal": None if pending_normal is None else pending_normal[0].tolist(),
                "alignment_fit_bound_rad": None if pending_normal is None else pending_normal[1],
                "normal_rotation_bound_rad": None
                if candidate.local_constraint is None
                else candidate.local_constraint.normal_rotation_bound_rad,
            }

    def constrain_local(self, captured, result):
        """Constrain only A1/A2 local pose; native/A3/A4 diagnostics stay unchanged."""
        config = self.config.get("local_surface_constraint")
        if config is None:
            return
        if "local_surfaces" in result:
            return self._constrain_from_components(captured, result)
        for candidate, raw in zip(self.candidates, result["objects"], strict=True):
            previous = candidate.local_certificate
            candidate.current_alternative = None
            pending_normal = None
            fit = dict(alignment_input_points=0, component_root_points=[], measured_edges=[])
            candidate.local_constraint = candidate.local_certificate = None
            try:
                if candidate.state != "tracked" or candidate.material_recovery_unverified:
                    raise ValueError("unavailable_native_material_identity")
                support = candidate.support
                captured_s = float(captured["time_s"])
                if (
                    support is None
                    or support.acquired_s != captured_s
                    or support.supported_s != captured_s
                ):
                    raise ValueError("unsynchronized_local_surface")
                support.require(support.available_s, self.generation, dynamic=True)
                if "material_roi" in result:
                    semantic_id, mask = result["material_roi"]
                    if semantic_id != candidate.sam3_id or mask.shape != captured["rgb"].shape[:2]:
                        raise ValueError("unbound_current_material_search_region")
                else:
                    cue = result["cue"]
                    ids = cue["ids"]
                    if candidate.sam3_id is None or ids.count(candidate.sam3_id) != 1:
                        raise ValueError("missing_or_ambiguous_current_surface")
                    mask = (
                        np.unpackbits(
                            np.frombuffer(cue["masks"][ids.index(candidate.sam3_id)], np.uint8),
                            count=np.prod(cue["shape"]),
                        )
                        .reshape(cue["shape"])
                        .astype(bool)
                    )
                motion = candidate.pose @ np.linalg.inv(candidate.initial_world)
                predicted = candidate.surface.points @ motion[:3, :3].T + motion[:3, 3]
                current = measured_material_surface(
                    captured,
                    mask,
                    self._reobserved_material_pixels(
                        captured, predicted, self.config["plane_tolerance_m"]
                    ),
                    predicted,
                    motion[:3, :3] @ candidate.surface.normal,
                    self.config,
                    fit,
                )
                obj = {
                    k: unpack_array(v) if isinstance(v, dict) and "data" in v else v
                    for k, v in raw.items()
                }
                measured = obj["measured_correspondences"] & obj["inliers"]
                current_constraint = constrained_surface_pose(
                    candidate.surface,
                    current,
                    candidate.initial_world @ np.linalg.inv(candidate.map_from_object),
                    captured["camera_world"],
                    obj["source_points"][measured],
                    obj["current_points"][measured],
                    config["point_error_m"],
                    use_pair_heading=self.config.get("use_measured_pair_heading") is True,
                    map_anchor=(candidate.map_from_object @ candidate.object_from_zone)[:3, 3],
                )
                local = self._constrained_candidate(candidate, current_constraint)
                # Identity belongs to the original measured seed. Occlusion of
                # other atlas views does not invalidate this seed's match.
                if not self.root_consistent(replace(local, surface=candidate.surface), captured):
                    raise ValueError("local_surface_material_inconsistent")
                candidate.local_constraint = current_constraint
                pending_normal = (current.normal, current_constraint.normal_rotation_bound_rad)
                fit["registration_pairs"] = current_constraint.pairs
                self.retain_local_certificate(candidate, previous, captured)
                candidate.local_constraint_reason = ""
            except (ValueError, KeyError) as error:
                candidate.local_constraint = candidate.local_certificate = None
                candidate.local_constraint_reason = str(error)
            self.record_alignment_normal(candidate, pending_normal, float(captured["time_s"]))
            self.diagnostics.setdefault("local_surface_constraint", {})[candidate.candidate_id] = {
                "available": candidate.local_constraint is not None,
                "reason": candidate.local_constraint_reason,
                "native_pose_unchanged": True,
                "orientation_source": candidate.local_constraint.orientation_source
                if candidate.local_constraint is not None
                else None,
                "normal_rotation_bound_rad": None
                if candidate.local_constraint is None
                else candidate.local_constraint.normal_rotation_bound_rad,
                "alignment_normal": None if pending_normal is None else pending_normal[0].tolist(),
                "alignment_fit_bound_rad": None if pending_normal is None else pending_normal[1],
                **fit,
            }

    def record_alignment_normal(self, candidate, measurement, captured_s):
        """Keep the current measured normal independently of the retained pose certificate."""
        support = candidate.support
        if (
            measurement is None
            or candidate.local_constraint is None
            or support is None
            or support.acquired_s != captured_s
            or support.supported_s != captured_s
        ):
            candidate.normal_observations = ()
            return
        normal, radius = measurement
        history = candidate.normal_observations
        if history and captured_s < history[-1][2].supported_s:
            history = ()
        elif history and captured_s == history[-1][2].supported_s:
            history = history[:-1]
        candidate.normal_observations = (*history[-2:], (tuple(normal), radius, support))
        try:
            self.normal_alignment(candidate, support.available_s)
        except ValueError as error:
            # The next fresh capture must agree with this measurement.
            candidate.normal_observations = candidate.normal_observations[-1:]
            candidate.local_constraint = candidate.local_certificate = None
            candidate.current_alternative = None
            candidate.local_constraint_reason = str(error)

    def publish_normal_support(self, captured_s, available_s):
        """Use the final provider publication clock, retaining older clocks verbatim."""
        for candidate in self.candidates:
            for field in ("local_certificate", "current_alternative"):
                certificate = getattr(candidate, field, None)
                if certificate is not None and certificate.support.acquired_s == captured_s:
                    setattr(
                        candidate,
                        field,
                        replace(
                            certificate,
                            support=replace(certificate.support, available_s=available_s),
                        ),
                    )
            history = candidate.normal_observations
            if history and history[-1][2].acquired_s == captured_s:
                normal, radius, support = history[-1]
                candidate.normal_observations = (
                    *history[:-1],
                    (normal, radius, replace(support, available_s=available_s)),
                )

    def normal_alignment(self, candidate, now):
        """Keep each measured cone and a tighter enclosure when they intersect."""
        _, camera = self.calibration_bound or (None, None)
        _, rate = self.relative_speed_bound or (None, None)
        if (
            camera is None
            or rate is None
            or not np.isfinite([camera, rate]).all()
            or min(camera, rate) < 0
        ):
            return None
        model = self.config["local_surface_constraint"]["normal_model_bound_rad"]
        cones = []
        for normal, radius, support in candidate.normal_observations:
            if (
                self.selection is not None
                and support.acquired_s < self.selection.selected_s - TIME_ROUNDOFF_S
            ):
                continue
            try:
                support.require(now, self.generation, dynamic=True)
            except ValueError:
                continue
            radius += model + camera + rate * (now - support.supported_s)
            if 0 <= radius < np.pi / 2:
                cones.append((normal, radius))
        if not cones:
            return None
        if len(cones) > 1:
            cones.append(intersect_normal_cones(cones))
        return NormalAlignmentEvidence(now, tuple(cones))

    @staticmethod
    def _constrained_candidate(candidate, constraint):
        certificate = getattr(candidate, "local_certificate", None)
        paired = certificate is not None and certificate.constraint is constraint
        camera = certificate.camera_world if paired else candidate.camera_world
        support = certificate.support if paired else candidate.support
        return replace(
            candidate,
            camera_world=camera,
            support=support,
            pose=transported_zone(
                camera,
                constraint.camera_from_map,
                candidate.map_from_object,
                candidate.object_from_zone,
            ),
            registration_origin_map=constraint.registration_origin_map,
            registration_position_m=constraint.position_bound_m,
            registration_rotation_rad=constraint.rotation_bound_rad,
            surface=candidate.local_surface or candidate.surface,
        )

    def retain_local_certificate(self, candidate, previous, captured):
        """Compare whole-root error, never an action margin or fingertip score.

        A valid fresh constraint is mandatory. An older one can only replace it
        with its own camera and support, current depth/identity confirmation and
        the original temporal envelope; a measurement never renews an old clock.
        """
        support = candidate.support
        if support is None or candidate.camera_world is None:
            return
        current = LocalSurfaceCertificate(
            candidate.local_constraint,
            candidate.camera_world.copy(),
            support,
            candidate.initial_world.copy(),
            candidate.map_from_object.copy(),
            candidate.object_from_zone.copy(),
            candidate.sam3_id,
            self.selection,
        )
        candidate.local_certificate = current
        candidate.current_alternative = None
        retained, reason = False, "no_previous_certificate"
        if previous is not None:
            reason = "current_certificate_preferred"
            try:
                if (
                    previous.support.generation != self.generation
                    or previous.sam3_id != candidate.sam3_id
                    or previous.selection != self.selection
                    or any(
                        not np.array_equal(getattr(previous, name), getattr(candidate, name))
                        for name in ("initial_world", "map_from_object", "object_from_zone")
                    )
                ):
                    raise ValueError("local_certificate_reference_changed")
                now = support.available_s
                if (
                    support.acquired_s != float(captured["time_s"])
                    or support.supported_s != float(captured["time_s"])
                    or not previous.support.supported_s <= support.supported_s <= now
                    or not previous.support.available_s <= now
                    or not 0 <= now - previous.support.supported_s <= MAX_DYNAMIC_AGE_S + 1e-9
                ):
                    raise ValueError("local_certificate_support_unavailable")
                older = replace(
                    candidate,
                    local_constraint=previous.constraint,
                    local_certificate=previous,
                )
                local = self._constrained_candidate(older, previous.constraint)
                if not self.root_consistent(replace(local, surface=candidate.surface), captured):
                    raise ValueError("local_certificate_current_depth_inconsistent")
                if self.local_certificate_error(older, now) < self.local_certificate_error(
                    candidate, now
                ):
                    candidate.local_constraint = previous.constraint
                    candidate.local_certificate = previous
                    candidate.current_alternative = current
                    retained, reason = True, "bounded_previous_certificate"
            except ValueError as error:
                reason = str(error)
        self.diagnostics.setdefault("local_certificate", {})[candidate.candidate_id] = dict(
            retained_previous=retained,
            reason=reason,
            acquired_s=candidate.local_certificate.support.acquired_s,
            available_s=candidate.local_certificate.support.available_s,
            supported_s=candidate.local_certificate.support.supported_s,
        )

    def local_certificate_error(self, candidate, now):
        """Complete pose and normal error on the original measured root."""
        constraint = candidate.local_constraint
        local = self._constrained_candidate(candidate, constraint)
        motion = local.pose @ np.linalg.inv(local.initial_world)
        points = candidate.surface.points @ motion[:3, :3].T + motion[:3, 3]
        registration = (
            local.pose
            @ np.linalg.inv(local.map_from_object @ local.object_from_zone)
            @ np.r_[constraint.registration_origin_map, 1.0]
        )[:3]
        frame = self.frame_budget(local, now)
        if frame.displacement_m is None or frame.rotation_rad is None:
            raise ValueError("local_certificate_error_unavailable")
        error = 0.0
        for source in frame.sources:
            origin = local.camera_world[:3, 3] if source.name == "calibration_fk" else registration
            lever = np.linalg.norm(points - origin, axis=1).max()
            error += source.position_m + rotational_travel(lever, source.rotation_rad)
        geometry_lever = max(
            np.linalg.norm(points - local.pose[:3, 3], axis=1).max(),
            np.linalg.norm(points - registration, axis=1).max(),
        )
        error += local.geometry.position_bound_m + rotational_travel(
            geometry_lever, local.geometry.rotation_bound_rad
        )
        sources, _ = self.local_normal_bounds(local, constraint, now)
        if not sources:
            raise ValueError("local_certificate_normal_unavailable")
        return error + sum(normal_uncertainty_terms(sources, points).values())

    def local_normal_bounds(self, candidate, constraint, now):
        """Original measured, model, calibration and actual-age primitives."""
        if constraint is None or candidate.support is None or candidate.camera_world is None:
            return (), None
        age = now - candidate.support.supported_s
        if not 0 <= age <= MAX_DYNAMIC_AGE_S + 1e-9:
            return (), None
        p, a = self.calibration_bound or (None, None)
        v, w = self.relative_speed_bound or (None, None)
        linear = 0.0 if age == 0 else None if v is None else age * v
        angular = 0.0 if age == 0 else None if w is None else age * w
        angle = None
        if (
            a is not None
            and angular is not None
            and np.isfinite([a, angular]).all()
            and min(a, angular) >= 0
        ):
            angle = (
                constraint.normal_rotation_bound_rad
                + self.config["local_surface_constraint"]["normal_model_bound_rad"]
                + a
                + angular
            )
        if any(value is None for value in (p, a, linear, angular)) or (
            not np.isfinite([p, a, linear, angular]).all() or min(p, a, linear, angular) < 0
        ):
            return (), angle
        return (
            (
                "measured_plane",
                constraint.normal_point_bound_m,
                constraint.normal_rotation_bound_rad,
                tuple(constraint.normal_origin_world.tolist()),
            ),
            (
                "normal_model",
                0.0,
                self.config["local_surface_constraint"]["normal_model_bound_rad"],
                tuple(constraint.normal_origin_world.tolist()),
            ),
            ("calibration_fk", p, a, tuple(candidate.camera_world[:3, 3].tolist())),
            ("temporal_growth", linear, angular, tuple(candidate.pose[:3, 3])),
        ), angle

    @staticmethod
    def _reobserved_material_pixels(sensor, predicted, tolerance):
        """Project the tracked seed and require fresh depth at the predicted range."""
        uv, z = project(predicted, sensor["intrinsics"], sensor["camera_world"])
        good = np.isfinite(uv).all(1) & np.isfinite(z) & (z > 0)
        uv, z = np.rint(uv[good]).astype(int), z[good]
        h, w = sensor["rgb"].shape[:2]
        good = (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
        uv, z = uv[good], z[good]
        measured = sensor["depth_m"][uv[:, 1], uv[:, 0], 0]
        good = (
            sensor["valid_depth"][uv[:, 1], uv[:, 0], 0]
            & np.isfinite(measured)
            & (abs(measured - z) <= 2 * tolerance)
        )
        return np.unique(uv[good], axis=0)

    def reobserved_material_points(self, candidate, sensor, mask=None):
        """Fresh depth on the tracked seed; no other semantic component or old XYZ."""
        motion = candidate.pose @ np.linalg.inv(candidate.initial_world)
        predicted = candidate.surface.points @ motion[:3, :3].T + motion[:3, 3]
        pixels = self._reobserved_material_pixels(
            sensor, predicted, self.config["plane_tolerance_m"]
        )
        if mask is not None:
            pixels = pixels[mask[pixels[:, 1], pixels[:, 0]].astype(bool)]
        return deproject(
            sensor["depth_m"][pixels[:, 1], pixels[:, 0], 0],
            pixels,
            sensor["intrinsics"],
            sensor["camera_world"],
        )

    def root_consistent(self, candidate, sensor):
        motion = candidate.pose @ np.linalg.inv(candidate.initial_world)
        points = candidate.surface.points[:: max(1, len(candidate.surface.points) // 64)]
        points = points @ motion[:3, :3].T + motion[:3, 3]
        uv, z = project(points, sensor["intrinsics"], sensor["camera_world"])
        uv = np.rint(uv).astype(int)
        h, w = sensor["rgb"].shape[:2]
        good = (z > 0) & (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
        rows = np.flatnonzero(good)
        measured = sensor["depth_m"][uv[rows, 1], uv[rows, 0], 0]
        good[rows] &= (
            sensor["valid_depth"][uv[rows, 1], uv[rows, 0], 0]
            & np.isfinite(measured)
            & (abs(measured - z[rows]) <= 2 * self.config["plane_tolerance_m"])
        )
        if good.sum() < 5:
            return False
        spread = np.linalg.svd(points[good] - points[good].mean(0), compute_uv=False)
        return bool(spread[1] / np.sqrt(good.sum()) > 2 * self.config["plane_tolerance_m"])

    def budget(self, candidate, now, distal_faces=None, tool_world=None):
        faces = self.distal_faces if distal_faces is None else distal_faces
        radius = None if faces is None else max(np.linalg.norm(f, axis=1).max() for f in faces)
        return self._point_budget(candidate, now, radius, tool_world)

    def frame_budget(self, candidate, now):
        """Dynamic frame-origin error; local geometry is published separately.

        Do not publish a complete fingertip displacement as frame translation
        and then charge the same geometry/rotation again in action admission.
        """
        complete = self._point_budget(candidate, now, 0.0, None)
        return ContactBudget(tuple(s for s in complete.sources if s.name != "local_geometry"))

    def point_budget_query(self, candidate, now):
        """Discard this per-admission query before candidate state changes."""
        inverses = {}

        def inverse(matrix):
            key = id(matrix)
            if key not in inverses:
                inverses[key] = np.linalg.inv(matrix)
            return inverses[key]

        def query(radius, tool_world):
            # Preserve the original finite-face radius arithmetic exactly.
            finger_r = np.linalg.norm(np.array([[radius, 0.0, 0.0]]), axis=1).max()
            return self._point_budget(candidate, now, finger_r, tool_world, _inverse=inverse)

        return query

    def _point_budget(self, candidate, now, finger_r, tool_world, *, _inverse=np.linalg.inv):
        # Each angular lever starts at its actual registration/calibration origin.
        registration_origin = candidate.registration_origin_map
        origin_o = (
            None
            if registration_origin is None
            else (_inverse(candidate.map_from_object) @ np.r_[registration_origin, 1.0])[:3]
        )
        tool_o = candidate.object_from_zone[:3, 3]
        local_r = finger_r
        if tool_world is not None and candidate.pose is not None:
            relative = _inverse(candidate.pose) @ pose_matrix(tool_world)
            tool_o = (candidate.object_from_zone @ relative)[:3, 3]
            local_r = None if finger_r is None else np.linalg.norm(relative[:3, 3]) + finger_r
        object_r = (
            None
            if finger_r is None or origin_o is None
            else (np.linalg.norm(tool_o - origin_o) + finger_r)
        )
        camera_r = (
            None
            if finger_r is None
            else (
                np.linalg.norm((candidate.map_from_object @ candidate.object_from_zone)[:3, 3])
                + finger_r
            )
        )
        calibration = self.calibration_bound or (None, None)
        if tool_world is not None and candidate.camera_world is not None and finger_r is not None:
            camera_r = (
                np.linalg.norm((_inverse(candidate.camera_world) @ pose_matrix(tool_world))[:3, 3])
                + finger_r
            )
        age = None if candidate.support is None else max(0.0, now - candidate.support.supported_s)
        speed = self.relative_speed_bound or (None, None)
        temporal_p = (
            0.0 if age == 0 else None if age is None or speed[0] is None else age * speed[0]
        )
        temporal_a = (
            0.0 if age == 0 else None if age is None or speed[1] is None else age * speed[1]
        )
        return ContactBudget(
            (
                BoundSource(
                    "local_geometry",
                    candidate.geometry.position_bound_m,
                    candidate.geometry.rotation_bound_rad,
                    None if local_r is None or object_r is None else max(local_r, object_r),
                ),
                BoundSource(
                    "dynamic_pose",
                    candidate.registration_position_m,
                    candidate.registration_rotation_rad,
                    object_r,
                ),
                BoundSource("calibration_fk", *calibration, camera_r),
                BoundSource("temporal_growth", temporal_p, temporal_a, object_r),
            )
        )

    def local_state(self, now, sensor=None):
        patches = []
        for candidate in self.candidates:
            constraint_reason = ""
            constraint = None
            if self.config.get("local_surface_constraint") is not None:
                constraint = candidate.local_constraint
                if constraint is None:
                    constraint_reason = candidate.local_constraint_reason
                else:
                    # A more precise older pose may expire between camera frames.
                    # The current measurement retains its own clock, camera and bounds.
                    preferred = candidate.local_certificate
                    alternative = candidate.current_alternative
                    if (
                        preferred is not None
                        and alternative is not None
                        and now - preferred.support.supported_s
                        > MAX_DYNAMIC_AGE_S + TIME_ROUNDOFF_S
                    ):
                        constraint = alternative.constraint
                        candidate = replace(
                            candidate, local_constraint=constraint, local_certificate=alternative
                        )
                    candidate = self._constrained_candidate(candidate, constraint)
            fresh = (
                not constraint_reason
                and candidate.state == "tracked"
                and candidate.support is not None
                and candidate.support.available_s <= now
                and 0 <= now - candidate.support.supported_s <= MAX_DYNAMIC_AGE_S + 1e-9
            )
            certificate = candidate.local_certificate
            if (
                self.config.get("use_local_material_ownership") is True
                and fresh
                and constraint is not None
                and certificate is not None
                and candidate.ownership == "ambiguous_leaf_candidate"
                and not candidate.material_recovery_unverified
                and candidate.support.generation == self.generation
                and candidate.sam3_id is not None
                and certificate.sam3_id == candidate.sam3_id
                and self.selection is not None
                and certificate.selection == self.selection
                and self.selection.patch_id == candidate.candidate_id
                and len(candidate.static_material_witnesses) >= 3
            ):
                # This pose passed the current depth check on the original root.
                # Use its own selection and clock only for the local contact patch.
                candidate = replace(candidate, ownership="observed_rigid_material")
            reason = (
                constraint_reason
                if constraint_reason
                else "material_recovery_unverified"
                if candidate.material_recovery_unverified
                else "ambiguous_leaf_ownership"
                if fresh and candidate.ownership == "ambiguous_leaf_candidate"
                else ""
            )
            support = candidate.support if fresh else None
            identity = (
                None
                if support is None or candidate.material_recovery_unverified
                else FieldSupport(
                    support.acquired_s,
                    support.available_s,
                    support.supported_s,
                    self.generation,
                    reason=reason,
                )
            )
            tool = None
            if (
                fresh
                and sensor is not None
                and self.tool_fk is not None
                and self.calibration is not None
            ):
                tool = self.tool_fk(sensor["joint_position"], self.calibration)
            budget = self.budget(
                candidate, now, tool_world=object_frame(candidate.pose) if fresh else None
            )
            frame_budget = self.frame_budget(candidate, now)
            pose_support = (
                None
                if support is None
                else FieldSupport(
                    support.acquired_s,
                    support.available_s,
                    support.supported_s,
                    self.generation,
                    frame_budget.displacement_m,
                    frame_budget.rotation_rad,
                )
            )
            clearance = (None, None)
            if fresh and self.distal_faces is not None and not reason:
                # This field describes the selected material zone, including
                # while the robot is parked away from it. The action producer
                # separately checks the actual tool footprints and full sweep.
                selected = query_slip(
                    candidate.surface,
                    candidate.initial_world,
                    candidate.pose,
                    object_frame(candidate.pose),
                    self.distal_faces,
                    budget,
                    self.config,
                )
                # Publish measured material geometry separately from dynamic
                # error. Admission charges the complete pose/calibration bounds
                # against the actual action's footprint and sweep exactly once.
                measured = footprint_support(
                    candidate.surface,
                    object_frame(candidate.initial_world),
                    self.distal_faces,
                    self.config,
                )
                clearance = measured.finger_clearance_m
                self.diagnostics["selected_material_zone"] = vars(selected)
                if tool is not None:
                    tool_budget = self.budget(candidate, now, tool_world=tool)
                    slip = query_slip(
                        candidate.surface,
                        candidate.initial_world,
                        candidate.pose,
                        tool,
                        self.distal_faces,
                        tool_budget,
                        self.config,
                    )
                    self.diagnostics["tool_relative_zone"] = vars(slip)
                    # Transported material geometry and direct pixel support are
                    # different statements; neither measures a hidden interface.
                    visible = contact_depth_supported(
                        sensor, candidate.pose, tool, self.distal_faces, tool_budget.displacement_m
                    )
                    self.diagnostics.setdefault("contact_visibility", {})[
                        candidate.candidate_id
                    ] = dict(
                        direct_surface_depth_supported=visible,
                        contact_directly_measured=False,
                        reason="current_depth_compatible"
                        if visible
                        else "interface_unobserved_or_occluded",
                        contact_admitted=False,
                    )
            normal_sources, normal_rotation_bound = (
                self.local_normal_bounds(candidate, constraint, now) if fresh else ((), None)
            )
            alignment = None
            if fresh and constraint is not None and not reason:
                try:
                    alignment = self.normal_alignment(candidate, now)
                except ValueError as error:
                    fresh = False
                    reason = str(error)
                    identity = pose_support = None
            normal_position_bound = (
                sum(
                    translation
                    + rotational_travel(np.linalg.norm(candidate.pose[:3, 3] - origin), angle)
                    for _, translation, angle, origin in normal_sources
                )
                if normal_sources
                else None
            )
            pose_sources = ()
            if (
                fresh
                and candidate.registration_origin_map is not None
                and candidate.camera_world is not None
            ):
                registration_world = (
                    candidate.pose
                    @ np.linalg.inv(candidate.map_from_object @ candidate.object_from_zone)
                    @ np.r_[candidate.registration_origin_map, 1.0]
                )[:3]
                pose_sources = tuple(
                    (
                        s.name,
                        s.position_m,
                        s.rotation_rad,
                        s.lever_m,
                        tuple(candidate.camera_world[:3, 3].tolist())
                        if s.name == "calibration_fk"
                        else tuple(registration_world.tolist()),
                    )
                    for s in frame_budget.sources
                )
            patches.append(
                LocalPatchState(
                    candidate.candidate_id,
                    object_frame(candidate.pose) if fresh else None,
                    candidate.geometry,
                    identity,
                    pose_support,
                    clearance,
                    reason
                    or (
                        ""
                        if fresh
                        else candidate.state
                        if candidate.state == "tracking_lost"
                        else "stale_dynamic_support"
                    ),
                    tracking_state="tracking" if fresh else "unavailable",
                    ownership=candidate.ownership,
                    normal_rotation_bound_rad=normal_rotation_bound,
                    normal_position_bound_m=normal_position_bound,
                    normal_uncertainty_sources=normal_sources,
                    pose_temporal_position_m=next(
                        (s.position_m for s in frame_budget.sources if s.name == "temporal_growth"),
                        None,
                    ),
                    pose_uncertainty_sources=pose_sources,
                    pose_rotation_axis_bounds=(
                        AxisRotationBounds(
                            tuple(map(tuple, constraint.rotation_basis_world)),
                            tuple(constraint.rotation_axis_chord_bounds),
                            constraint.rotation_bound_rad,
                        )
                        if fresh
                        and getattr(constraint, "rotation_basis_world", None) is not None
                        and getattr(constraint, "rotation_axis_chord_bounds", None) is not None
                        else None
                    ),
                    uncertainty_sources=tuple(
                        (s.name, s.position_m, s.rotation_rad, s.lever_m) for s in budget.sources
                    ),
                    normal_alignment=alignment,
                )
            )
            if not fresh:
                self.diagnostics.get("observed_articulation", {}).pop(candidate.candidate_id, None)
        reference = self.selection.patch_id if self.selection else None
        return LocalMaterialState(self.generation, reference, tuple(patches), self.selection)

    def update(self, sensor):
        now = float(sensor["time_s"])
        frame = int(sensor["frame"])
        if self.candidates and frame != self.last_submitted:
            self.engine.submit(sensor)
            self.last_submitted = frame
        if event := self.engine.poll(now):
            captured, _, result, ready = event
            self.consume(captured, result, max(ready, now))
        return self.local_state(now, sensor)
