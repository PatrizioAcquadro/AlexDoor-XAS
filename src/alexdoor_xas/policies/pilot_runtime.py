"""Observed A1/A2 motion evidence from actual robot state and measured workcell rays."""

import json
from itertools import pairwise, product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull

from alexdoor_xas.action.b1 import apply_pose_delta
from alexdoor_xas.action.spaces import A1_JOINT_DELTA
from alexdoor_xas.assets.purdue import ARM_JOINTS, PUSH_PARENT, derive_push_geometry
from alexdoor_xas.kinematics.self_clearance import RobotSelfClearance
from alexdoor_xas.kinematics.urdf_geometry import RobotGeometry, stop_box_cover
from alexdoor_xas.perception.admission import ActionAdmission, ActionLimits, ActionProposal
from alexdoor_xas.perception.contact_geometry import distal_body_order, observed_front_extent
from alexdoor_xas.perception.contracts import FieldSupport, validate_local_contact
from alexdoor_xas.perception.evaluation import json_safe
from alexdoor_xas.perception.load import motion_stop_position_bounds
from alexdoor_xas.perception.local_admission import (
    LocalActionSupport,
    MaterialMotionSupport,
    TargetFrontHeightExclusion,
    TargetReliefBox,
    TargetReliefExclusion,
    admit_local_action,
)
from alexdoor_xas.perception.material_zone import (
    normal_uncertainty_terms,
    object_frame,
    pose_matrix,
)
from alexdoor_xas.perception.scan import ObservedSpace, footprint_support
from alexdoor_xas.perception.workspace import (
    CommonWorkspace,
    ObservedBackground,
    StaticWorkspaceSupport,
)
from alexdoor_xas.policies.purdue import ROBOT_POSITION_RESPONSE_BOUND_M
from alexdoor_xas.policies.rollout import Command
from alexdoor_xas.recording.b1_runtime import array

# Match the unchanged Purdue importer and authored USD rigid-body filters.
BODY_FILTERS = (
    ("HEAD_LINK", "TORSO_LINK"),
    ("LEFT_GRIPPER_Y_LINK", "LEFT_WRIST_Z_LINK"),
    ("RIGHT_GRIPPER_Y_LINK", "RIGHT_WRIST_Z_LINK"),
    ("left_WSG32_NEGATIVE_JAW_LINK", "left_WSG32_POSITIVE_JAW_LINK"),
    ("right_WSG32_NEGATIVE_JAW_LINK", "right_WSG32_POSITIVE_JAW_LINK"),
)


class PilotMotionEvidence:
    """One actual proposed command; no teacher actions, door assets or evaluator.

    Static calibration is common across conditions. Current target separation,
    full relative robot clearance, continuous motion and stopping are separate
    proofs. Unmeasured or unsupported volumes fail closed with retained reasons.
    """

    def __init__(self, io, provider, space, recipe, config, output, *, load_calibration):
        self.io, self.provider, self.space = io, provider, space
        self.config = config
        self.tracking_updates = 0
        self.tracking_samples = []
        self.load_calibration = load_calibration
        self.model = RobotGeometry(io.env.robot_urdf_path, ARM_JOINTS)
        self.self_clearance = RobotSelfClearance(self.model, BODY_FILTERS)
        self.faces = derive_push_geometry(io.env.robot_urdf_path).contact_covers()
        self.background_mode = config.get("background_recording_groups") is not None
        self.workspace = (
            ObservedBackground.from_recording_groups(
                config["background_recording_groups"],
                recipe.config,
                config["camera_bound"],
                config["background_sample_times_s"],
            )
            if self.background_mode
            else CommonWorkspace.from_recordings(
                config["workspace_recordings"], recipe.config, config["camera_bound"]
            )
        )
        self.rigid_workspace = self.rigid_identity = None
        self.rigid_reference_workspace = (
            CommonWorkspace.from_recordings(
                config["workspace_recordings"], recipe.config, config["camera_bound"]
            )
            if self.background_mode
            else None
        )
        self.interface_model = None
        if self.background_mode:
            self.interface_model = json.loads(Path(config["interface_calibration"]).read_text())
            if self.interface_model["verified"] is not True:
                raise ValueError("unverified_rigid_interface_component")
            if (
                config["stop_duration_s"] != self.interface_model["stop_duration_s"]
                or config["stop_force_domain_n"] > self.interface_model["force_domain_n"]
                or config["max_joint_speed_rad_s"] > self.interface_model["max_joint_speed_rad_s"]
                or config["robot_stop_rotation_bound_rad"]
                < self.interface_model["robot_stop_rotation_bound_rad"]
            ):
                raise ValueError("outside_rigid_interface_calibration_domain")
            values = [
                self.interface_model[k]
                for k in (
                    "indentation_bound_m",
                    "planarity_bound_m",
                    "normal_model_bound_rad",
                    "panel_front_bound_m",
                )
            ] + [config["robot_stop_rotation_bound_rad"], config["stop_duration_s"]]
            if not np.isfinite(values).all() or min(values) <= 0:
                raise ValueError("invalid_rigid_interface_domain")
        self.stop = np.asarray(config["stop_joint_bound_rad"], float)
        self.acceleration = np.asarray(config["acceleration_max_rad_s2"], float)
        self.shape_stop = np.asarray(config["shape_stop_bound_m"], float)
        if self.shape_stop.shape != (len(self.model.shapes),) or not (
            np.isfinite(self.shape_stop).all() and (self.shape_stop > 0).all()
        ):
            raise ValueError("missing_verified_full_link_stop_bounds")
        if any(
            a.shape != (7,) or not np.isfinite(a).all() or (a < 0).any()
            for a in (self.stop, self.acceleration)
        ):
            raise ValueError("invalid_measured_motion_domain")
        self.stop_boxes = None
        if boxes := config.get("shape_stop_boxes_m"):
            lower, upper = np.asarray(boxes["lower"], float), np.asarray(boxes["upper"], float)
            if (
                lower.shape != (len(self.model.shapes), 3)
                or upper.shape != lower.shape
                or not np.isfinite(
                    np.r_[lower.ravel(), upper.ravel(), config["stop_cover_radius_m"]]
                ).all()
                or (lower > 0).any()
                or (upper < 0).any()
                or config["stop_cover_radius_m"] <= 0
            ):
                raise ValueError("missing_verified_full_link_stop_boxes")
            self.stop_boxes = lower, upper
        self.cells = self.model.cells()
        self.log = Path(output).open("x")
        self.last = None
        Path(output).with_suffix(".background-sources.json").write_text(
            json.dumps(self.workspace.source_clocks) + "\n"
        )

    def close(self):
        self.log.close()

    def pace_tracking_target(
        self, observation, row, replan_ticks, *, history_ticks=None, allow_stalled_wrist=False
    ):
        """Limit loaded setpoint lead using the next encoder-predicted wrist position."""
        from alexdoor_xas.kinematics.posture import pace_position_tracking
        from alexdoor_xas.policies.observations import observation_columns

        io = self.io
        evidence = io.safety.checks.contact_monitor.result
        if (
            evidence is None
            or evidence.status != "contact"
            or abs(evidence.time_s - observation.time_s) > 1e-8
        ):
            return row
        columns = observation_columns(observation.features, io.binding)
        q, dq = (columns[key][:7] for key in ("joint_position", "joint_velocity"))
        predicted = q + io.dt * dq
        samples = self.tracking_samples
        if samples:
            generation, last_time, _, _ = samples[-1]
            if (
                generation != observation.generation
                or abs(observation.time_s - last_time - io.dt) > 1e-8
            ):
                samples.clear()
        samples.append((observation.generation, observation.time_s, q.copy(), predicted))
        window = replan_ticks if history_ticks is None else history_ticks
        del samples[: -(window + 1)]
        history = [(prior[3], current[2]) for prior, current in pairwise(samples)]
        chain = io.tool_fk.chain
        proposal = chain.array(row)
        paced = pace_position_tracking(
            chain,
            chain.array(q),
            chain.array(predicted),
            chain.array(io.delivered_arm_target()),
            proposal,
            io.env.limits.reshape(7, 2),
            io.env.velocities.reshape(7),
            io.dt,
            ROBOT_POSITION_RESPONSE_BOUND_M,
            replan_ticks,
            forecast_history=np.asarray(history),
            allow_stalled_wrist=allow_stalled_wrist,
        )
        if paced is proposal:
            return row
        self.tracking_updates += 1
        return paced.cpu().numpy()

    def loaded_position_bounds(self):
        """Joint setpoint support at the calibrated stopping load, including stopping travel."""
        tolerance, caps = self.load_calibration.position_support()
        halo = np.where(caps >= self.config["stop_force_domain_n"], tolerance, 0)
        reserve = self.stop + 0.5 * self.acceleration * self.io.dt**2
        return (
            np.asarray(self.load_calibration.q_min) - halo[0] + reserve,
            np.asarray(self.load_calibration.q_max) + halo[1] - reserve,
        )

    def supported_push_target(self, observation, row, replan_ticks, *, align=None):
        """Steer the arm within calibrated loaded postures using its redundant joint."""
        from alexdoor_xas.kinematics.posture import (
            compensate_paced_pose,
            loaded_setpoint_step_bounds,
            nullspace_target_in_box,
        )
        from alexdoor_xas.policies.observations import observation_columns

        io = self.io
        columns = observation_columns(observation.features, io.binding)
        q, dq = (columns[key][:7] for key in ("joint_position", "joint_velocity"))
        target = q + row
        lower, upper = self.loaded_position_bounds()
        travel = dq * (io.dt * replan_ticks)
        previous = io.delivered_arm_target()
        speed = self.config["max_joint_speed_rad_s"] * io.dt
        step_lo, step_hi = loaded_setpoint_step_bounds(
            q,
            previous,
            lower,
            upper,
            replan_ticks,
            projected_position=q + travel
            if self.config.get("recover_loaded_encoder_drift")
            else None,
            max_step=speed,
        )
        # Measured velocity and the new command can point in opposite directions.
        # Test each forecast against the same remaining travel.
        lo = np.maximum(lower - np.minimum(travel, 0), step_lo)
        hi = np.minimum(upper - np.maximum(travel, 0), step_hi)
        if np.all((lo <= target) & (target <= hi)):
            return row if align is None else align(observation, row, bounds=(lo, hi))
        lo, hi = np.maximum(lo, previous - speed), np.minimum(hi, previous + speed)
        chain = io.tool_fk.chain
        pose, jac = chain.forward(chain.array(q[None]))
        # A base-frame rigid transform does not change a tool Jacobian's kernel.
        jacobian = jac[0].detach().cpu().numpy().astype(float)
        _, _, vh = np.linalg.svd(jacobian, full_matrices=True)
        adjusted = nullspace_target_in_box(target, vh[-1], lo, hi)
        paced = np.clip(adjusted, step_lo, step_hi)
        if np.array_equal(paced, adjusted) or not self.config.get("restore_paced_tool_pose", True):
            # Keep the joint-paced push when the only secondary task is loaded wrist alignment.
            row = paced - q
            return row if align is None else align(observation, row, bounds=(lo, hi))
        paced = np.clip(paced, previous - speed, previous + speed)
        pad = None
        if self.config.get("preserve_loaded_pad_motion"):
            contact = io.safety.checks.contact_monitor.result
            if (
                contact is not None
                and contact.status == "contact"
                and abs(contact.time_s - observation.time_s) <= 1e-8
            ):
                patch = validate_local_contact(
                    observation.estimate.local,
                    observation.time_s,
                    generation=observation.generation,
                )
                normal = (
                    np.asarray(io.calibration["root_world"])[:3, :3].T @ patch.world_pose.rot[:, 0]
                )
                rotation = pose[0, :3, :3].detach().cpu().numpy().astype(float)
                offsets = np.concatenate(self.faces) @ rotation.T
                pad = offsets[np.argmax(offsets @ normal)], rotation[:, 0]
        row = (
            compensate_paced_pose(
                adjusted, paced, lo, hi, jacobian, io.safety.checks.setup, pad=pad
            )
            - q
        )
        return row if align is None else align(observation, row, bounds=(lo, hi))

    def __call__(self, observation, tool, row, remaining):
        started = perf_counter()
        diagnostics = dict(time_s=float(observation.time_s), source="observed_robot_motion")
        try:
            result = self.produce(observation, tool, row, remaining, diagnostics)
        except (ValueError, TypeError, AttributeError, IndexError) as error:
            result = ActionAdmission(False, False, str(error))
        diagnostics.update(
            admitted=result.admitted,
            reason=result.reason,
            margins_m=result.margins_m,
            decision=result.decision,
            wall_s=perf_counter() - started,
        )
        self.last = json_safe(diagnostics)
        self.log.write(json.dumps(self.last, allow_nan=False) + "\n")
        self.log.flush()
        return result

    def produce(self, observation, tool, row, remaining, diagnostics):
        if remaining < 1:
            raise ValueError("no_remaining_control_interval")
        io, env, now = self.io, self.io.env, float(observation.time_s)
        if now != float(env.capture.sample.time_s):
            raise ValueError("unsynchronized_motion_state")
        patch = validate_local_contact(
            observation.estimate.local, now, generation=observation.generation
        )
        candidate = next(
            c for c in self.provider.tracking.candidates if c.candidate_id == patch.patch_id
        )
        cover = candidate.material_cover
        if self.provider.config.get("material_depth_cover") is not None and cover is None:
            raise ValueError("missing_observed_material_cover")
        if cover is not None:
            cover.support.require(now, observation.generation)
        normal_range = (0.0, 0.0) if cover is None else cover.normal_range_m
        kind = "joints" if self.space == A1_JOINT_DELTA else "delta"
        endpoint = (
            io.preview(Command(kind, row)) if kind == "joints" else apply_pose_delta(tool, row)
        )
        poses = (tool, endpoint)
        positions = dict(
            zip(env.robot.joint_names, array(env.robot.data.joint_pos)[0], strict=True)
        )
        dq = np.array(env.load_samples[-1].dq, copy=True)
        if np.max(abs(dq)) > self.config["max_joint_speed_rad_s"]:
            raise ValueError("outside_verified_motion_speed")
        matrices = self.model.transforms(positions, io.calibration["root_world"])
        control_travel = abs(dq) * io.dt + 0.5 * self.acceleration * io.dt**2
        arm_travel = dict(zip(ARM_JOINTS, control_travel, strict=True))
        joint_travel = dict(self.config["held_joint_travel"])
        joint_travel.update(
            zip(
                ARM_JOINTS,
                control_travel + self.stop,
                strict=True,
            )
        )
        self_margin, pair = self.self_clearance.query(
            matrices, joint_travel, relative_model_error_m=self.config["robot_model_bound_m"]
        )
        diagnostics.update(self_margin_m=self_margin, closest_robot_pair=pair)
        if self_margin <= 0:
            raise ValueError("insufficient_full_robot_self_clearance")
        normal = patch.world_pose.rot[:, 0]
        ball = self.model.velocity_sweep(
            positions, io.calibration["root_world"], dq, self.acceleration, io.dt
        )
        point_candidate = (
            self.provider.tracking._constrained_candidate(candidate, candidate.local_constraint)
            if candidate.local_constraint is not None
            else candidate
        )
        point_budget = self.provider.tracking.point_budget_query(point_candidate, now)
        map_from_current = candidate.initial_world @ np.linalg.inv(pose_matrix(patch.world_pose))
        if self.background_mode and self.rigid_identity != (observation.generation, patch.patch_id):
            views = self.provider.material_views
            if not views:
                raise ValueError("missing_causal_rigid_target_inspection")
            initial_space = ObservedSpace(self.provider.config)
            for view in views:
                if float(view["available_s"]) > now:
                    raise ValueError("future_rigid_target_inspection")
                initial_space.add(view, float(view["available_s"]))
            self.rigid_workspace = CommonWorkspace([initial_space], self.config["camera_bound"])
            self.target_front_model = observed_front_extent(
                candidate.surface, views, self.provider.config
            )
            Path(self.log.name).with_suffix(".target-front-model.json").write_text(
                json.dumps(self.target_front_model) + "\n"
            )
            Path(self.log.name).with_suffix(".initial-target-sources.json").write_text(
                json.dumps(
                    dict(
                        generation=observation.generation,
                        patch_id=patch.patch_id,
                        source_clocks=self.rigid_workspace.source_clocks,
                    )
                )
                + "\n"
            )
            self.rigid_identity = observation.generation, patch.patch_id
        pending, covered = list(self.cells), []
        normal_spheres, normal_margins = [], []
        relief_spheres, relief_boxes = [], []
        material_spheres, material_boxes = [], []
        material_box_by_sphere = {}
        height_by_sphere, height_certificates = {}, []
        free_margin, separation, lever = np.inf, np.inf, 0.0
        nonseparated_cell = None
        contact_free_stop_margin = np.inf
        checked = directional = 0
        control_angle = float(control_travel.sum())

        order = {}
        finite_planar_root = False
        if self.background_mode:
            # The existing rigid-interface calibration applies to planar
            # material. A zero protrusion count alone also admits shallow relief;
            # require its complete observed depth span to fit that same model.
            finite_planar_root = (
                cover is not None
                and self.target_front_model["observed_protrusion_voxels"] == 0
                and normal_range[1]
                - normal_range[0]
                - 2 * self.provider.config["plane_tolerance_m"]
                <= self.interface_model["planarity_bound_m"]
            )
            # Absolute interface offset is shared and cancels. The two real CAD
            # distal lines constrain a rigid unilateral interface; the finite
            # observed material and all static volumes are still checked below.
            age = now - patch.pose_support.supported_s
            cone = (
                patch.normal_rotation_bound_rad
                + self.interface_model["normal_model_bound_rad"]
                + self.config["material_angular_speed_rad_s"]
                * (age + io.dt + self.config["stop_duration_s"])
                + control_angle
                + self.config["robot_stop_rotation_bound_rad"]
                + self.config["camera_bound"][1]
            )
            by_link = {}
            for shape in self.self_clearance.shapes:
                if shape["moving"] is None or "FINGER" not in shape["link"]:
                    continue
                transform = matrices[shape["link"]]
                world = shape["convex"].points @ transform[:3, :3].T + transform[:3, 3]
                local = (world - tool.origin) @ tool.rot
                by_link.setdefault(shape["link"], []).append((shape["moving"], local))
            for shapes in by_link.values():
                all_points = np.concatenate([points for _, points in shapes])
                forward = all_points[:, 0].max()
                front = all_points[abs(all_points[:, 0] - forward) < 1e-6]
                for index, points in shapes:
                    triangles = points[ConvexHull(points).simplices].reshape(-1, 3)
                    order[index] = distal_body_order(
                        triangles, front, tool.rot.T @ normal, cone, 0.003
                    ) - (
                        2 * self.config["robot_model_bound_m"]
                        + self.interface_model["planarity_bound_m"]
                        + self.interface_model["indentation_bound_m"]
                    )
            diagnostics.update(interface_normal_cone_rad=cone, non_distal_order_margins_m=order)

        # Actual robot motion is covered by velocity_sweep and the stop volume.
        # This is the target's remaining motion, not another robot sweep.
        temporal_p = self.config["relative_speed_bound_m_s"] * io.dt
        temporal_a = self.config["material_angular_speed_rad_s"] * io.dt
        velocity_step = dict(zip(ARM_JOINTS, dq * io.dt, strict=True))
        acceleration_step = dict(zip(ARM_JOINTS, 0.5 * self.acceleration * io.dt**2, strict=True))
        normal_cone = max(
            patch.pose_support.rotation_bound_rad,
            patch.normal_rotation_bound_rad or patch.geometry_support.rotation_bound_rad,
        )
        distal_growth = []
        for face in self.faces:
            points = face @ tool.rot.T + tool.origin
            advance = self.model.point_advance_bound(
                PUSH_PARENT,
                matrices,
                points,
                velocity_step,
                acceleration_step,
                normal,
                normal_cone + temporal_a,
            )
            # Contact evidence already covers current material and tool FK error.
            # Spend new interval motion and finger geometry allowance once.
            distal_levers = np.linalg.norm(points - patch.world_pose.origin, axis=1)
            distal_growth.append(
                float(np.max(advance + temporal_p + distal_levers * temporal_a))
                + self.config["closed_jaw_bound_m"]
                + self.config["robot_model_bound_m"]
            )
        diagnostics["distal_interval_growth_m"] = distal_growth
        foreground_by_key = {}
        refinement_margin = {}
        surface_basis = None
        convex_motion = None
        relief_by_sphere = set()
        spatial_boxes = {}

        def material_certificate(spheres, boxes=()):
            if cover is None:
                raise ValueError("missing_observed_material_cover")
            return MaterialMotionSupport(
                object_frame(candidate.initial_world),
                tuple(map(tuple, cover.basis[:, 1:])),
                tuple(cover.lower),
                cover.cell_m,
                cover.clearance_grid,
                tuple(spheres),
                (temporal_p, temporal_a),
                self.provider.config["plane_tolerance_m"],
                tuple(boxes),
                self.config["contact_monitor"]["normal_model_bound_m"],
            )

        def relief_certificate(spheres, boxes=()):
            model = self.target_front_model
            if (
                model["protrusion_tangent_lower_m"] is None
                or model["protrusion_tangent_upper_m"] is None
            ):
                return None
            return TargetReliefExclusion(
                object_frame(candidate.initial_world),
                tuple(map(tuple, candidate.surface.basis[:, 1:])),
                tuple(model["protrusion_tangent_lower_m"]),
                tuple(model["protrusion_tangent_upper_m"]),
                tuple(spheres),
                (temporal_p, temporal_a),
                tuple(boxes),
                self.config["minimum_cell_m"],
                self.config["maximum_cover_queries"],
            )

        def height_certificate(sphere, box=None, *, vertices=(), reserve=0.0):
            model = self.target_front_model
            for layer in model.get("height_layers", ()):
                spatial = TargetReliefExclusion(
                    object_frame(candidate.initial_world),
                    tuple(map(tuple, candidate.surface.basis[:, 1:])),
                    tuple(layer["lower_m"]),
                    tuple(layer["upper_m"]),
                    (sphere,),
                    (temporal_p, temporal_a),
                    () if box is None else (box,),
                    self.config["minimum_cell_m"],
                    self.config["maximum_cover_queries"],
                    tuple(map(tuple, model["height_layer_tangent_domain_m"])),
                )
                certificate = TargetFrontHeightExclusion(
                    spatial,
                    layer["front_extent_m"],
                    self.config["normal_model_bound_m"],
                    tuple(map(tuple, vertices)),
                    reserve,
                )
                if certificate.margin(patch) > 0:
                    return certificate
            return None

        def count_query(center, radius, key):
            nonlocal checked
            checked += 1
            if checked > self.config["maximum_cover_queries"]:
                diagnostics.update(
                    exhausted_cover_key=key,
                    exhausted_center=center.tolist(),
                    exhausted_radius_m=radius,
                    robot_cover_queries=checked,
                    exhausted_link=self.model.shapes[key[0]]["link"],
                )
                raise ValueError("robot_cover_query_budget_exhausted")

        def query(center, radius, key, *, constructive=True):
            nonlocal surface_basis
            count_query(center, radius, key)
            local_lever = float(np.linalg.norm(center - patch.world_pose.origin) + radius)
            normal_error = (
                sum(
                    normal_uncertainty_terms(
                        patch.normal_uncertainty_sources, center[None], radius
                    ).values()
                )
                if patch.normal_uncertainty_sources
                else patch.normal_position_bound_m + local_lever * patch.normal_rotation_bound_rad
            )
            error = (
                normal_error
                + self.config["normal_model_bound_m"]
                + temporal_p
                + local_lever * temporal_a
            )
            gap = float(
                (patch.world_pose.origin - center) @ normal + normal_range[0] - radius - error
            )
            if self.background_mode:
                # Proper registration/calibration levers start at this actual
                # sphere, rather than treating the distant material anchor as
                # the tool center. The robot/stop volume is already in radius.
                point_pose = type(tool)(center, tool.rot)
                point_error = point_budget(radius, point_pose).displacement_m
                if point_error is None:
                    raise ValueError("unmeasured_current_target_point_bound")
                # Registration and target growth are independent of the actual
                # robot volume. Target-tracking error is not a second departure
                # from that measured-state velocity/acceleration/stop volume.
                point_error += temporal_p + local_lever * temporal_a
                mapped = map_from_current[:3, :3] @ center + map_from_current[:3, 3]
                enlarged = radius + point_error
                # This complete target envelope also covers attachments, unlike
                # a plane-only leaf test. The bound is observed, then separately
                # validated on the fixed pilot domain before execution.
                model = self.target_front_model
                lower, upper = (
                    model["protrusion_tangent_lower_m"],
                    model["protrusion_tangent_upper_m"],
                )
                protrusion_margin = None
                if lower is not None and upper is not None:
                    if surface_basis is None:
                        surface_basis = candidate.surface.basis
                    tangent = (mapped @ surface_basis)[1:]
                    distance = np.linalg.norm(
                        np.maximum(
                            np.asarray(lower) - tangent, np.maximum(tangent - np.asarray(upper), 0)
                        )
                    )
                    protrusion_margin = float(distance - enlarged)
                # A one-sided Panel front bound is distinct from contact
                # planarity: recessed surfaces remain behind it. The smaller
                # bound is valid only outside the ENTIRE observed relief/handle
                # envelope, with current pose, motion and stop uncertainty paid.
                front_distance = float((patch.world_pose.origin - center) @ normal) - radius - error
                front_gap = front_distance - model["front_extent_m"]
                relief_used = False
                if front_gap <= 0 and protrusion_margin is not None and protrusion_margin > 0:
                    front_gap = front_distance - self.interface_model["panel_front_bound_m"]
                    relief_used = front_gap > 0
                if front_gap > 0 and protrusion_margin is not None and protrusion_margin > 0:
                    # The complete envelope already cleared this sphere. A second
                    # valid planar proof can avoid optional subdivision without
                    # enlarging the clearance credited to admission or receipt.
                    refinement_margin[key] = max(
                        front_gap, front_distance - self.interface_model["panel_front_bound_m"]
                    )
                foreground = front_gap if front_gap > 0 else None
                if foreground is not None:
                    gap = front_gap
                if foreground is None and model.get("height_layers"):
                    sphere = (*center.tolist(), radius)
                    height = height_certificate(sphere)
                    if height is not None:
                        # The SAME complete sphere, root and original point/
                        # normal/motion reserves are proved here and on receipt.
                        foreground = gap = height.margin(patch)
                        height_by_sphere[sphere] = height
                current = StaticWorkspaceSupport(None, True, False, ())
                if (
                    foreground is None
                    and key[0] in order
                    and order[key[0]] > 0
                    and cover is not None
                ):
                    # The sphere already encloses the complete actual motion
                    # and calibrated stop. Its observed finite-material proof
                    # replaces the unrelated nominal 20 mm stop allowance.
                    finite = material_certificate(((*center.tolist(), radius),)).margin(patch)
                    # No observed relief is usable ONLY inside that finite
                    # measured cover. It never establishes global empty space
                    # or replaces the absolute front-offset bound above.
                    no_relief = finite_planar_root
                    if finite > 0 and (
                        no_relief or protrusion_margin is not None and protrusion_margin > 0
                    ):
                        foreground = min(finite, order[key[0]])
                        if not no_relief:
                            foreground = min(foreground, protrusion_margin)
                            relief_used = True
                        gap = 0.0
                if foreground is None:
                    # Each fixed initial train target is included in this
                    # common calibration. No runtime asset lookup selects it.
                    current = self.rigid_reference_workspace.query_static(
                        mapped[None],
                        np.array([enlarged]),
                        cover_ids=[("initial_target", key)],
                        constructive=False,
                    )
                    if current.collision_clearance_m is None:
                        current = self.rigid_workspace.query_static(
                            mapped[None],
                            np.array([enlarged]),
                            cover_ids=[key],
                            constructive=False,
                        )
                    foreground = current.collision_clearance_m
                    gap = 0.0 if foreground is None else float(foreground)
                foreground_by_key[key] = foreground
                if relief_used:
                    relief_by_sphere.add((*center.tolist(), radius))
                if foreground is not None and foreground > 0:
                    # Prefer the already measured world-space proof. Only a
                    # volume hidden by an old moving foreground needs the
                    # larger historical-background search.
                    support = self.workspace.query_cached_background(
                        center[None],
                        np.array([radius]),
                        current_foreground_margin_m=foreground,
                    )
                    if support.collision_clearance_m is None:
                        support = self.rigid_reference_workspace.query_static(
                            center[None],
                            np.array([radius]),
                            cover_ids=[("static_world", key)],
                            constructive=False,
                        )
                    if support.collision_clearance_m is None:
                        # Initial views of THIS scene also certify stationary
                        # background in world coordinates. Only the target may
                        # move; its current exclusion has already been proved.
                        support = self.rigid_workspace.query_static(
                            center[None],
                            np.array([radius]),
                            cover_ids=[("static_world", key)],
                            constructive=False,
                        )
                    if support.collision_clearance_m is None:
                        support = self.workspace.query_background(
                            center[None],
                            np.array([radius]),
                            current_foreground_margin_m=foreground,
                            cover_ids=[key],
                            constructive=constructive and key[2] == "box",
                        )
                    elif support.collision_clearance_m is not None:
                        support = StaticWorkspaceSupport(
                            min(foreground, support.collision_clearance_m),
                            False,
                            False,
                            support.source_clocks,
                        )
                else:
                    support = StaticWorkspaceSupport(
                        None, True, current.occupied, self.workspace.source_clocks
                    )
            else:
                support = self.workspace.query_static(
                    center[None],
                    np.array([radius]),
                    cover_ids=[key],
                    constructive=constructive,
                )
            return support, gap, local_lever

        def complete_domain(cell, extra):
            nonlocal convex_motion
            if convex_motion is None:
                convex_motion = self.model.convex_velocity_sweep(
                    positions, io.calibration["root_world"], dq, self.acceleration, io.dt
                )
            vertices, motion_error = convex_motion(cell)
            transform = matrices[self.model.shapes[cell.shape]["link"]]
            corners = np.array(list(product((False, True), repeat=3)))
            lower, upper = self.stop_boxes
            stop = np.where(corners, upper[cell.shape], lower[cell.shape])
            stop = stop @ transform[:3, :3].T
            vertices = (vertices[:, None, :] + stop[None, :, :]).reshape(-1, 3)
            radius = (
                motion_error
                + extra
                + (2 * self.shape_stop[cell.shape] * np.sin(min(control_angle, np.pi) / 2))
            )
            return vertices, float(radius), transform

        def spatial_box(cell, extra, domain=None):
            key = cell.shape, cell.path
            if key not in spatial_boxes:
                vertices, radius, transform = domain or complete_domain(cell, extra)
                axes = transform[:3, :3]
                local = vertices @ np.linalg.inv(axes).T
                spatial_boxes[key] = TargetReliefBox(
                    tuple(map(tuple, axes)),
                    tuple(local.min(0)),
                    tuple(local.max(0)),
                    radius,
                )
            return spatial_boxes[key]

        def coupled_proof(cell, extra):
            domain = complete_domain(cell, extra)
            vertices, radius, _ = domain
            # This sphere bounds uncertainty growth at the SAME proved convex
            # volume. It is not a free-space certificate for the larger sphere.
            center = vertices.mean(0)
            domain_radius = float(np.linalg.norm(vertices - center, axis=1).max() + radius)
            local_lever = float(np.linalg.norm(center - patch.world_pose.origin) + domain_radius)
            normal_error = (
                sum(
                    normal_uncertainty_terms(
                        patch.normal_uncertainty_sources, center[None], domain_radius
                    ).values()
                )
                if patch.normal_uncertainty_sources
                else patch.normal_position_bound_m + local_lever * patch.normal_rotation_bound_rad
            )
            error = (
                normal_error
                + self.config["normal_model_bound_m"]
                + temporal_p
                + (local_lever * temporal_a)
            )
            full_front = self.target_front_model["front_extent_m"]
            panel_front = self.interface_model["panel_front_bound_m"]
            front_distance = float(patch.world_pose.origin @ normal - (vertices @ normal).max())
            gap = front_distance - radius - error - full_front
            sphere = (*center.tolist(), domain_radius)
            sphere_localized = localized = False
            if gap <= 0:
                relief = relief_certificate((sphere,))
                sphere_localized = relief is not None and relief.margin(patch) > 0
                localized = sphere_localized
                if relief is not None and not localized:
                    refined = relief_certificate((sphere,), (spatial_box(cell, extra, domain),))
                    localized = refined.margin(patch) > 0
                if localized:
                    gap = front_distance - radius - error - panel_front
            height = None
            if gap <= 0 and self.target_front_model.get("height_layers"):
                height = height_certificate(
                    sphere, spatial_box(cell, extra, domain), vertices=vertices, reserve=radius
                )
                if height is not None:
                    gap = height.margin(patch)
                    localized = False
            material_box = None
            foreground = gap
            if gap <= 0 and cell.shape in order and order[cell.shape] > 0 and cover is not None:
                if finite_planar_root or localized:
                    box = spatial_box(cell, extra, domain)
                    finite = material_certificate((sphere,), (box,)).margin(patch)
                    if finite > 0:
                        material_box = box
                        localized = not finite_planar_root
                        foreground = min(finite, order[cell.shape])
                        gap = 0.0
            if foreground <= 0:
                return None
            count_query(center, domain_radius, (cell.shape, cell.path, "coupled_convex"))
            support = self.workspace.query_convex_background(
                vertices,
                radius,
                current_foreground_margin_m=foreground,
                cover_id=(cell.shape, cell.path, "sweep"),
            )
            if support.collision_clearance_m is None:
                if material_box is not None:
                    # Finite support of the physical box does not authorize
                    # the empty corners of its larger sphere.
                    return None
                # A larger ball may use the existing constructive background
                # reader ONLY after its own complete foreground proof passes.
                # A physical box does not certify empty corners of this larger
                # ball. Its separate foreground proof keeps the whole-front
                # bound unless the complete ball itself excludes relief.
                ball_distance = (
                    float((patch.world_pose.origin - center) @ normal) - domain_radius - error
                )
                ball_gap = ball_distance - full_front
                localized = False
                if ball_gap <= 0:
                    if not sphere_localized:
                        relief = relief_certificate((sphere,))
                        sphere_localized = relief is not None and relief.margin(patch) > 0
                    if sphere_localized:
                        ball_gap = ball_distance - panel_front
                        localized = ball_gap > 0
                # A complete convex height proof does not authorize the larger
                # outer ball. Its foreground, finite root and height are fresh.
                height = None
                if ball_gap <= 0 and self.target_front_model.get("height_layers"):
                    height = height_certificate(sphere)
                    if height is not None:
                        ball_gap = height.margin(patch)
                if ball_gap <= 0:
                    return None
                count_query(center, domain_radius, (cell.shape, cell.path, "coupled_outer_ball"))
                support = self.workspace.query_background(
                    center[None],
                    np.array([domain_radius]),
                    current_foreground_margin_m=ball_gap,
                    cover_ids=[(cell.shape, cell.path, "coupled_outer_ball")],
                    constructive=True,
                )
                gap = ball_gap
                if support.collision_clearance_m is None:
                    return None
                diagnostics["coupled_outer_ball_proofs"] = (
                    diagnostics.get("coupled_outer_ball_proofs", 0) + 1
                )
            if material_box is not None:
                material_box_by_sphere[sphere] = material_box
                diagnostics["finite_material_box_proofs"] = (
                    diagnostics.get("finite_material_box_proofs", 0) + 1
                )
            if height is not None:
                height_by_sphere[sphere] = height
                diagnostics["finite_height_front_proofs"] = (
                    diagnostics.get("finite_height_front_proofs", 0) + 1
                )
            if localized:
                relief_by_sphere.add(sphere)
                diagnostics["localized_coupled_front_proofs"] = (
                    diagnostics.get("localized_coupled_front_proofs", 0) + 1
                )
            return [(support.collision_clearance_m, gap, local_lever, sphere)]

        while pending:
            cell = pending.pop()
            base_center, base_radius = ball(cell)
            link = self.model.shapes[cell.shape]["link"]
            extra = self.config["robot_model_bound_m"]
            if "JAW" in link or "FINGER" in link:
                extra += self.config["closed_jaw_bound_m"]
            center, radius = base_center, base_radius + self.shape_stop[cell.shape] + extra
            support, gap, local_lever = query(center, radius, (cell.shape, cell.path, "ball"))
            proofs = None
            # The radial and directional stop certificates independently cover
            # every physical point. Prove current foreground with the radial
            # cover, and background with the complete tighter oriented box.
            foreground = foreground_by_key.get((cell.shape, cell.path, "ball"))
            if (
                support.collision_clearance_m is None
                and self.background_mode
                and self.stop_boxes is not None
                and foreground is not None
                and foreground > 0
            ):
                _, motion_radius = self.model.world_ball(cell, matrices, arm_travel)
                motion_radius -= np.linalg.norm(cell.upper - cell.lower) / 2
                rotation_error = (
                    2 * self.shape_stop[cell.shape] * np.sin(min(control_angle, np.pi) / 2)
                )
                lo, hi = self.stop_boxes
                corners = np.array(list(product((False, True), repeat=3)))
                local = np.where(corners, cell.upper + hi[cell.shape], cell.lower + lo[cell.shape])
                world = local @ matrices[link][:3, :3].T + matrices[link][:3, 3]
                box_support = self.workspace.query_convex_background(
                    world,
                    float(motion_radius + extra + rotation_error),
                    current_foreground_margin_m=foreground,
                    cover_id=(cell.shape, cell.path, "box"),
                )
                if box_support.collision_clearance_m is not None:
                    support = box_support
                    diagnostics["complete_box_proofs"] = (
                        diagnostics.get("complete_box_proofs", 0) + 1
                    )
            if (
                support.collision_clearance_m is None
                and self.background_mode
                and self.stop_boxes is not None
            ):
                proofs = coupled_proof(cell, extra)
            if proofs is not None:
                diagnostics["coupled_convex_proofs"] = (
                    diagnostics.get("coupled_convex_proofs", 0) + 1
                )
            elif support.collision_clearance_m is not None:
                # Tighten empty ball corners while an unloaded proof is still
                # possible. A previously accepted nonpositive gap already fixes
                # this proposal to the finite-material contact branch. Further
                # normal-only refinement cannot restore whole-robot separation;
                # each remaining parent still needs its complete scene/stop proof.
                children = (
                    self.model.refine_normal_cover(
                        cell,
                        matrices,
                        normal,
                        refinement_margin.get((cell.shape, cell.path, "ball"), gap),
                        self.config["minimum_cell_m"],
                    )
                    if separation > 0
                    else ()
                )
                if children:
                    pending.extend(children)
                    continue
                proofs = [
                    (support.collision_clearance_m, gap, local_lever, (*center.tolist(), radius))
                ]
            elif np.max(cell.upper - cell.lower) > self.config["minimum_cell_m"]:
                pending.extend(self.model.subdivide(cell))
                continue
            elif self.stop_boxes is not None:
                # Both stop certificates cover the complete physical domain.
                # Their intersection is covered without shrinking either model.
                # Stop axes belong to stop onset, AFTER this control interval.
                # Spend all possible intervening link rotation explicitly.
                rotation_reserve = (
                    2 * self.shape_stop[cell.shape] * np.sin(min(control_angle, np.pi) / 2)
                )
                proofs = []

                def certify(
                    offset,
                    stop_radius,
                    path,
                    *,
                    base_center=base_center,
                    base_radius=base_radius,
                    link=link,
                    extra=extra,
                    rotation_reserve=rotation_reserve,
                    cell=cell,
                    proofs=proofs,
                ):
                    nonlocal center, radius, support, directional
                    center = base_center + matrices[link][:3, :3] @ offset
                    radius = base_radius + stop_radius + extra + rotation_reserve
                    support, gap, local_lever = query(
                        center,
                        radius,
                        (cell.shape, cell.path, "box", path),
                        constructive=stop_radius <= self.config["stop_cover_radius_m"],
                    )
                    directional += 1
                    if support.collision_clearance_m is None:
                        return False
                    proofs.append(
                        (
                            support.collision_clearance_m,
                            gap,
                            local_lever,
                            (*center.tolist(), radius),
                        )
                    )
                    return True

                lower, upper = self.stop_boxes
                complete = stop_box_cover(
                    lower[cell.shape],
                    upper[cell.shape],
                    self.shape_stop[cell.shape],
                    self.config["stop_cover_radius_m"],
                    certify=certify,
                )
                if complete is None:
                    proofs = None
            if proofs is None:
                diagnostics.update(
                    unsupported_link=link,
                    unsupported_shape=cell.shape,
                    unsupported_cell_lower_m=cell.lower.tolist(),
                    unsupported_cell_upper_m=cell.upper.tolist(),
                    unsupported_base_center=base_center.tolist(),
                    unsupported_base_radius_m=base_radius,
                    unsupported_center=center.tolist(),
                    unsupported_radius_m=radius,
                    occupied=support.occupied,
                    unknown=support.unknown_in_envelope,
                    robot_cover_queries=checked,
                    directional_stop_queries=directional,
                )
                raise ValueError("unsupported_actual_robot_sweep_and_stop")
            for margin, gap, local_lever, sphere in proofs:
                if sphere in relief_by_sphere:
                    relief_spheres.append(sphere)
                    relief_boxes.append(spatial_box(cell, extra))
                if sphere in height_by_sphere:
                    height_certificates.append(height_by_sphere[sphere])
                if gap <= 0 and self.background_mode and cover is not None:
                    # Every other physical volume has a complete separation
                    # proof. Retain ALL potentially contacting volumes for
                    # finite support and fresh receipt revalidation.
                    box = material_box_by_sphere.get(sphere)
                    material_certificate((sphere,), (box,)).require(patch)
                    material_spheres.append(sphere)
                    material_boxes.append(box)
                normal_spheres.append(sphere)
                normal_margins.append(float(gap))
                free_margin = min(free_margin, margin)
                separation = min(separation, gap)
                if gap <= 0 and nonseparated_cell is None:
                    nonseparated_cell = cell
                # Robot stopping travel is already inside each proved volume.
                # Also pay target translation/normal growth through the entire
                # stop, beyond the control-interval growth paid in query().
                contact_free_stop_margin = min(
                    contact_free_stop_margin,
                    gap
                    - self.config["stop_duration_s"]
                    * (
                        self.config["relative_speed_bound_m_s"]
                        + local_lever * self.config["material_angular_speed_rad_s"]
                    ),
                )
                lever = max(lever, local_lever)
            covered.append(cell)
        self.cells = tuple(covered)
        if nonseparated_cell is not None:
            # Retain this fine cell as a traversal hint, but forget unrelated
            # old normal-only subdivisions. Roots plus the siblings along its
            # path still cover every physical shape without overlapping cells.
            # Every new volume needs fresh scene, motion and stop proofs; if
            # separation returns, the ordinary normal refinement runs again.
            pending_cells = list(self.model.cells())
            parent = pending_cells.pop(nonseparated_cell.shape)
            for octant in nonseparated_cell.path:
                children = self.model.subdivide(parent)
                parent = next(child for child in children if child.path[-1] == octant)
                pending_cells.extend(child for child in children if child is not parent)
            self.cells = (*pending_cells, nonseparated_cell)
        diagnostics.update(
            robot_cells=len(covered),
            retained_robot_cells=len(self.cells),
            robot_cover_queries=checked,
            directional_stop_queries=directional,
            sweep_margin_m=float(free_margin),
            current_material_separation_margin_m=float(separation),
        )
        diagnostics["contact_free_stop_margin_m"] = float(contact_free_stop_margin)
        diagnostics["future_stop_force_domain_n"] = self.config["stop_force_domain_n"]
        # Check the loaded calibration across the upcoming motion and stop.
        # Joint position support can use the direction measured by each encoder.
        motion_q_lower, motion_q_upper = motion_stop_position_bounds(
            np.array([positions[name] for name in ARM_JOINTS]),
            dq,
            io.dt,
            self.acceleration,
            self.stop,
        )
        try:
            self.load_calibration.require_position_motion_support(
                motion_q_lower,
                contact_free_stop_margin_m=contact_free_stop_margin,
                motion_q_upper=motion_q_upper,
                force_upper_n=self.config["stop_force_domain_n"],
            )
        except ValueError:
            diagnostics.update(
                motion_joint_lower_rad=motion_q_lower.tolist(),
                motion_joint_upper_rad=motion_q_upper.tolist(),
                main_load_q_min_rad=list(self.load_calibration.q_min),
                main_load_q_max_rad=list(self.load_calibration.q_max),
                position_tolerance_rad=self.load_calibration.position_tolerance_rad,
                joint_stop_bound_rad=self.stop.tolist(),
                motion_acceleration_bound_rad_s2=self.acceleration.tolist(),
                required_contact_free_stop_margin_m=0.0,
                numerical_tolerance_m=0.0,
            )
            raise
        loaded = bool(separation <= 0)
        support = FieldSupport(now, now, now, observation.generation, *self.config["camera_bound"])
        limits = ActionLimits(
            io.dt,
            0.02,
            1.2,
            3.0,
            ROBOT_POSITION_RESPONSE_BOUND_M,
            0.04,
            self.config["relative_speed_bound_m_s"],
            0.02,
        )
        fingers = (None, None)
        if loaded:
            surface = candidate.local_surface or candidate.surface
            clearances = []
            for pose in poses:
                projected = type(tool)(
                    pose.origin + normal * ((patch.world_pose.origin - pose.origin) @ normal),
                    pose.rot,
                )
                original = candidate.initial_world @ np.linalg.inv(pose_matrix(patch.world_pose))
                original = original @ pose_matrix(projected)
                clearances.append(
                    (
                        cover.query(object_frame(original), self.faces)
                        if cover is not None
                        else footprint_support(
                            surface, object_frame(original), self.faces, self.provider.config
                        )
                    ).finger_clearance_m
                )
            fingers = tuple(
                None if any(c[j] is None for c in clearances) else min(c[j] for c in clearances)
                for j in range(2)
            )
        proposal = ActionProposal(
            "policy",
            self.space,
            np.asarray(row).copy(),
            np.array([now, now + io.dt]),
            poses,
            observation.estimate.local.selection.selection_id,
            loaded,
        )
        evidence = LocalActionSupport(
            support,
            poses,
            fingers,
            None,
            False,
            # Material motion over this interval uses its existing measured
            # rate envelope. The 13 mm / 0.04 rad limits above describe ROBOT
            # tracking response and are not a second material response source.
            self.config["relative_speed_bound_m_s"] * io.dt,
            self.config["material_angular_speed_rad_s"] * io.dt,
            max(np.linalg.norm(f, axis=1).max() for f in self.faces),
            geometry_position_prepaid_m=self.provider.config["plane_tolerance_m"],
            swept_collision_margin_m=min(float(free_margin), self_margin),
            unloaded_separation_margin_m=None if loaded else float(separation),
            unloaded_normal_lever_m=None if loaded else lever,
            unloaded_temporal_bound_m_rad=None if loaded else (temporal_p, temporal_a),
            unloaded_normal_spheres=tuple(normal_spheres)
            if not loaded and patch.normal_uncertainty_sources
            else (),
            unloaded_normal_margins_m=tuple(normal_margins)
            if not loaded and patch.normal_uncertainty_sources
            else (),
            material_normal_range_m=normal_range,
            target_relief_exclusion=relief_certificate(relief_spheres, relief_boxes)
            if relief_spheres
            else None,
            target_height_exclusions=tuple(height_certificates),
            distal_interval_growth_m=tuple(distal_growth),
            material_motion_support=material_certificate(material_spheres, material_boxes)
            if material_spheres
            else None,
        )
        return admit_local_action(
            observation.estimate, proposal, evidence, limits, now, generation=observation.generation
        )


def loaded_observation_recipe(recipe, preroll_s, *, acquisition=None):
    """Schedule actual views/pre-roll while retaining the independent workspace recipe."""
    from alexdoor_xas.perception.inspection import acquisition_inspection
    from alexdoor_xas.perception.provider import PrototypeRecipe

    if preroll_s is None and acquisition is None:
        return recipe
    config = recipe.config
    config["inspection"] = acquisition_inspection(config["inspection"], acquisition)
    if preroll_s is not None:
        count = len(config["inspection"]["sample_times_s"])
        first, last = 0.1, float(preroll_s) - 0.2
        if count < 2 or not np.isfinite(last) or last - first < (count - 1) * 0.1 - 1e-9:
            raise ValueError("Loaded pre-roll needs all inspection captures plus fresh tracking")
        neck = config["inspection"]["waypoints"][-1][1:]
        config["inspection"]["waypoints"] = [[0.0, *neck], [float(preroll_s), *neck]]
        config["inspection"]["sample_times_s"] = np.linspace(first, last, count).tolist()
    return PrototypeRecipe(json.dumps(config, sort_keys=True, allow_nan=False))


def live_observation_binding(binding, recipe):
    """Bind actual acquisition; the independent workspace retains its own recipe."""
    from alexdoor_xas.policies.common.b1_contract import PilotBinding

    inspection = recipe.config["inspection"]
    if inspection == binding.config["inspection"]:
        return binding
    if not isinstance(binding, PilotBinding):
        raise ValueError("Changed acquisition requires an explicit pilot binding")
    from alexdoor_xas.perception.inspection import acquisition_inspection

    acquisition_inspection(binding.config["inspection"], inspection)
    payload = binding.to_dict()
    payload["config"]["inspection"] = inspection
    return PilotBinding.from_dict(payload)


def observed_pilot_runtime(
    env, binding, robot_asset, setup, config_path, output, action_space, *, initialization_s=None
):
    """Build real sensing/load/contact/control inputs from a measured recipe."""
    from alexdoor_xas.perception.contact import ContactMonitorConfig, ObservedContactMonitor
    from alexdoor_xas.perception.load import LoadCalibration, PurdueLoadSource
    from alexdoor_xas.perception.provider import PrototypeRecipe, load_recipe
    from alexdoor_xas.perception.session import session_provider
    from alexdoor_xas.policies.encoding import RGBDEncoder
    from alexdoor_xas.policies.observations import B1Observer
    from alexdoor_xas.policies.purdue import PurdueFK, PurdueIO
    from alexdoor_xas.recording.b1_runtime import camera_calibration

    config = json.loads(Path(config_path).read_text())
    model_root = Path(config["perception_models"])
    if not model_root.is_dir():
        raise FileNotFoundError(f"Missing observed pilot perception model directory: {model_root}")
    if "stop_stiffness" in config and not np.array_equal(
        config["stop_stiffness"], env.cfg.stop_stiffness
    ):
        raise ValueError("stop_controller_calibration_mismatch")
    calibration = camera_calibration(env)
    recipe = load_recipe(config["geometry_recipe"], Path(__file__).resolve().parents[3])
    if getattr(env.cfg, "measure_surface_components", False):
        recipe = PrototypeRecipe(json.dumps({**recipe.config, "measure_surface_components": True}))
    load_calibration = LoadCalibration(**json.loads(Path(config["load_calibration"]).read_text()))
    if load_calibration.verified is not True or load_calibration.stop_verified is not True:
        raise ValueError("unverified_robot_load_or_stop_recipe")
    stopped_response = config.get("stopped_residual_response", False)
    if type(stopped_response) is not bool:
        raise ValueError("invalid_stopped_residual_response_flag")
    if stopped_response:
        from alexdoor_xas.perception.stopped_response import CausalResidualStopController

        if not 0 < config["stop_force_domain_n"] <= 10:
            raise ValueError("unqualified_stopped_response_force_domain")
        env.stop_response = CausalResidualStopController(load_calibration)
    else:
        env.stop_response = None
    robot = RobotGeometry(env.robot_urdf_path, ARM_JOINTS)
    fk = PurdueFK(env.robot_urdf_path, str(env.device))
    faces = derive_push_geometry(env.robot_urdf_path).contact_covers()

    def exclude_robot(sensor, raw):
        if float(sensor["time_s"]) != float(env.capture.sample.time_s):
            raise ValueError("unsynchronized_full_robot_geometry_capture")
        positions = dict(
            zip(env.robot.joint_names, array(env.robot.data.joint_pos)[0], strict=True)
        )
        return robot.occluded_pixels(
            dict(sensor, depth_m=raw["depth_m"], valid_depth=raw["valid_depth"]),
            positions,
            calibration["root_world"],
            config["camera_bound"],
        )

    live_recipe = loaded_observation_recipe(
        recipe, initialization_s, acquisition=config.get("inspection_acquisition")
    )
    live_binding = live_observation_binding(binding, live_recipe)
    if initialization_s is not None:
        (Path(output) / "observed-initialization.json").write_text(
            json.dumps(
                dict(
                    scope="fresh_loaded_state_acquisition_only",
                    workspace_sample_times_s=recipe.config["inspection"]["sample_times_s"],
                    live_sample_times_s=live_recipe.config["inspection"]["sample_times_s"],
                    live_waypoints=live_recipe.config["inspection"]["waypoints"],
                    limits_and_calibration_unchanged=True,
                ),
                indent=2,
            )
            + "\n"
        )
    reserve = (
        np.asarray(config["stop_joint_bound_rad"])
        + setup.max_joint_speed * env.step_dt
        + 0.5 * np.asarray(config["acceleration_max_rad_s2"]) * env.step_dt**2
    )
    planning_bounds = (
        np.asarray(load_calibration.q_min) + reserve,
        np.asarray(load_calibration.q_max) - reserve,
    )

    def rank_contact_points(points, rotation, measured_q):
        order = fk.chain.rank_contact_points(
            points, rotation, measured_q, calibration["root_world"], planning_bounds, setup
        )
        # Retain the actual observed IK problem so an empty feasible set can
        # be investigated without repeating a rendered inspection.
        sample = Path(output) / "initial-joint-reachability.npz"
        if not sample.exists():
            np.savez_compressed(
                sample,
                points=points,
                rotation=rotation,
                measured_q=measured_q,
                root_world=calibration["root_world"],
                bounds=planning_bounds,
                order=order,
            )
        return order

    geometry_clock = config.get("geometry_clock", "synchronous_simulation")
    if geometry_clock not in ("synchronous_simulation", "measured_processing_delay"):
        raise ValueError("invalid_geometry_clock")
    synchronous = geometry_clock == "synchronous_simulation"
    period = config.get("geometry_inference_period_s", 0.1)
    contact_period = config.get("contact_geometry_inference_period_s")
    if contact_period is not None and not (
        np.isfinite(contact_period) and env.step_dt <= contact_period <= period
    ):
        raise ValueError("Invalid contact geometry inference period")
    geometry = session_provider(
        live_recipe,
        model_root,
        calibration,
        Path(output) / "perception",
        replay=False,
        # In delay mode the native queue schedules publication from the
        # simulated dispatch time plus measured worker and adapter wall time.
        clock=(lambda: float(env.capture.sample.time_s)) if synchronous else None,
        synchronous_simulation=synchronous,
        inference_period_s=period,
        inspection_samples_only=True,
        preserve_inspection_samples=not synchronous,
        preload=False,
        # Single-run CLI: clear state without loading an unused next episode.
        preload_on_reset=False,
        tool_fk=fk,
        rank_contact_points=rank_contact_points,
        distal_faces=faces,
        calibration_bound=tuple(config["camera_bound"]),
        relative_speed_bound=(
            config["relative_speed_bound_m_s"],
            config["material_angular_speed_rad_s"],
        ),
        geometry_filter=exclude_robot,
        frame_transport=config.get("frame_transport", False),
        local_selection_source="policy",
    )
    observer = B1Observer(geometry, live_binding, encoder=RGBDEncoder(live_binding))
    contact = ObservedContactMonitor(ContactMonitorConfig(**config["contact_monitor"]), faces)
    measured_load = PurdueLoadSource(
        load_calibration, normal_angular_speed_rad_s=config["material_angular_speed_rad_s"]
    )
    load_log = (Path(output) / "operational-load.jsonl").open("x")

    def load_source(io, feedback):
        try:
            load = measured_load(io, feedback)
        except ValueError as error:
            load_log.write(
                json.dumps(
                    dict(
                        time_s=feedback.timestamp_s,
                        reason=str(error),
                        decision=getattr(error, "decision", None),
                    ),
                    allow_nan=False,
                )
                + "\n"
            )
            load_log.flush()
            raise
        load_log.write(
            json.dumps(
                dict(
                    time_s=feedback.timestamp_s,
                    available_s=feedback.available_s,
                    force_upper_n=load.force_upper_n,
                    normal_lower_n=load.normal_lower_n,
                    interval_normal_estimate_n=load.interval_normal_estimate_n,
                    normal_samples=load.normal_samples,
                    position_halo=load.position_halo,
                    stop_force_limit_n=config["stop_force_domain_n"],
                    model_verified=load.model_verified,
                    stop_verified=load.stop_verified,
                )
            )
            + "\n"
        )
        load_log.flush()
        if load.force_upper_n > config["stop_force_domain_n"]:
            raise ValueError("outside_verified_robot_stop_load_domain")
        return load

    io = PurdueIO(
        env,
        binding=live_binding,
        robot_asset=robot_asset,
        setup=setup,
        observed_provider=geometry,
        load_source=load_source,
        contact_monitor=contact,
    )
    from dataclasses import asdict

    contact_log = (Path(output) / "operational-contact.jsonl").open("x")

    fast_geometry_states = (
        ("contact", "unloading") if config.get("track_unloading_at_contact_rate") else ("contact",)
    )

    def record_contact(evidence):
        if contact_period is not None:
            geometry.inference_period_s = (
                contact_period if evidence.status in fast_geometry_states else period
            )
        contact_log.write(json.dumps(asdict(evidence), allow_nan=False) + "\n")
        contact_log.flush()

    io.safety.checks.on_contact_evidence = record_contact
    motion = PilotMotionEvidence(
        io,
        geometry,
        action_space,
        recipe,
        config,
        Path(output) / "operational-admission.jsonl",
        load_calibration=load_calibration,
    )
    motion.planning_bounds = planning_bounds
    return observer, io, geometry, motion, load_log, contact_log
