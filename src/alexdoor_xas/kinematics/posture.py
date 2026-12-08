"""Coupled seven-joint posture preference with measured margins and bounded targets."""

import math

import torch


@torch.inference_mode()
def pace_position_tracking(
    chain,
    q,
    predicted_q,
    previous,
    delta,
    limits,
    rates,
    dt,
    bound,
    replan_ticks,
    *,
    forecast_history=(),
    allow_stalled_wrist=False,
):
    """Back off the joint setpoint until its FK is within reach of the next measured pose."""
    from alexdoor_xas.kinematics.pose_control import bounded_joint_step

    def reachable(request):
        target, _ = bounded_joint_step(request[None], q[None], limits, rates, dt, previous[None])
        return target[0]

    target = reachable(delta)
    # Keep as much of the learned increment as possible. If the last target is
    # already too far away, move it back toward the encoder forecast at servo rates.
    fraction = torch.linspace(0, 1, 9, device=q.device, dtype=q.dtype)[:, None]
    forward = torch.lerp(target, previous, fraction)
    recovery = torch.lerp(previous, reachable(predicted_q - q), fraction[1:])
    candidates = torch.cat((forward, recovery))
    inputs = [q[None], predicted_q[None], candidates]
    if len(forecast_history):
        # Past pairs contain a one-tick encoder forecast and the subsequently
        # measured joints. Use the same tool FK for planning and its residual.
        inputs.append(
            torch.as_tensor(forecast_history, device=q.device, dtype=q.dtype).reshape(-1, 7)
        )
    poses, _ = chain.forward(torch.cat(inputs), with_jacobian=False)
    current_position, forecast_position = poses[:2, :3, 3]
    candidate_positions = poses[2 : 2 + len(candidates), :3, 3]
    response_bound = bound
    if len(forecast_history):
        pairs = poses[2 + len(candidates) :, :3, 3].reshape(-1, 2, 3)
        miss = (pairs[:, 0] - pairs[:, 1]).norm(dim=1).max()
        bound = (bound - miss).clamp_min(0)
    # Spend the remaining tracking range over the learned command horizon.
    # Constant elastic deflection can follow the moving panel at full speed.
    current_error = (current_position - candidate_positions[len(forward) - 1]).norm()
    allowance = (current_error + (bound - current_error) / replan_ticks).clamp(max=bound)
    errors = (candidate_positions - forecast_position).norm(dim=1)
    if not torch.isfinite(errors).all() or not torch.isfinite(allowance):
        raise ValueError("Non-finite loaded tracking forecast")
    excess = errors - allowance
    if allow_stalled_wrist:
        # Under load the wrist may make less progress than its velocity predicts.
        # Use the original response bound for the stationary endpoint.
        stationary = (candidate_positions - current_position).norm(dim=1)
        excess = torch.maximum(excess, stationary - response_bound)
    inside = torch.where(excess <= 0)[0]
    chosen = int(inside[0] if len(inside) else excess.argmin())
    # Preserve the original request exactly when the actuator already bounds it.
    return delta if chosen == 0 else candidates[chosen] - q


def joint_command_position_response(
    mass, basis, passive_damping, stiffness, damping, arm_ids, physics_dt, substeps
):
    """Fixed-geometry position derivative, including armature and mimic constraints.

    Callers include motor armature in mass. Explicit actuator damping and native
    passive damping are distinct. This approximate response guides preference;
    it does not certify a future state or use external-force truth.
    """
    reduced = basis.T @ mass @ basis + physics_dt * (basis.T @ torch.diag(passive_damping) @ basis)
    inverse_rhs = torch.linalg.solve(reduced, basis.T.expand(*mass.shape[:-2], -1, -1))
    momentum_response = (basis @ inverse_rhs) @ mass
    effort_response = physics_dt * (basis @ inverse_rhs)
    injection = torch.diag(stiffness)[:, arm_ids]
    position = torch.zeros(
        (*mass.shape[:-2], len(stiffness), len(arm_ids)), device=mass.device, dtype=mass.dtype
    )
    velocity = torch.zeros_like(position)
    for _ in range(substeps):
        velocity = momentum_response @ velocity + effort_response @ (
            injection - stiffness[:, None] * position - damping[:, None] * velocity
        )
        position = position + physics_dt * velocity
    return position[..., arm_ids, :]


def _maximize_worst_margin(intercept, slope, lower, upper):
    """Maximize a concave piecewise-affine score on one bounded coordinate."""
    pairs = torch.triu_indices(
        intercept.shape[-1], intercept.shape[-1], offset=1, device=intercept.device
    )
    denominator = slope[..., pairs[0]] - slope[..., pairs[1]]
    nonzero = denominator != 0
    crossings = (intercept[..., pairs[1]] - intercept[..., pairs[0]]) / torch.where(
        nonzero, denominator, torch.ones_like(denominator)
    )
    valid = nonzero & (crossings >= lower[..., None]) & (crossings <= upper[..., None])
    crossings = torch.where(valid, crossings, torch.zeros_like(crossings))
    candidates = torch.cat(
        (lower[..., None], upper[..., None], torch.zeros_like(lower[..., None]), crossings), -1
    )
    scores = (intercept[..., :, None] + slope[..., :, None] * candidates[..., None, :]).amin(-2)
    maximum = scores.amax(-1, keepdim=True)
    distance = torch.where(
        scores == maximum, abs(candidates), torch.full_like(candidates, torch.inf)
    )
    chosen = distance.argmin(-1, keepdim=True)
    return candidates.gather(-1, chosen).squeeze(-1), maximum.squeeze(-1)


def coupled_margin_preference(
    jacobian,
    positions,
    measured_velocity,
    primary_target,
    previous_target,
    limits,
    velocities,
    dt,
    support,
    stopping_reserve,
    position_response,
    gain,
):
    """Choose a soft all-face preference inside the primary command's residual bounds.

    The target correction stays in the kinematic Jacobian nullspace, as in the
    existing controller. Actual four-substep response is used for its margin
    score; target-null and measured-motion-null are not equated. Current measured
    motion supplies the soft forecast. No fixture force or future sensor input.
    The preference uses the measured velocity allowance once. Penalizing the
    proposed endpoint speed again can make inward motion no better than rest.
    Stopping reserve excludes velocity, which is paid once in the score below.
    Approximate score infeasibility never becomes a new admission refusal.
    """
    if not math.isfinite(gain) or gain < 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("invalid_posture_preference_gain_or_dt")
    if gain == 0:
        return primary_target.clone(), dict(disabled=True)
    dtype = primary_target.dtype
    # Preserve the already bounded primary, including its existing float32 rate
    # representation. A posture correction cannot extend that accepted extent.
    hard_lower = torch.maximum(
        limits[..., 0], torch.minimum(previous_target - velocities * dt, primary_target)
    )
    hard_upper = torch.minimum(
        limits[..., 1], torch.maximum(previous_target + velocities * dt, primary_target)
    )
    values = [
        jacobian,
        positions,
        measured_velocity,
        primary_target,
        previous_target,
        support,
        stopping_reserve,
        position_response,
    ]
    if not all(bool(torch.isfinite(v).all()) for v in (*values, limits, velocities)):
        raise ValueError("invalid_posture_preference_input")
    if bool(((primary_target < hard_lower) | (primary_target > hard_upper)).any()):
        raise ValueError("primary_target_outside_original_bounds")
    J, q, v, primary, previous, bounds, reserve, X = [v.to(torch.float64) for v in values]
    hard_lower, hard_upper = hard_lower.to(torch.float64), hard_upper.to(torch.float64)
    widths = bounds[..., 1] - bounds[..., 0]
    if bool((widths <= 0).any()) or bool((reserve < 0).any()):
        raise ValueError("invalid_posture_support")
    _, _, vh = torch.linalg.svd(J, full_matrices=True)
    direction = vh[..., -1, :]
    moving_position = (X @ direction.unsqueeze(-1)).squeeze(-1)
    delta_primary = primary - previous
    q0 = q + (X @ delta_primary.unsqueeze(-1)).squeeze(-1)
    allowance = reserve + dt * abs(v)
    # This soft score starts at the same measured box as original admission.
    # The primary command's differential response is included, without treating
    # a model position or counterfactual velocity as a new safety certificate.
    intercept = torch.cat(
        ((q0 - bounds[..., 0] - allowance) / widths, (bounds[..., 1] - q0 - allowance) / widths), -1
    )
    slope = torch.cat((moving_position / widths, -moving_position / widths), -1)
    nonzero = direction != 0
    safe = torch.where(nonzero, direction, torch.ones_like(direction))
    a, b = (hard_lower - primary) / safe, (hard_upper - primary) / safe
    lower = torch.where(nonzero, torch.minimum(a, b), -torch.inf).amax(-1)
    upper = torch.where(nonzero, torch.maximum(a, b), torch.inf).amin(-1)
    coordinate, optimum = _maximize_worst_margin(intercept, slope, lower, upper)
    coordinate = coordinate * min(1.0, gain * dt)
    target = (primary + direction * coordinate[..., None]).to(dtype)
    target = torch.maximum(torch.minimum(target, hard_upper.to(dtype)), hard_lower.to(dtype))
    # Quantization may turn a mathematically flat preference into a worse one.
    # Falling back to the already bounded primary is preference-only, no refusal.
    correction = target.to(torch.float64) - primary
    q1 = q0 + (X @ correction.unsqueeze(-1)).squeeze(-1)
    before = intercept.amin(-1)
    after = torch.minimum(
        (q1 - bounds[..., 0] - allowance) / widths, (bounds[..., 1] - q1 - allowance) / widths
    ).amin(-1)
    improving = after >= before
    target = torch.where(improving[..., None], target, primary_target)
    after = torch.where(improving, after, before)
    return target, dict(
        score_before=before,
        score_after=after,
        optimum=optimum,
        unrelaxed_coordinate=coordinate / min(1.0, gain * dt),
        kinematic_null_direction=direction,
        physical_response_direction=moving_position,
        predicted_score_is_not_an_admission_gate=True,
    )


def loaded_setpoint_step_bounds(
    q, previous, lower, upper, replan_ticks, *, projected_position=None, max_step=None
):
    """Pace setpoints against loaded travel, optionally restoring measured excursions."""
    import numpy as np

    if replan_ticks < 1:
        raise ValueError("The push replan horizon must be positive")
    down = np.minimum(lower - np.minimum(q, previous), 0.0) / replan_ticks
    up = np.maximum(upper - np.maximum(q, previous), 0.0) / replan_ticks
    if projected_position is not None:
        if max_step is None or not np.isfinite(max_step) or max_step <= 0:
            raise ValueError("Loaded position recovery needs a positive joint step limit")
        # Credit a measured return already underway. When a held target still lets
        # the encoder move out, bring back the remaining excursion over one chunk.
        below = np.maximum(lower - np.maximum(q, projected_position), 0.0)
        above = np.maximum(np.minimum(q, projected_position) - upper, 0.0)
        correction = np.clip((below - above) / replan_ticks, -max_step, max_step)
        down = np.where(correction > 0, np.minimum(correction, up), down)
        up = np.where(correction < 0, np.maximum(correction, down), up)
    return previous + down, previous + up


def nullspace_target_in_box(target, direction, lower, upper):
    """Smallest redundant joint displacement that brings the target inside all bounds."""
    import numpy as np

    active = np.abs(direction) > np.finfo(float).eps
    if np.any((~active) & ((target < lower) | (target > upper))) or np.any(lower > upper):
        return target
    if not active.any():
        return target
    a = (lower[active] - target[active]) / direction[active]
    b = (upper[active] - target[active]) / direction[active]
    lo, hi = np.minimum(a, b).max(), np.maximum(a, b).min()
    return target if lo > hi else target + np.clip(0.0, lo, hi) * direction


def compensate_paced_pose(target, paced, lower, upper, jacobian, setup, *, pad=None):
    """Keep paced joints fixed and recover lost tool motion with the remaining joints."""
    import numpy as np
    from scipy.optimize import lsq_linear

    free = (target == paced) & (lower <= paced) & (paced <= upper) & (lower < upper)
    if not free.any() or np.array_equal(target, paced):
        return paced
    # Match position and orientation in proportion to their task tolerances.
    task = jacobian.copy()
    if pad is not None:
        lever, tool_axis = pad
        # A flat loaded pad needs three fingertip velocities and two axis-tilt
        # velocities. With two constrained joints, keeping the sixth (roll)
        # can sacrifice both contact travel and alignment.
        task[:3] += np.cross(jacobian[3:].T, lever).T
        task[3:] -= np.outer(tool_axis, tool_axis @ jacobian[3:])
    task[3:] *= setup.position_tolerance / setup.orientation_tolerance
    matrix = np.vstack((task[:, free], setup.ik_damping * np.eye(free.sum())))
    rhs = np.r_[task @ (target - paced), np.zeros(free.sum())]
    bounds = (lower[free] - paced[free], upper[free] - paced[free])
    solution = lsq_linear(matrix, rhs, bounds=bounds, method="bvls")
    if not solution.success:
        return paced
    result = paced.copy()
    result[free] += np.clip(solution.x, *bounds)
    return result
