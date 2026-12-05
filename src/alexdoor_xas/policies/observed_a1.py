"""Causal A1 task observations shared by the demonstrator and learned runner."""

from collections import deque

import numpy as np

from alexdoor_xas.perception.contracts import validate_local_contact
from alexdoor_xas.qualification.synthetic_probe import hold_entry_angle, retained_opening_ready


class ObservedOpening:
    """Recognize loaded opening, hold, withdrawal and settling using sensor evidence."""

    def __init__(self, setup, control_dt, *, opening_goal_deg=None, hold_ramp_s=0.0):
        self.setup = setup
        self.dt = control_dt
        if opening_goal_deg is not None and not setup.tie_deg < opening_goal_deg < 180:
            raise ValueError("Invalid observed opening goal")
        self.minimum_opening = (
            None if opening_goal_deg is None else np.deg2rad(opening_goal_deg - setup.tie_deg)
        )
        self.hold_entry = (
            None
            if opening_goal_deg is None
            else hold_entry_angle(np.deg2rad(opening_goal_deg), setup, hold_ramp_s)
        )
        self.hold = deque()
        self.tail = deque()
        self.reset()

    def reset(self):
        self.hold.clear()
        self.tail.clear()
        self.identity = self.closed_normal = self.last_time = None
        self.turn_deg = None
        self.held = self.withdrawing = False
        self.separated_at = self.held_tool = None

    def update(self, observation, contact, tool, joint_speed):
        local = observation.estimate.local
        now = observation.time_s
        patch = validate_local_contact(local, now, generation=observation.generation)
        identity = (local.generation, patch.patch_id)
        if self.identity is not None and self.identity != identity:
            raise ValueError("observed_opening_material_changed")
        if self.last_time is not None and abs(now - self.last_time - self.dt) > 1e-8:
            raise ValueError("observed_opening_clock_gap")
        self.last_time = now
        self.identity = identity
        normal = patch.world_pose.rot[:2, 0]
        length = np.linalg.norm(normal)
        if length < 0.5:
            raise ValueError("missing_horizontal_panel_normal")
        normal = normal / length
        if self.closed_normal is None:
            self.closed_normal = normal.copy()
        angle = np.arctan2(
            self.closed_normal[0] * normal[1] - self.closed_normal[1] * normal[0],
            self.closed_normal @ normal,
        )
        self.turn_deg = float(np.rad2deg(abs(angle)))
        if (
            contact is None
            or not np.isfinite(contact.time_s)
            or abs(contact.time_s - now) > 1e-8
            or abs(angle) <= self.setup.orientation_tolerance
            or (self.hold_entry is not None and abs(angle) < self.hold_entry)
            or (
                self.minimum_opening is not None
                and contact.status != "contact"
                and abs(angle) < self.minimum_opening
            )
        ):
            self.hold.clear()
            self.tail.clear()
            self.separated_at = self.held_tool = None
            self.held = self.withdrawing = False
            return False
        if contact.status == "contact":
            self.withdrawing = False
            self.separated_at = None
            self.tail.clear()
            self.hold.append((now, angle))
            while self.hold and now - self.hold[0][0] > self.setup.hold_settle_s + 1e-8:
                self.hold.popleft()
            angles = [a for _, a in self.hold]
            ready = now - self.hold[0][0] >= self.setup.hold_settle_s - self.dt - 1e-8 and np.ptp(
                angles
            ) <= np.deg2rad(self.setup.tie_deg)
            if self.minimum_opening is not None:
                ready = retained_opening_ready(
                    np.abs(angles),
                    self.minimum_opening,
                    self.setup,
                    self.dt,
                    entry_angle=self.hold_entry,
                )
                self.held = ready
            if ready:
                self.held = True
                self.held_tool = tool.origin.copy()
        else:
            self.hold.clear()
        if self.held and contact.status in ("unloading", "separated"):
            retreat = (self.held_tool - tool.origin) @ patch.world_pose.rot[:, 0]
            self.withdrawing |= retreat >= 0.01
        intervals = contact.finger_separation_intervals_m
        if not (
            self.held
            and self.withdrawing
            and contact.status == "separated"
            and len(intervals) == 2
            and min(lo for lo, _ in intervals) >= 0.01
        ):
            self.separated_at = None
            self.tail.clear()
            return False
        self.separated_at = now if self.separated_at is None else self.separated_at
        self.tail.append((now, angle, tool.origin.copy(), float(np.abs(joint_speed).max())))
        window = self.setup.stabilization_window_s
        while self.tail and now - self.tail[0][0] > window + 1e-8:
            self.tail.popleft()
        return bool(
            now - self.separated_at >= self.setup.stabilization_min_s - 1e-8
            and now - self.tail[0][0] >= window - self.dt - 1e-8
            and np.ptp([r[1] for r in self.tail]) <= np.deg2rad(self.setup.tie_deg)
            and np.linalg.norm(np.ptp([r[2] for r in self.tail], axis=0))
            <= self.setup.material_drift_guard_m
            and max(r[3] for r in self.tail) <= self.setup.max_joint_speed * self.dt / window
        )
