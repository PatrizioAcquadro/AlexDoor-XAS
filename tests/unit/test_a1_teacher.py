import numpy as np

from alexdoor_xas.policies.a1_teacher import SensorA1Teacher
from alexdoor_xas.qualification.synthetic_probe import ProbeSetup


def test_bounded_teacher_uses_redundant_joint_at_calibration_edge():
    domain = (-np.ones(7), np.ones(7))
    teacher = SensorA1Teacher(None, None, None, np.eye(4), None, ProbeSetup(), 1 / 60, domain)
    jacobian = np.c_[np.eye(6), np.eye(6)[:, 0]]
    q = np.zeros(7)
    q[0] = 1
    step = teacher.joint_step(jacobian, q, np.eye(6)[0])
    assert abs(step[0]) < 1e-8 and step[-1] > 0
    assert np.max(abs(step)) <= teacher.setup.max_joint_speed * teacher.dt
    assert np.all(q + step <= domain[1])


def test_encoder_drift_backdrives_to_planning_range_under_rate_limit():
    teacher = SensorA1Teacher(
        None, None, None, np.eye(4), None, ProbeSetup(), 1 / 60, (-np.ones(7), np.ones(7))
    )
    limit = teacher.setup.max_joint_speed * teacher.dt
    q = np.zeros(7)
    q[:2] = [1 + limit / 2, -1 - 2 * limit]
    step = teacher.joint_step(np.eye(6, 7), q, np.array([1, -1, 0, 0, 0, 0]))
    np.testing.assert_allclose(step[:2], [-limit / 2, limit])
    assert np.max(np.abs(step)) <= limit
