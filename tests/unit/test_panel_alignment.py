import numpy as np

from alexdoor_xas.policies.panel_alignment import aligned_joint_target


def test_alignment_preserves_translation_and_spin_within_joint_rate_limits():
    jac = np.eye(6, 7)
    target = np.zeros(7)
    axis = np.array([1.0, 0.0, 0.0])
    normal = np.array([np.cos(0.1), np.sin(0.1), 0.0])
    limit = np.full(7, 0.01)
    corrected = aligned_joint_target(target, jac, axis, axis, normal, 0.02, 0.05, -limit, limit)
    np.testing.assert_allclose(corrected, [0, 0, 0, 0, 0, 0.01, 0])
    np.testing.assert_array_equal(
        aligned_joint_target(target, jac, axis, axis, normal, 0.11, 0.05, -limit, limit), target
    )
    # The learner already reduced the resolved tilt faster than the servo requests.
    prior = np.array([np.cos(-0.1), np.sin(-0.1), 0.0])
    np.testing.assert_array_equal(
        aligned_joint_target(target, jac, axis, prior, normal, 0.02, 0.05, -limit, limit), target
    )
