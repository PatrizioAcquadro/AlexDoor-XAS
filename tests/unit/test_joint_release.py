import json
from types import SimpleNamespace

import numpy as np
import pytest

from alexdoor_xas.assets.purdue import ARM_JOINTS
from alexdoor_xas.policies.joint_release import JointRelease


def test_release_continues_through_first_observed_clearance_and_holds_the_learned_endpoint(
    tmp_path,
):
    axis = [1.0, 0, 0, 0, 0, 0, 0]
    model = dict(
        joint_names=ARM_JOINTS,
        progress_axis=axis,
        progress_rad=[0, 0.5],
        target_velocity_rad_s=[axis, axis],
    )
    checkpoint = tmp_path / "release.json"
    checkpoint.write_text(json.dumps(model))
    policy = JointRelease(checkpoint)
    ack = np.full(7, 0.2)
    contact = SimpleNamespace(status="contact", time_s=1.0)
    io = SimpleNamespace(
        dt=0.1,
        delivered_arm_target=lambda: ack,
        safety=SimpleNamespace(
            checks=SimpleNamespace(contact_monitor=SimpleNamespace(result=contact))
        ),
    )
    binding = SimpleNamespace(obs_dim=18, config={"visual_dims": (0, 0)})
    observation = SimpleNamespace(time_s=1.0, features=np.zeros(18))
    opening = SimpleNamespace(held=False, last_time=1.0, separated_at=None)
    assert policy.action(observation, opening, io, binding) is None
    opening.held = True
    np.testing.assert_allclose(
        policy.action(observation, opening, io, binding), ack + 0.1 * np.array(axis)
    )
    contact.status = "separated"
    opening.separated_at = 1.0
    ack[0] += 0.2
    np.testing.assert_allclose(
        policy.action(observation, opening, io, binding), ack + 0.1 * np.array(axis)
    )
    assert policy.park is None
    opening.separated_at = None
    ack[0] += 0.28
    park = ack + 0.02 * np.array(axis)
    np.testing.assert_allclose(policy.action(observation, opening, io, binding), park)
    assert policy.parked_s == observation.time_s
    ack[:] = 0.4
    observation.features[:7] = 0.3
    np.testing.assert_allclose(policy.action(observation, opening, io, binding), park - 0.3)
    contact.time_s = 0.99
    with pytest.raises(ValueError, match="current contact"):
        policy.action(observation, opening, io, binding)
    policy.reset()
    assert policy.park is None and policy.started_s is None
