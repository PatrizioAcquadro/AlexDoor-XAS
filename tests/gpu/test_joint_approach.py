"""The approach aligns measured motion without crossing demonstration boundaries."""

import torch

from alexdoor_xas.policies.joint_approach import ApproachPhaseFilter


def test_phase_filter_uses_sensor_history_and_resets(gpu_models):
    features = torch.tensor([0.0, 1, 2, 3, 10, 11, 12])[:, None]
    targets = features.expand(-1, 7).contiguous()
    model = ApproachPhaseFilter([4, 3], 0.1, features, targets)
    for obs in (0, 1, 2, 3, 10, 10):
        model.predict(features.new_tensor([obs]))
    torch.testing.assert_close(
        model.log_probability.exp(), features.new_tensor([0, 0, 0, 1, 0, 0, 0])
    )
    model.reset()
    torch.testing.assert_close(model.predict(features[4]), targets[4])
    model.predict(features[5])
    torch.testing.assert_close(model.predict(features[6]), targets[6])
