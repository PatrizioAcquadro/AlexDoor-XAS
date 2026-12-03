"""Runtime-specific checks separated from portable behavioral tests."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Training loss check requires CUDA")
def test_tool_axis_loss_matches_fk_and_ignores_unexecuted_rows():
    from ihmc_alex_isaaclab._paths import REPOSITORY_ROOT

    from alexdoor_xas.kinematics.purdue_chain import PurdueChain
    from alexdoor_xas.policies.act.temporal_training import ToolAxisImitationLoss

    urdf = (
        REPOSITORY_ROOT
        / "assets/robots/alex_purdue/urdf/baseline/alex_purdue_wsg32_umi_v1_full_convex.urdf"
    )
    chain = PurdueChain(urdf, "cuda", dtype=torch.float64)
    q = np.array([-0.5, -0.5, 0.2, -1.0, 0.1, 0.2, -0.1])
    joint_std = np.linspace(0.001, 0.003, 7)
    stats = SimpleNamespace(
        obs=SimpleNamespace(mean=q, std=np.ones(7)), action=SimpleNamespace(std=joint_std)
    )
    objective = ToolAxisImitationLoss(chain, stats, 6)
    encoders = chain.array(np.zeros((1, 2, 7)))
    labels = chain.array(np.zeros((1, 12, 7)))
    prediction = torch.ones_like(labels, requires_grad=True)
    pad = torch.zeros_like(labels[..., 0], dtype=torch.bool)
    pad[:, 4] = True
    batch = {"obs": {"robot": encoders}, "actions": labels, "is_pad": pad}
    loss = objective(prediction, batch)
    eps = 1e-5
    offsets = np.eye(7) * eps
    plus, _ = chain.forward(chain.array(q + offsets), with_jacobian=False)
    minus, _ = chain.forward(chain.array(q - offsets), with_jacobian=False)
    derivative = (plus[:, :3, 0] - minus[:, :3, 0]) / (2 * eps)
    scaled = derivative * chain.array(joint_std)[:, None]
    torch.testing.assert_close(loss, scaled.sum(0).norm() / scaled.norm())
    loss.backward()
    assert prediction.grad[:, :4].abs().sum() > 0
    assert not prediction.grad[:, 4].any() and not prediction.grad[:, 6:].any()
    assert objective(labels, batch) == 0


def test_urdf_chain_jacobian_matches_finite_difference():
    from ihmc_alex_isaaclab._paths import REPOSITORY_ROOT

    from alexdoor_xas.kinematics.purdue_chain import PurdueChain

    urdf = (
        REPOSITORY_ROOT
        / "assets/robots/alex_purdue/urdf/baseline/alex_purdue_wsg32_umi_v1_full_convex.urdf"
    )
    chain = PurdueChain(urdf, "cpu")
    q = torch.tensor([[-0.5, -0.5, 0.2, -1.0, 0.1, 0.2, 0.1]])
    pose, jac = chain.forward(q)
    for index in range(7):
        plus, minus = q.clone(), q.clone()
        plus[0, index] += 0.001
        minus[0, index] -= 0.001
        tp, _ = chain.forward(plus)
        tm, _ = chain.forward(minus)
        linear = (tp[0, :3, 3] - tm[0, :3, 3]).numpy() / 0.002
        angular = (
            Rotation.from_matrix((tp[0, :3, :3] @ tm[0, :3, :3].T).numpy()).as_rotvec() / 0.002
        )
        np.testing.assert_allclose(jac[0, :, index], np.r_[linear, angular], atol=2e-4)
    recovered, pe, re = chain.solve(pose[:, :3, 3], pose[:, :3, :3], q + 0.05)
    assert pe.item() < 1e-4 and re.item() < 1e-3
