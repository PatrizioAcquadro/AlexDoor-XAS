import json

import h5py
import numpy as np
import pytest

from alexdoor_xas.recording.b1 import PHASES
from alexdoor_xas.recording.sensor_a1 import PURPOSE, review_demonstration


def test_only_completed_sensor_demonstrations_supply_applied_actions(tmp_path):
    phases = ("inspect", "approach", "contact", "push", "push", "hold", "release", "stabilize")
    n = len(phases)
    active = np.arange(n) > 0
    times = np.arange(n + 1) / 60
    score = dict(
        reference_cycle_success=True,
        stabilized=True,
        released=True,
        physical_violations=[],
        task_success=False,
        reference_commands=int(active.sum()),
    )
    report = dict(
        scope=PURPOSE,
        sensor_teacher=True,
        recording_complete=True,
        demonstration_qualified=True,
        safety_stop_passed=True,
        policy_commands=0,
        post_stop={"passed": True, "duration_s": 2.0},
        post_stop_diagnostic={"passed": True, "duration_s": 4.0},
        runner=dict(reason="observed_task_complete", control_steps=int(active.sum())),
        physical_evaluation=score,
    )
    with h5py.File(tmp_path / "rollout.hdf5", "x") as file:
        file.attrs.update(schema="b1.policy_rollout.v1", complete=True)
        meta = file.create_group("metadata")
        meta.attrs["episode"] = json.dumps(
            dict(
                purpose=PURPOSE,
                action_space="A1_joint_delta",
                split="train",
                clock_semantics="native_synchronous_simulation",
            )
        )
        meta.attrs["outcome"] = json.dumps(
            dict(passed=True, termination="observed_task_complete", physical_evaluation=score)
        )
        file["control/time_s"] = times
        for key, val in dict(
            time_s=times[:-1],
            stage=[PHASES.index(p) for p in phases],
            kind=active.astype(int),
            learned=np.zeros(n, bool),
            request_width=active.astype(int) * 7,
            joint_target=np.zeros((n, 7)),
        ).items():
            file[f"commands/{key}"] = val
    with (tmp_path / "evaluator-control-state.jsonl").open("x") as file:
        for i, t in enumerate(times):
            print(
                json.dumps(
                    dict(
                        time_s=t,
                        learned_command=False,
                        reference_command=bool(i > 1),
                        valid_contact=i in (3, 5, 6),
                        physical_violations=[],
                    )
                ),
                file=file,
            )
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    _, eligible = review_demonstration(tmp_path)
    assert eligible.tolist() == [False, True, True, False, True, True, True, True]
    for change in (
        dict(scope="frozen_arm_expert_with_inspection"),
        dict(demonstration_qualified=False),
        dict(post_stop_diagnostic={"passed": False}),
        dict(post_stop_diagnostic={"passed": True, "duration_s": None}),
        dict(post_stop="missing"),
        dict(post_stop_diagnostic={"passed": True, "duration_s": 0.2}),
        dict(policy_commands=1),
    ):
        path.write_text(json.dumps(report | change))
        with pytest.raises(ValueError, match="qualified observed cycle"):
            review_demonstration(tmp_path)
