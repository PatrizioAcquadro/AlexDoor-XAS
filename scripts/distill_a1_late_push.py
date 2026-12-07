#!/usr/bin/env python3
"""Fit one ACT action head to the late pushes of successful sensor-only policies."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alexdoor_xas.assets.identity import RobotAssetRef  # noqa: E402
from alexdoor_xas.dataset.temporal import CachedFrames, raw_streams  # noqa: E402
from alexdoor_xas.policies.act.temporal import TemporalActPolicy, save_temporal_policy  # noqa: E402
from alexdoor_xas.policies.temporal import (  # noqa: E402
    NATIVE_IMAGE_PERIOD_S,
    CausalObservationBuilder,
    TemporalConfig,
)
from alexdoor_xas.qualification.stop import a1_stop_windows_passed  # noqa: E402
from alexdoor_xas.recording.rollout import SCHEMA  # noqa: E402


def collect_queries(directory, checkpoint, parent):
    report = json.loads((directory / "report.json").read_text())
    late = report["late_push"]
    score = report["physical_evaluation"]
    if not (
        report["full_task_eligible"]
        and report["recording_complete"]
        and report["coasting_finish"]["passed"]
        and a1_stop_windows_passed(report)
        and report["runner"]["reason"] == "observed_task_complete"
        and not score["reference_commands"]
        and not score["physical_violations"]
        and checkpoint.name == Path(late["checkpoint"]).name
        and late["switch_time_s"] is not None
        and report["release_switch_time_s"] is not None
    ):
        raise ValueError(f"Expected a successful ordinary late-push rollout: {directory}")
    with np.load(directory / "trace.npz") as trace:
        queries = trace["replan_sim_time_s"]
    if not np.all(np.isfinite(queries)) or np.any(np.diff(queries) <= 0):
        raise ValueError("Expected chronological replans")
    with ExitStack() as stack:
        raw = stack.enter_context(h5py.File(directory / "rollout.hdf5", "r"))
        m = json.loads(raw["metadata"].attrs["episode"])
        outcome = json.loads(raw["metadata"].attrs["outcome"])
        if not (
            raw.attrs["schema"] == SCHEMA
            and raw.attrs["complete"]
            and m["split"] == "train"
            and m["full_task_eligible"]
            and m["purpose"] == "learned_rollout_evaluation"
            and m["action_space"] == "A1_joint_delta"
            and m["late_push_checkpoint"] == late["checkpoint"]
            and not m["intermediate_state"]
            and not m["reference_recording"]
            and not m["reference_prefix_recording"]
            and m["clock_semantics"] == "native_synchronous_simulation"
            and outcome["physical_evaluation"] == score
            and outcome["termination"] == report["runner"]["reason"]
        ):
            raise ValueError("Recording and autonomous finish disagree")
        config = TemporalConfig(**m["observation_config"])
        asset = RobotAssetRef.from_dict(m["robot_asset"])
        student, donor = [
            TemporalActPolicy.from_checkpoint(path, config=config, runtime_asset=asset)
            for path in (parent, checkpoint)
        ]
        steps = student.n_action_steps
        if donor.n_action_steps != steps or student.model.cfg.tracking_residual:
            raise ValueError("Expected matched execution horizons and a direct A1 student")
        times = raw["control/time_s"][:]
        captures = raw["captures/time_s"][:]
        # The recorder also keeps geometry-only views. Reconstruct ACT's camera clock.
        ticks = []
        last = -np.inf
        for t in times:
            if t - last >= NATIVE_IMAGE_PERIOD_S - 1e-9:
                ticks.append(t)
                last = t
        indices = np.searchsorted(captures, np.asarray(ticks) - 1e-9)
        np.testing.assert_allclose(captures[indices], ticks, atol=1e-9, rtol=0)
        streams, _, _, generations = raw_streams(raw, config, image_rows=indices)
        streams["images"]["source_index"] = raw["captures/frame"][:][indices]
        streams["images"]["values"] = CachedFrames(streams["images"]["values"], capacity=64)
        for key in ("q", "dq", "tau", "target"):
            streams[key]["values"] = np.asarray(streams[key]["values"])
        builder = CausalObservationBuilder(config, streams, episode_id=m["episode_id"])
        with np.load(directory / "first-policy-input.npz") as first:
            t = float(first["time_s"])
            i = np.searchsorted(times, t - 1e-9)
            replay = builder.build(times[i], generations[i])["obs"]
            for key, value in replay.items():
                np.testing.assert_allclose(value, first[key], rtol=0, atol=1e-6, err_msg=key)
        until = np.minimum(np.r_[queries[1:], np.inf], report["release_switch_time_s"])
        keep = queries[
            (queries >= late["switch_time_s"] - 1e-9)
            & (queries + steps * config.control_dt_s <= until + 1e-9)
        ]
        rows = np.searchsorted(times, keep - 1e-9)
        chunk_rows = rows[:, None] + np.arange(steps)
        np.testing.assert_allclose(
            times[chunk_rows],
            keep[:, None] + np.arange(steps) * config.control_dt_s,
            rtol=0,
            atol=1e-9,
        )
        learned = raw["commands/learned"][:]
        if not len(rows) or not np.all(learned[chunk_rows]):
            raise ValueError("Missing autonomous late-push commands")
        episode = m["episode_id"]
        features, residuals = [], []

        # Capture the same decoder features that the deployed action head receives.
        def capture(module, args):
            features.append(args[0][0, :steps].detach().double())

        stack.callback(student.model.action_head.register_forward_pre_hook(capture).remove)
        for policy in (student, donor):
            policy.reset(episode, generations[rows[0]])
        for row in rows:
            snap = builder.build(times[row], generations[row])
            base = student.predict(snap, reuse=True)[:steps]
            target = donor.predict(snap, reuse=True)[:steps]
            residuals.append((target - base) / student.stats.action.std)
        x = torch.stack(features)
        x = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
        y = torch.as_tensor(np.stack(residuals), device=x.device, dtype=x.dtype)
        return x, y, keep, student, asset, episode


def fit_head(series, strength, masks):
    # Equal weight per recorded run. The penalty anchors poorly observed directions to the parent.
    grams, products = [], []
    for (x, y, _), mask in zip(series, masks, strict=True):
        a, b = x[mask].flatten(0, 1), y[mask].flatten(0, 1)
        grams.append(a.T @ a / len(a))
        products.append(a.T @ b / len(a))
    gram = torch.stack(grams).mean(0)
    penalty = strength * gram.diagonal().mean()
    return torch.linalg.solve(
        gram + penalty * torch.eye(len(gram), device=gram.device, dtype=gram.dtype),
        torch.stack(products).mean(0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument(
        "--source",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("SUCCESSFUL_ROLLOUT", "DEPLOYED_LATE_PUSH"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU replay required")
    series, ids, training_masks, validation_masks = [], [], [], []
    for directory, checkpoint in args.source:
        x, y, times, student, asset, episode = collect_queries(directory, checkpoint, args.parent)
        if episode in ids:
            raise ValueError("Duplicate rollout")
        # Leave a full rolling observation history between fit and diagnostic blocks.
        boundary = times[0] + 0.7 * (times[-1] - times[0])
        train = times < boundary - student.config.history_s
        valid = times >= boundary
        if not train.any() or not valid.any():
            raise ValueError("Insufficient late-push coverage for separated time blocks")
        ids.append(episode)
        series.append((x, y, times))
        training_masks.append(train)
        validation_masks.append(valid)
        print(f"{episode}: {len(times)} verified sensor queries", flush=True)

    baseline = [
        float(y[m].abs().mean()) for (_, y, _), m in zip(series, validation_masks, strict=True)
    ]
    errors = {}
    for strength in (0.01, 0.1, 1.0):
        delta = fit_head(series, strength, training_masks)
        errors[strength] = [
            float((x[m] @ delta - y[m]).abs().mean())
            for (x, y, _), m in zip(series, validation_masks, strict=True)
        ]
    best = min(errors, key=lambda s: np.mean(errors[s]))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        parent=str(args.parent),
        donors=[str(c) for _, c in args.source],
        episodes=ids,
        queries=[len(t) for _, _, t in series],
        parent_validation_l1=baseline,
        validation_l1=errors,
        selected_strength=best,
    )
    (args.output / "replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if np.mean(errors[best]) >= np.mean(baseline):
        raise ValueError(
            "Head fit did not improve mean normalized action error on the reserved blocks"
        )
    delta = fit_head(series, best, [slice(None)] * len(series))
    head = student.model.action_head
    with torch.no_grad():
        head.weight.add_(delta[:-1].T.to(head.weight))
        head.bias.add_(delta[-1].to(head.bias))
    save_temporal_policy(
        args.output / "push.pt",
        student.model,
        student.stats,
        asset,
        n_action_steps=student.n_action_steps,
        training_episode_ids=[*student.training_episode_ids, *ids],
        training_seed=torch.load(args.parent, map_location="cpu", weights_only=True)["meta"].get(
            "training_seed"
        ),
    )


if __name__ == "__main__":
    main()
