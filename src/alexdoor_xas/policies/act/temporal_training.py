"""Qualified temporal ACT data sampling; annotations select rows, never features."""

import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from alexdoor_xas.dataset.temporal import TemporalEpisode, mixed_temporal_batch
from alexdoor_xas.policies.act.temporal import normalize_temporal_batch
from alexdoor_xas.policies.temporal import TemporalConfig
from alexdoor_xas.recording.b1 import PHASES
from alexdoor_xas.recording.sensor_a1 import PURPOSE, TAKEOVER


class ToolAxisImitationLoss:
    """Match the first-order effect of executed A1 rows on the tool's pointing axis."""

    def __init__(self, chain, stats, executed_rows):
        self.chain = chain
        self.q_mean = chain.array(stats.obs.mean[:7])
        self.q_std = chain.array(stats.obs.std[:7])
        self.action_std = chain.array(stats.action.std)
        self.executed_rows = executed_rows

    def __call__(self, prediction, batch):
        import torch

        with torch.no_grad():
            q = batch["obs"]["robot"][:, -1, :7] * self.q_std + self.q_mean
            pose, jacobian = self.chain.forward(q)
            axis = pose[:, :3, 0]
            # dn/dq_i = angular_axis_i x n, in the calibrated robot base frame.
            derivative = torch.linalg.cross(jacobian[:, 3:].transpose(1, 2), axis[:, None, :])
            scaled = derivative * self.action_std[None, :, None]
            # Expected RMS tilt for independent unit-variance normalized joint errors.
            scale = torch.linalg.vector_norm(scaled, dim=(1, 2)).clamp_min(1e-12)
        error = (prediction - batch["actions"])[:, : self.executed_rows]
        tilt = torch.linalg.vector_norm(error @ scaled, dim=-1) / scale[:, None]
        valid = ~batch["is_pad"][:, : self.executed_rows].bool()
        return tilt.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def build_training_index(handoff, destination):
    """Index the admitted union in place, including narrower historical controls."""
    handoff = json.loads(Path(handoff).read_text())
    selected = handoff["all_usable_train"] + handoff["new_development"]
    records, seen = [], set()
    for source in selected:
        path = Path(source["prepared"])
        if path in seen:
            continue
        seen.add(path)
        with h5py.File(path, "r") as file:
            metadata = json.loads(file.attrs["episode"])
        cfg = TemporalConfig(**metadata["observation_config"])
        with TemporalEpisode(path, cfg, cache_frames=1) as ep:
            rows = ep.training_rows(12)
            with h5py.File(ep.file.attrs["source"], "r") as raw:
                raw_meta = json.loads(raw["metadata"].attrs["episode"])
                if raw_meta.get("purpose") in (PURPOSE, TAKEOVER):
                    phases = raw["commands/stage"][:]
                    names = PHASES
                    roles = np.zeros(len(phases))
                else:
                    phases = raw["evaluator/phase"][:]
                    names = raw_meta["phase_names"]
                    roles = (
                        raw["evaluator/action_role"][:]
                        if "action_role" in raw["evaluator"]
                        else np.zeros(len(phases))
                    )
            commands = np.searchsorted(ep.action_times, ep.times[rows] - 1e-9)
            if not np.allclose(ep.action_times[commands], ep.times[rows], atol=1e-8, rtol=0):
                raise ValueError("Annotation clock differs from decision clock")
            strata = {name: rows[phases[commands] == i].tolist() for i, name in enumerate(names)}
            edges = np.flatnonzero(phases[1:] != phases[:-1]) + 1
            near = np.zeros(len(rows), bool)
            for edge in edges:
                near |= np.abs(commands - edge) <= 12
            strata["transition"] = rows[near].tolist()
            # Native role 1 is erroneous injection; role 2 is valid expert correction.
            strata["recovery"] = rows[roles[commands] == 2].tolist()
            strata = {k: v for k, v in strata.items() if v}
            if not strata:
                raise ValueError("No admitted strata")
            records.append(
                dict(
                    path=str(path),
                    config=cfg.to_dict(),
                    episode_id=ep.builder.episode_id,
                    purpose=raw_meta.get("purpose"),
                    split=ep.metadata["split"],
                    asset_id=ep.metadata["asset_id"],
                    source_group=source["source_group"],
                    **(
                        {"supervision_scope": source["supervision_scope"]}
                        if "supervision_scope" in source
                        else {}
                    ),
                    rows=rows.tolist(),
                    strata=strata,
                )
            )
        print(
            json.dumps(dict(indexed=source.get("case", str(path)), windows=len(rows))), flush=True
        )
    ids = [r["episode_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source identities")
    train_groups = {r["source_group"] for r in records if r["split"] == "train"}
    dev_groups = {r["source_group"] for r in records if r["split"] == "development"}
    if train_groups & dev_groups:
        raise ValueError("Train/development source-family leakage")
    Path(destination).write_text(json.dumps(dict(records=records), indent=2) + "\n")


class TemporalTrainingSet:
    def __init__(
        self,
        manifest,
        *,
        split="train",
        data_root=None,
        focus_episode_ids=(),
        tracking_residual=False,
    ):
        if split not in ("train", "development"):
            raise ValueError("Final test remains sealed")
        self.records = [
            r for r in json.loads(Path(manifest).read_text())["records"] if r["split"] == split
        ]
        self.focus_episode_ids = tuple(focus_episode_ids)
        self.tracking_residual = tracking_residual
        selected = {r["episode_id"]: r for r in self.records}
        if self.focus_episode_ids and (
            split != "train"
            or len(set(self.focus_episode_ids)) != len(self.focus_episode_ids)
            or not set(self.focus_episode_ids) <= set(selected)
        ):
            raise ValueError("Focus requires unique selected training episodes")
        required = ("approach", "contact", "transition", "release")
        if any(
            not selected[key].get("rows")
            or any(not selected[key]["strata"].get(name) for name in required)
            for key in self.focus_episode_ids
        ):
            raise ValueError("Full-cycle focus requires admitted initiation/contact/release scope")
        self.recipe = (
            "primary-nominal-critical-v2"
            if self.focus_episode_ids
            else "door-phase-transition-recovery-v1"
        )
        self.focus = {}
        self.episodes = []
        self.doors = defaultdict(lambda: defaultdict(list))
        for i, record in enumerate(self.records):
            path = Path(record["path"])
            if data_root is not None:
                path = Path(data_root) / path.name
            ep = TemporalEpisode(path, TemporalConfig(**record["config"]), cache_frames=4)
            if ep.metadata["split"] != split or ep.builder.episode_id != record["episode_id"]:
                ep.close()
                raise ValueError("Prepared source differs from admitted index")
            self.episodes.append(ep)
            for name in record["strata"]:
                self.doors[record["asset_id"]][name].append(i)
            if record["episode_id"] in self.focus_episode_ids:
                rows = np.asarray(record["rows"])
                initiation = rows[ep.times[rows] < ep.times[rows[0]] + 1.0 - 1e-9].tolist()
                self.focus[i] = dict(
                    initiation=initiation, **{name: record["strata"][name] for name in required}
                )
        if not self.episodes and split == "train":
            raise ValueError("Empty split")

    def batch(self, seed, *, batch_size=32, stats=None, windows_per_draw=4):
        if windows_per_draw not in (1, 4) or batch_size <= 0 or batch_size % windows_per_draw:
            raise ValueError("Batch size must contain whole draws of one or four windows")
        draws = batch_size // windows_per_draw
        if self.focus and draws % 2:
            raise ValueError("Half-batch focus requires an even number of draws")
        rng = np.random.default_rng(seed)
        selections = defaultdict(list)
        doors = list(self.doors)
        for block in range(draws):
            if self.focus and block < draws // 2:
                index = int(rng.choice(list(self.focus)))
                strata = self.focus[index]
                name = list(strata)[int(rng.integers(len(strata)))]
                rows = strata[name]
            else:
                door = self.doors[doors[int(rng.integers(len(doors)))]]
                name = list(door)[int(rng.integers(len(door)))]
                index = int(rng.choice(door[name]))
                rows = self.records[index]["strata"][name]
            selections[index].extend(rng.choice(rows, windows_per_draw).tolist())
        batch = mixed_temporal_batch((self.episodes[i], rows) for i, rows in selections.items())
        if stats is None:
            return batch
        return normalize_temporal_batch(batch, stats, tracking_residual=self.tracking_residual)

    def close(self):
        for episode in self.episodes:
            episode.close()
