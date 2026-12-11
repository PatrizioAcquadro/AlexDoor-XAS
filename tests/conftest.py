"""Shared B1 contract fixture; no simulator or model initialization."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def b1_binding():
    import json

    from alexdoor_xas.policies.common.b1_contract import RELEASE_SCHEMA, PerceptionBinding

    config = dict(
        visual_dims=[2, 2],
        max_gap_s=0.15,
        warmup_s=0.4,
        inspection=json.loads((REPO_ROOT / "configs/perception_inspection.json").read_text()),
    )
    # Numerical fixture only: this is not a release of any existing checkpoint.
    return PerceptionBinding.from_dict(
        dict(
            schema=RELEASE_SCHEMA,
            artifacts={"geometry": "a" * 64, "visual": "b" * 64},
            config=config,
            offline_passed=True,
            dynamic_passed=True,
            frozen=True,
        )
    )


@pytest.fixture
def static_provider(tmp_path):
    from alexdoor_xas.perception.point2pose.runtime import Point2PoseEngine
    from alexdoor_xas.perception.session import PerceptionSession, SessionProvider
    from perception_helpers import StaticSam, recipe

    def factory(_):
        return PerceptionSession(
            "unused",
            recipe(),
            {},
            tmp_path / "session",
            tracking=False,
            sam_worker=StaticSam(),
            generation=engine.generation - 1,
        )

    engine = Point2PoseEngine(factory, replay=True, capture_session=True)
    provider = SessionProvider(recipe(), engine, tracking=False)
    yield provider
    provider.close()


@pytest.fixture
def prepared_episode(tmp_path):
    import json

    import h5py
    import numpy as np

    from alexdoor_xas.dataset.temporal import LAYOUT
    from alexdoor_xas.policies.temporal import TemporalConfig
    from helpers import temporal_streams

    cfg = TemporalConfig(image_size=(2, 3), static_time_s=0.5)
    raw = temporal_streams(cfg)
    raw["images"]["valid"] = np.ones(len(raw["images"]["acquired"]), bool)
    raw["images"]["valid"][10] = False
    command_rows = np.delete(np.arange(300), 100)  # a real internal hole
    eligible = command_rows != 200
    path = tmp_path / "frames.hdf5"
    with h5py.File(path, "w") as file:
        file.attrs.update(
            layout=LAYOUT,
            complete=True,
            episode=json.dumps(dict(episode_id="fixture", split="train", control_dt=1 / 60)),
            preprocessing=json.dumps(
                dict(image_size=[2, 3], depth_scale_m=5.0, depth_interval_m=[0.1, 5.0])
            ),
        )
        for key, stream in raw.items():
            group = file.create_group(key)
            for name, value in stream.items():
                group.create_dataset(name, data=value)
        file.create_dataset("decision_time", data=raw["q"]["acquired"])
        file.create_dataset("decision_generation", data=raw["q"]["generation"])
        file.create_dataset("actions/time", data=command_rows / 60)
        file.create_dataset("actions/generation", data=np.full(len(command_rows), 2))
        file.create_dataset("actions/delta", data=np.repeat(command_rows[:, None], 7, axis=1) / 100)
        file.create_dataset("actions/eligible", data=eligible)
    return path, cfg
