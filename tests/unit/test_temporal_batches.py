"""Batch optimization preserves single-sample semantics and bounded eviction."""

import json

import h5py
import numpy as np
import pytest

from alexdoor_xas.dataset.temporal import TemporalEpisode


def test_order_duplicates_masks_holes_padding_and_prefetch_match_samples(prepared_episode):
    path, cfg = prepared_episode
    with TemporalEpisode(path, cfg, cache_frames=2) as ep:
        rows = [0, 150, 100, 200, 299, 300, 150]
        samples = [ep.sample(row) for row in rows]
        ep.frames.cache.clear()
        before = ep.frames.reads
        batch = ep.batch(rows, diagnostics=True)
        expected_indices = set()
        for row in rows:
            snap, selected = ep.builder.build_support(ep.times[row], ep.generations[row])
            expected_indices.update(selected[snap["obs"]["image_valid"]].tolist())
        assert ep.frames.reads - before == len(expected_indices)
        assert len(ep.frames.cache) <= 2 and ep.frames.evictions > 0
        for key in batch["obs"]:
            np.testing.assert_array_equal(batch["obs"][key], [s["obs"][key] for s in samples])
        for key in ("actions", "is_pad"):
            np.testing.assert_array_equal(batch[key], [s[key] for s in samples])
        assert not samples[2]["supervision_eligible"]  # internal target hole
        assert not samples[3]["supervision_eligible"]  # real rejected command
        assert not samples[5]["supervision_eligible"]  # terminal sensory context
        with pytest.raises(ValueError, match="diagnostic"):
            ep.batch(rows)
        good = [250, 251, 250, 299]
        synchronous = list(ep.batches(good, batch_size=2, prefetch=False))
        prefetched = list(ep.batches(good, batch_size=2, prefetch=True))
        for a, b in zip(synchronous, prefetched, strict=True):
            for key in a["obs"]:
                np.testing.assert_array_equal(a["obs"][key], b["obs"][key])
            np.testing.assert_array_equal(a["actions"], b["actions"])
            np.testing.assert_array_equal(a["is_pad"], b["is_pad"])


def test_mixed_startup_batch_preserves_support_labels_and_identity(prepared_episode, tmp_path):
    import shutil
    from dataclasses import replace

    from alexdoor_xas.dataset.temporal import mixed_temporal_batch

    path, cfg = prepared_episode
    other = tmp_path / "intermediate.hdf5"
    shutil.copyfile(path, other)
    with h5py.File(other, "r+") as file:
        metadata = json.loads(file.attrs["episode"])
        metadata["episode_id"] = "intermediate-attempt"
        file.attrs["episode"] = json.dumps(metadata)
    with (
        TemporalEpisode(path, cfg) as nominal,
        TemporalEpisode(other, replace(cfg, static_time_s=0, warmup_s=0.1)) as intermediate,
    ):
        batch = mixed_temporal_batch([(nominal, [299]), (intermediate, [10, 250])])
        singles = [nominal.sample(299), intermediate.sample(10), intermediate.sample(250)]
        for key in batch["obs"]:
            np.testing.assert_array_equal(batch["obs"][key], [s["obs"][key] for s in singles])
        for key in ("actions", "is_pad"):
            np.testing.assert_array_equal(batch[key], [s[key] for s in singles])
        assert batch["episode_id"] == ["fixture", "intermediate-attempt", "intermediate-attempt"]
        assert batch["is_pad"][0].sum() == 11
        assert not batch["obs"]["robot_valid"][1].all()  # no imported old history
        intermediate.config = replace(cfg, depth_scale_m=6)
        with pytest.raises(ValueError, match="contracts"):
            mixed_temporal_batch([(nominal, [250]), (intermediate, [250])])
        intermediate.config = cfg
        intermediate.builder.episode_id = nominal.builder.episode_id
        with pytest.raises(ValueError, match="unique episode"):
            mixed_temporal_batch([(nominal, [250]), (intermediate, [250])])
