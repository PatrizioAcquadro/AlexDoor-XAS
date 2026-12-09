"""Causal measurements and A1 targets for the single-policy experiment."""

import numpy as np

DT = 1 / 60
HORIZON = 12
LAGS = (6, 30, 120, 240)
DOORS = {"animated-door-1-88abf40": "D1", "door-2738468b94d74c5f": "D2"}


def inspection_depth(depth, valid):
    """Metric head depth at the end of the common scan, pooled over valid pixels."""
    depth, valid = np.asarray(depth), np.asarray(valid, bool)
    if depth.shape != (600, 960, 1) or valid.shape != depth.shape or not valid.any():
        raise ValueError("Missing calibrated inspection depth")

    def blocks(x):
        return x.reshape(6, 100, 10, 96).sum(axis=(1, 3), dtype=float).ravel()

    count = blocks(valid)
    return blocks(np.where(valid, np.minimum(depth, 5), 0)) / np.maximum(count, 1)


def features(q, dq, previous, history, depth):
    """Shared deployment and dataset map. History contains measured arm positions only."""
    return np.concatenate([q, dq, previous - q, *(q - old for old in history), depth], axis=-1)


def windows(mask, horizon=HORIZON):
    """Only a true recording end may be padded. Stage transitions are real actions."""
    real = np.asarray(mask, bool)
    padded = np.pad(real, (0, horizon - 1), constant_values=True)
    return np.flatnonzero(np.lib.stride_tricks.sliding_window_view(padded, horizon).all(-1))


def motion_features(travel, initial, current):
    """Encoder path length and measured panel geometry, with explicit missingness."""
    offset, normal, axis = np.split(np.asarray(current), 3, axis=-1)
    return np.concatenate(
        [
            np.log1p(np.asarray(travel)[..., None] / 0.005),
            initial,
            offset,
            normal,
            normal - axis,
            np.linalg.norm(normal, axis=-1, keepdims=True) > 0.5,
        ],
        axis=-1,
    )
