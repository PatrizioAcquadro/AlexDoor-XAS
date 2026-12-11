"""Sampling and loss for the full-task ACT and its fine-tuning stages."""

import numpy as np

from alexdoor_xas.dataset.full_a1 import HORIZON
from alexdoor_xas.policies.act.model import act_loss

BATCH = 512
SEED = 9217
# Extra whole recordings for validation of the live camera features.
GEOMETRY_VALIDATION = {
    "elab5-d1-light095-patch-teacher-01",
    "elab4-d2-plus5-patch-teacher-01",
}


def weights(sources, data, start, geometry):
    """Balance doors and episodes. Only inspection-to-approach earns startup mass."""
    source, stage = data["source"], data["stage"]
    door = np.array([r["door"] for r in sources])[source]
    train = np.array(
        [
            r["split"] == "train"
            and r["episode"] not in GEOMETRY_VALIDATION
            and not any(name in GEOMETRY_VALIDATION for name, _ in r.get("copies", ()))
            for r in sources
        ]
    )[source]
    full = np.array([r["scope"] in ("cycle", "native_cycle") for r in sources])[source]
    ordinary = np.isin(source, source[start])
    # A kickoff window must be continuous and supervised in its entirety.
    early = np.zeros_like(start)
    for i in np.flatnonzero(start):
        early[i : i + HORIZON] = source[i : i + HORIZON] == source[i]
    w = np.zeros(len(source))
    for d in ("D1", "D2"):
        sel = train & (door == d)

        def add(mask, mass, group=source, sel=sel, d=d):
            rows = mask & sel
            if not rows.any():
                raise ValueError(f"Missing sampling group on {d}")
            ids = group[rows]
            counts = np.bincount(ids)
            w[rows] += mass / (np.count_nonzero(counts) * counts[ids])

        w[sel] += 0.10 / sel.sum()
        add(full, 0.25)
        add(geometry & ordinary, 0.22)
        add(~ordinary, 0.08)
        add(sel, 0.15, stage)
        add(data["crossing"], 0.10)
        add(start, 0.03)
        add(early & ~start, 0.07)
    return w, door


def trajectory_loss(pred, labels, padding, mu, logvar):
    """Train the dispatched row and net chunk displacement alongside masked ACT."""
    loss = act_loss(pred, labels, padding, mu, logvar, kl_weight=1.0)["loss"]
    error = (pred - labels).masked_fill(padding[..., None], 0.0)
    drift = error.sum(1) / (~padding).sum(1, keepdim=True).sqrt()
    return loss + error[:, 0].abs().mean() + 0.25 * drift.abs().mean()
