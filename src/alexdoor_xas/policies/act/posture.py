"""A local observation embedding and reference frame for a single ACT decoder."""

import torch
from torch import nn

from alexdoor_xas.dataset.full_a1 import DT, HORIZON
from alexdoor_xas.policies.act.model import ACTModel


def posture_query(x):
    """Seven acknowledged angles, initial measured offset and current observed normal."""
    return torch.cat(
        (x[..., :7] + x[..., 14:21], 0.3 * x[..., 110:113], 0.08 * x[..., 116:119]), dim=-1
    )


def contact_features(x, force):
    """Measured speed, actuator deflection, patch offset, axis error and interval load."""
    return torch.cat((x[..., 7:21], x[..., 113:116], x[..., 119:122], force[..., None]), -1)


def denoise_patch(patch, examples, bandwidth):
    """Local spatial median of training starts, with a smooth distance kernel."""
    delta = examples - patch[..., None, :]
    distance = delta.square().sum(-1)
    # Far from the observed population, retain the live measurement.
    kernel = (-0.5 * distance / bandwidth.square()).exp()
    value = patch
    for _ in range(6):
        weight = kernel / (examples - value[..., None, :]).norm(dim=-1).clamp_min(0.001)
        # Give the live measurement one sample's weight at the smoothing radius.
        live = 1 / bandwidth
        value = (live * patch + (weight[..., None] * examples).sum(-2)) / (
            live + weight.sum(-1, keepdim=True)
        )
    return value


def release_preload(increment, remaining, deflection, axis):
    """Remove stored deflection when the learned plan reverses through the hand."""
    elastic = float(axis @ deflection)
    if elastic <= 0 or axis @ increment >= 0:
        return increment, 0.0
    fraction = float(min(1.0, max(0.0, -(axis @ remaining) / elastic)))
    return increment - fraction * deflection, fraction


def compensate_withdrawal_lag(increment, remaining, deflection, velocity, axis):
    """Recover the outward ACT stroke when the moving hand overtakes its target."""
    if axis @ velocity >= 0 or axis @ increment >= 0:
        return increment
    # Spend only the inward normal offset of the acknowledged target and at
    # most the outward travel in the current ACT plan. Leave the other joint
    # components of the learned request intact.
    # The setpoint takes effect over the next interval while the hand is moving out.
    distance = min(axis @ (deflection - DT * velocity), -(axis @ remaining))
    if distance <= 0:
        return increment
    return increment - distance * axis / max(axis @ axis, 0.01**2)


def neighborhood(query, keys):
    # Direct differences retain milliradian resolution on GPUs using reduced-precision GEMMs.
    distances = torch.cdist(query, keys, compute_mode="donot_use_mm_for_euclid_dist")
    d, indices = distances.topk(24, largest=False)
    # Adapt smoothing to local sample density. Remove any common distance
    # (e.g. from a displaced visual patch) before evaluating the softmax.
    relative = d.square() - d[:, :1].square()
    variance = (relative[:, 7:8] / 4).clamp(min=0.002**2, max=0.012**2)
    return indices, (-0.5 * relative / variance).softmax(1)


def falling_load_relief(history, demand, lower, *, window_s, preload_n, contact_on_n):
    """Fraction of braking to release as observed support falls below light preload."""
    if len(history) != 3 or history[-1] >= min(demand, lower) or lower < contact_on_n:
        return 0.0
    first, second, current = history
    # Require two falling intervals. Use the slower fall over the support
    # window so an isolated low sample cannot trigger a forward correction.
    decline = max(0.0, min(first - second, second - current))
    projected = current - decline * window_s / DT
    return max(0.0, min(1.0, (min(preload_n, current) - projected) / (preload_n - contact_on_n)))


def pressure_feedback(increment, axis, velocity, demand, estimate, lower, *, relief=0.0):
    """Trim only the normal component of the ACT increment using observed support."""
    # Scale continuously with predicted load and measured support. The calibrated
    # contact-on level is 0.03 N and the nominal light preload is 0.10 N.
    weight = min(1.0, max(0.0, (demand - 0.03) / 0.10)) * min(1.0, max(0.0, lower / 0.03))
    # During support, encoder speed measures motion of the moving surface.
    # Limit the correction to the existing 3 mm compression budget per 0.5 s.
    # The 2 N scale spans the measured donor loads, not a safety threshold.
    limit = 0.003 / 0.5
    relative = axis @ (DT * velocity - increment)
    trim = relative + DT * limit * (demand - estimate) / 2.0
    trim = min(DT * limit, max(-DT * limit, trim))
    if trim < 0 and axis @ increment > 0:
        trim *= 1 - relief
    return increment + weight * trim * axis / max(axis @ axis, 0.01**2)


class PostureACT(ACTModel):
    def __init__(self, keys, cfg, extra_inputs=0):
        super().__init__(keys.shape[1] + extra_inputs, 7, cfg)
        self.register_buffer("keys", keys)
        self.tokens = nn.Embedding(len(keys), cfg.d_model)
        nn.init.normal_(self.tokens.weight, std=0.01)

    def context(self, query):
        index, weights = neighborhood(query[:, : self.keys.shape[1]], self.keys)
        attention = weights.unsqueeze(1)
        # Keys contain observations only, with no actions, order, time or episode identity.
        offset = ((self.keys[index, :7] - query[:, None, :7]) * weights[..., None]).sum(1)
        local = (attention @ self.tokens(index)).squeeze(1)
        embedding = self.obs_proj(query) + local
        return embedding, offset / HORIZON

    def expected_pressure(self, query, pressure):
        index, weights = neighborhood(query, self.keys)
        return (weights * pressure[index]).sum(1)

    def train_chunk(self, query, labels, pad, scale):
        embedding, center = self.context(query)
        residual = (labels - center[:, None]) / scale
        mu, logvar = self.encode(
            query, residual.masked_fill(pad[..., None], 0), pad, embedding=embedding
        )
        latent = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        out = self.decode(query, latent, embedding=embedding)
        return out + center[:, None] / scale, mu, logvar

    @torch.no_grad()
    def increments(self, query, scale):
        embedding, center = self.context(query)
        latent = embedding.new_zeros((len(query), self.cfg.z_dim))
        return self.decode(query, latent, embedding=embedding) * scale + center[:, None]
