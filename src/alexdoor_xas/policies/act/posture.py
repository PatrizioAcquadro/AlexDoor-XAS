"""A local observation embedding and reference frame for a single ACT decoder."""

import torch
from torch import nn

from alexdoor_xas.dataset.full_a1 import HORIZON
from alexdoor_xas.policies.act.model import ACTModel


def posture_query(x):
    """Seven acknowledged angles, initial measured offset and current observed normal."""
    return torch.cat(
        (x[..., :7] + x[..., 14:21], 0.3 * x[..., 110:113], 0.08 * x[..., 116:119]), dim=-1
    )


def neighborhood(query, keys):
    # Direct differences retain milliradian resolution on GPUs using reduced-precision GEMMs.
    distances = torch.cdist(query, keys, compute_mode="donot_use_mm_for_euclid_dist")
    d, indices = distances.topk(24, largest=False)
    # Adapt smoothing to local sample density. Remove any common distance
    # (e.g. from a displaced visual patch) before evaluating the softmax.
    relative = d.square() - d[:, :1].square()
    variance = (relative[:, 7:8] / 4).clamp(min=0.002**2, max=0.012**2)
    return indices, (-0.5 * relative / variance).softmax(1)


class PostureACT(ACTModel):
    def __init__(self, keys, cfg):
        super().__init__(keys.shape[1], 7, cfg)
        self.register_buffer("keys", keys)
        self.tokens = nn.Embedding(len(keys), cfg.d_model)
        nn.init.normal_(self.tokens.weight, std=0.01)

    def context(self, query):
        index, weights = neighborhood(query, self.keys)
        attention = weights.unsqueeze(1)
        # Keys contain observations only, with no actions, order, time or episode identity.
        offset = ((self.keys[index, :7] - query[:, None, :7]) * weights[..., None]).sum(1)
        local = (attention @ self.tokens(index)).squeeze(1)
        embedding = self.obs_proj(query) + local
        return embedding, offset / HORIZON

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
