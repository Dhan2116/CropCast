from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .simulate import CROP_L, T

QUANTILES = (0.1, 0.5, 0.9)
CROP_L_T = torch.tensor(CROP_L, dtype=torch.float32)


class Norm:
    """Feature / target normalisation fitted on the training split only."""

    def __init__(self, w_mu, w_sd, s_mu, s_sd, st_mu, st_sd, y_mu, y_sd):
        self.w_mu, self.w_sd, self.s_mu, self.s_sd = w_mu, w_sd, s_mu, s_sd
        self.st_mu, self.st_sd, self.y_mu, self.y_sd = st_mu, st_sd, y_mu, y_sd

    @classmethod
    def fit(cls, d: dict) -> "Norm":
        om, sm = d["omask"], d["smask"]
        w = d["weather"][om]; s = d["sat"][sm]
        y_mu = np.array([d["y"][d["crop"] == c].mean() for c in range(5)])
        y_sd = np.array([d["y"][d["crop"] == c].std() for c in range(5)])
        return cls(w.mean(0), w.std(0) + 1e-6, s.mean(0), s.std(0) + 1e-6,
                   d["static"].mean(0), d["static"].std(0) + 1e-6, y_mu, y_sd)

    def to_dict(self):
        return {k: np.asarray(v).tolist() for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, o):
        return cls(*[np.array(o[k], dtype=np.float32) for k in
                     ["w_mu", "w_sd", "s_mu", "s_sd", "st_mu", "st_sd", "y_mu", "y_sd"]])

    def z(self, y, crop):
        return (y - self.y_mu[crop]) / self.y_sd[crop]

    def unz(self, z, crop):
        z = np.asarray(z)
        sd, mu = self.y_sd[crop], self.y_mu[crop]
        if z.ndim == 2:
            sd, mu = sd[:, None], mu[:, None]
        return z * sd + mu

    def tensors(self, d: dict) -> dict:
        om, sm = d["omask"], d["smask"]
        w = ((d["weather"] - self.w_mu) / self.w_sd) * om[..., None]
        s = ((d["sat"] - self.s_mu) / self.s_sd) * sm[..., None]
        st = (d["static"] - self.st_mu) / self.st_sd
        out = dict(w=w, s=s, sm=sm, om=om, st=st, crop=d["crop"])
        out = {k: torch.as_tensor(np.asarray(v, dtype=np.float32 if k in ("w", "s", "st") else None)) for k, v in out.items()}
        out["crop"] = out["crop"].long()
        return out


class CropFormer(nn.Module):
    def __init__(self, d: int = 64, heads: int = 4, layers: int = 2, drop: float = 0.1,
                 n_w: int = 6, n_s: int = 3, n_static: int = 11, n_crops: int = 5):
        super().__init__()
        self.cfg = dict(d=d, heads=heads, layers=layers, drop=drop, n_w=n_w, n_s=n_s, n_static=n_static, n_crops=n_crops)
        self.w_proj = nn.Sequential(nn.Linear(n_w, d), nn.GELU(), nn.Linear(d, d))
        self.s_proj = nn.Sequential(nn.Linear(n_s, d), nn.GELU(), nn.Linear(d, d))
        self.s_missing = nn.Parameter(torch.zeros(d))          # learned token for cloud-gapped / absent imagery
        self.pos = nn.Embedding(T, d)
        self.stage = nn.Linear(1, d)                           # crop-relative growth stage (week / season length)
        self.crop_emb = nn.Embedding(n_crops, d)
        self.static = nn.Sequential(nn.Linear(n_static, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.film = nn.Linear(d, 2 * d)                        # soil + management + crop modulate how weather is read
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))

    def forward(self, w, s, sm, om, st, crop):
        B = w.shape[0]
        ctx = self.static(st) + self.crop_emb(crop)
        gamma, beta = self.film(ctx).chunk(2, -1)
        stage = ((torch.arange(T, device=w.device)[None, :] + 0.5) / CROP_L_T.to(w.device)[crop][:, None])[..., None]
        sat = torch.where(sm[..., None], self.s_proj(s), self.s_missing.expand(B, T, -1))
        tok = self.w_proj(w) + sat + self.pos.weight[None] + self.stage(stage)
        tok = tok * (1 + gamma[:, None]) + beta[:, None]
        x = torch.cat([ctx[:, None], tok], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=w.device), ~om], 1)
        h = self.enc(x, src_key_padding_mask=pad)[:, 0]
        o = self.head(h)
        q50 = o[:, 1]
        return torch.stack([q50 - F.softplus(o[:, 0]), q50, q50 + F.softplus(o[:, 2])], 1)  # monotone quantiles


def pinball(pred, y, qs=QUANTILES, w=(0.6, 1.0, 0.6)):
    loss = 0.0
    for i, q in enumerate(qs):
        e = y - pred[:, i]
        loss = loss + w[i] * torch.maximum(q * e, (q - 1) * e).mean()
    return loss / sum(w)


def forward_np(model: CropFormer, norm: Norm, d: dict, bs: int = 1024) -> np.ndarray:
    """Predict (n,3) z-space quantiles for a numpy batch dict."""
    model.eval()
    t = norm.tensors(d)
    outs = []
    with torch.no_grad():
        for i in range(0, len(t["crop"]), bs):
            sl = slice(i, i + bs)
            outs.append(model(t["w"][sl], t["s"][sl], t["sm"][sl], t["om"][sl], t["st"][sl], t["crop"][sl]).numpy())
    return np.concatenate(outs)
