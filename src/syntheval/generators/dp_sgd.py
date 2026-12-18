"""DP-SGD: a tabular VAE trained with differentially private SGD (per-example clipping + Gaussian noise).

Uses Opacus for the per-sample gradients and the privacy accountant. The whole VAE is trained privately, so
the learned decoder, and anything sampled from it, carries the (epsilon, delta) guarantee for the *training*
step. Preprocessing uses the public bounds in the metadata.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..metadata import Metadata
from ..privacy import PrivacySpec
from ..registry import register_generator
from .base import Generator
from ._codec import TabularCodec


def _device(pref: str | None):
    import torch

    if pref:
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@register_generator("dp_sgd")
class DPSGDVAE(Generator):
    supports_dp = True
    requires = ("torch", "opacus")
    install_hint = "pip install 'syntheval[dp]'"
    description = "Tabular VAE trained with DP-SGD (Opacus). Set epsilon to make it private."

    def __init__(self, seed: int = 0, epochs: int = 30, batch_size: int = 256, hidden: int = 128,
                 latent: int = 16, lr: float = 1e-3, max_grad_norm: float = 1.0,
                 device: str | None = None, **params):
        super().__init__(seed, epochs=epochs, batch_size=batch_size, hidden=hidden, latent=latent,
                         lr=lr, max_grad_norm=max_grad_norm, device=device, **params)
        self.epochs, self.batch_size, self.hidden, self.latent = epochs, batch_size, hidden, latent
        self.lr, self.max_grad_norm, self.dev = lr, max_grad_norm, device

    def _build(self):
        import torch
        from torch import nn

        d, h, z = self.codec.dim, self.hidden, self.latent

        class VAE(nn.Module):
            def __init__(s):
                super().__init__()
                s.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
                s.mu, s.logvar = nn.Linear(h, z), nn.Linear(h, z)
                s.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))

            def forward(s, x):
                e = s.enc(x)
                mu, logvar = s.mu(e), s.logvar(e).clamp(-8, 8)
                zz = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
                return s.dec(zz), mu, logvar

        return VAE()

    def _loss(self, raw, x, mu, logvar):
        import torch
        import torch.nn.functional as F

        loss = 0.0
        for kind, c, a, w in self.codec.layout:
            if kind == "num":
                loss = loss + F.mse_loss(torch.tanh(raw[:, a]), x[:, a], reduction="none")
            elif kind == "ind":
                loss = loss + F.binary_cross_entropy_with_logits(raw[:, a], x[:, a], reduction="none")
            else:
                loss = loss - (x[:, a:a + w] * F.log_softmax(raw[:, a:a + w], dim=1)).sum(1)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)
        return (loss + 0.1 * kl).mean()

    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        self.codec = TabularCodec(meta).fit(df)
        X = torch.tensor(self.codec.encode(df))
        self._dev = _device(self.dev)
        model = self._build().to(self._dev)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loader = DataLoader(TensorDataset(X), batch_size=min(self.batch_size, len(X)), shuffle=True)
        engine = None
        if privacy.is_private:
            from opacus import PrivacyEngine

            engine = PrivacyEngine()
            delta = privacy.resolved_delta(len(X))
            model, opt, loader = engine.make_private_with_epsilon(
                module=model, optimizer=opt, data_loader=loader, epochs=self.epochs,
                target_epsilon=float(privacy.epsilon), target_delta=delta, max_grad_norm=self.max_grad_norm,
            )
        model.train()
        for _ in range(self.epochs):
            for (xb,) in loader:
                if len(xb) == 0:
                    continue
                xb = xb.to(self._dev)
                opt.zero_grad()
                raw, mu, logvar = model(xb)
                self._loss(raw, xb, mu, logvar).backward()
                opt.step()
        if engine is not None:
            self.achieved_epsilon = float(engine.get_epsilon(privacy.resolved_delta(len(X))))
        self._model = getattr(model, "_module", model).eval()

    def _sample(self, n: int, seed: int) -> pd.DataFrame:
        import torch

        g = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(n, self.latent, generator=g).to(self._dev)
        with torch.no_grad():
            enc = self.codec.activate(self._model.dec(z)).cpu().numpy()
        return self.codec.decode(enc, np.random.default_rng(seed))
