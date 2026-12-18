"""DP-GAN: a GAN whose discriminator is trained with DP-SGD (Xie et al., 2018).

Only the discriminator ever touches the real rows, so only it needs noise. The generator learns from the
discriminator's (private) feedback and is covered by post-processing. Opacus supplies the per-sample clipping
and the accountant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..metadata import Metadata
from ..privacy import PrivacySpec
from ..registry import register_generator
from .base import Generator
from ._codec import TabularCodec
from .dp_sgd import _device


@register_generator("dp_gan")
class DPGAN(Generator):
    supports_dp = True
    requires = ("torch", "opacus")
    install_hint = "pip install 'syntheval[dp]'"
    description = "GAN with a DP-SGD discriminator (Opacus). Set epsilon to make it private."

    def __init__(self, seed: int = 0, epochs: int = 40, batch_size: int = 256, hidden: int = 128,
                 noise_dim: int = 32, lr: float = 2e-4, max_grad_norm: float = 1.0,
                 device: str | None = None, **params):
        super().__init__(seed, epochs=epochs, batch_size=batch_size, hidden=hidden, noise_dim=noise_dim,
                         lr=lr, max_grad_norm=max_grad_norm, device=device, **params)
        self.epochs, self.batch_size, self.hidden, self.noise_dim = epochs, batch_size, hidden, noise_dim
        self.lr, self.max_grad_norm, self.dev = lr, max_grad_norm, device

    def _fit(self, df: pd.DataFrame, meta: Metadata, privacy: PrivacySpec) -> None:
        import torch
        import torch.nn.functional as F
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        self.codec = TabularCodec(meta).fit(df)
        d, h, zd = self.codec.dim, self.hidden, self.noise_dim
        X = torch.tensor(self.codec.encode(df))
        self._dev = dev = _device(self.dev)
        G = nn.Sequential(nn.Linear(zd, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d)).to(dev)
        D = nn.Sequential(nn.Linear(d, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, 1)).to(dev)
        optG = torch.optim.Adam(G.parameters(), lr=self.lr, betas=(0.5, 0.9))
        optD = torch.optim.Adam(D.parameters(), lr=self.lr, betas=(0.5, 0.9))
        loader = DataLoader(TensorDataset(X), batch_size=min(self.batch_size, len(X)), shuffle=True)
        engine = None
        if privacy.is_private:
            from opacus import PrivacyEngine

            engine = PrivacyEngine()
            D, optD, loader = engine.make_private_with_epsilon(
                module=D, optimizer=optD, data_loader=loader, epochs=self.epochs,
                target_epsilon=float(privacy.epsilon), target_delta=privacy.resolved_delta(len(X)),
                max_grad_norm=self.max_grad_norm,
            )
        for _ in range(self.epochs):
            for (real,) in loader:
                b = len(real)
                if b == 0:
                    continue
                real = real.to(dev)
                # --- discriminator: real rows + fakes in one batch; per-example clipping covers the real rows ---
                with torch.no_grad():
                    fake = self.codec.activate(G(torch.randn(b, zd, device=dev)))
                x = torch.cat([real, fake])
                y = torch.cat([torch.ones(b, 1, device=dev), torch.zeros(b, 1, device=dev)])
                optD.zero_grad()
                F.binary_cross_entropy_with_logits(D(x), y).backward()
                optD.step()
                # --- generator: never sees real rows; keep the DP hooks off so D's gradients are not recorded ---
                if hasattr(D, "disable_hooks"):
                    D.disable_hooks()
                optG.zero_grad()
                fake = self.codec.activate(G(torch.randn(b, zd, device=dev)))
                F.binary_cross_entropy_with_logits(D(fake), torch.ones(b, 1, device=dev)).backward()
                optG.step()
                if hasattr(D, "enable_hooks"):
                    D.enable_hooks()
                for q in D.parameters():
                    q.grad = None
        if engine is not None:
            self.achieved_epsilon = float(engine.get_epsilon(privacy.resolved_delta(len(X))))
        self._G = G.eval()

    def _sample(self, n: int, seed: int) -> pd.DataFrame:
        import torch

        g = torch.Generator(device="cpu").manual_seed(seed)
        z = torch.randn(n, self.noise_dim, generator=g).to(self._dev)
        with torch.no_grad():
            enc = self.codec.activate(self._G(z)).cpu().numpy()
        return self.codec.decode(enc, np.random.default_rng(seed))
