"""Conditional Gaussian diffusion for mixed-type tabular data (TabDDPM-style).

Simplifications versus TabDDPM (Kotelnikov et al., 2023), stated up front:
  * categoricals are diffused as one-hot vectors with *Gaussian* noise and
    decoded by argmax, instead of TabDDPM's separate multinomial diffusion;
  * the denoiser is a plain residual MLP predicting the noise (epsilon).

Conditioning: the target label is embedded and fed to the denoiser. During
training the label is dropped 10% of the time so the same network also learns
the unconditional score, which enables classifier-free guidance at sampling.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from synthbench.data import Schema
from synthbench.encoding import TabularEncoder
from synthbench.generators.base import Generator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiffusionConfig:
    timesteps: int = 500
    hidden_dim: int = 512
    n_layers: int = 4
    epochs: int = 60
    batch_size: int = 1024
    lr: float = 1e-3
    cond_dropout: float = 0.1
    guidance_scale: float = 1.0  # 1.0 = plain conditional; >1 sharpens toward the label
    device: str = "auto"


def cosine_alpha_bar(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cumulative signal fraction alpha_bar_t from the cosine schedule (Nichol & Dhariwal)."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, dim=0).float()


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class _ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class Denoiser(nn.Module):
    def __init__(self, data_dim: int, n_classes: int, hidden: int, n_layers: int) -> None:
        super().__init__()
        self.time_dim = 128
        self.null_class = n_classes  # extra index = "no label" for classifier-free guidance
        self.label = nn.Embedding(n_classes + 1, hidden)
        self.time = nn.Sequential(nn.Linear(self.time_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(data_dim, hidden)
        self.blocks = nn.Sequential(*[_ResBlock(hidden) for _ in range(n_layers)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, data_dim))

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) + self.time(timestep_embedding(t, self.time_dim)) + self.label(y)
        return self.out(self.blocks(h))


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DiffusionGenerator(Generator):
    name = "diffusion"

    def __init__(self, schema: Schema, seed: int = 7, config: DiffusionConfig | None = None) -> None:
        super().__init__(schema, seed)
        self.config = config or DiffusionConfig()
        self.device = _resolve_device(self.config.device)
        self.encoder = TabularEncoder(schema, exclude=(schema.target,))
        self.classes: list[str] = []
        self.class_prior: np.ndarray = np.array([])
        self.model: Denoiser | None = None
        self.loss_history: list[float] = []
        self._alpha_bar = cosine_alpha_bar(self.config.timesteps).to(self.device)

    # ---- training -------------------------------------------------------
    def fit(self, data: pd.DataFrame) -> DiffusionGenerator:
        torch.manual_seed(self.seed)
        cfg = self.config
        x = torch.from_numpy(self.encoder.fit(data).transform(data)).to(self.device)
        labels = data[self.schema.target].astype(str)
        self.classes = sorted(labels.unique())
        self.class_prior = labels.value_counts(normalize=True).reindex(self.classes).to_numpy()
        y = torch.tensor(labels.map({c: i for i, c in enumerate(self.classes)}).to_numpy(), device=self.device)

        self.model = Denoiser(x.shape[1], len(self.classes), cfg.hidden_dim, cfg.n_layers).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=1e-4)
        steps_per_epoch = max(1, math.ceil(len(x) / cfg.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch)

        self.model.train()
        for epoch in range(cfg.epochs):
            perm = torch.randperm(len(x), device=self.device)
            running = 0.0
            for i in range(steps_per_epoch):
                idx = perm[i * cfg.batch_size : (i + 1) * cfg.batch_size]
                loss = self._loss(x[idx], y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                running += loss.item()
            self.loss_history.append(running / steps_per_epoch)
            if epoch % 10 == 0 or epoch == cfg.epochs - 1:
                logger.info("diffusion epoch %d/%d loss=%.4f", epoch + 1, cfg.epochs, self.loss_history[-1])
        return self

    def _loss(self, x0: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Standard epsilon-prediction objective: ||eps - eps_theta(x_t, t, y)||^2."""
        assert self.model is not None
        t = torch.randint(0, self.config.timesteps, (len(x0),), device=self.device)
        noise = torch.randn_like(x0)
        ab = self._alpha_bar[t][:, None]
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        drop = torch.rand(len(y), device=self.device) < self.config.cond_dropout
        y_in = torch.where(drop, torch.full_like(y, self.model.null_class), y)
        return nn.functional.mse_loss(self.model(x_t, t, y_in), noise)

    # ---- sampling -------------------------------------------------------
    @torch.no_grad()
    def _sample_labels(self, y: torch.Tensor) -> np.ndarray:
        assert self.model is not None
        self.model.eval()
        cfg = self.config
        ab = self._alpha_bar
        alphas = torch.cat([ab[:1], ab[1:] / ab[:-1]])
        x = torch.randn(len(y), self.encoder.width, device=self.device)
        null = torch.full_like(y, self.model.null_class)
        for step in reversed(range(cfg.timesteps)):
            t = torch.full((len(y),), step, device=self.device, dtype=torch.long)
            eps = self.model(x, t, y)
            if cfg.guidance_scale != 1.0:
                eps_u = self.model(x, t, null)
                eps = eps_u + cfg.guidance_scale * (eps - eps_u)
            a, a_bar = alphas[step], ab[step]
            mean = (x - (1 - a) / (1 - a_bar).sqrt() * eps) / a.sqrt()
            if step > 0:
                var = (1 - a) * (1 - ab[step - 1]) / (1 - a_bar)  # posterior variance
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = mean
        return x.cpu().numpy()

    def _generate(self, label_idx: np.ndarray, batch: int = 20_000) -> pd.DataFrame:
        torch.manual_seed(self.seed + 1)
        parts = []
        for start in range(0, len(label_idx), batch):
            y = torch.tensor(label_idx[start : start + batch], device=self.device)
            frame = self.encoder.inverse_transform(self._sample_labels(y))
            frame[self.schema.target] = [self.classes[i] for i in y.cpu().numpy()]
            parts.append(frame)
        return self._finalize(pd.concat(parts, ignore_index=True))

    def sample(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        return self._generate(rng.choice(len(self.classes), size=n, p=self.class_prior))

    def sample_conditional(self, target_value: str, n: int) -> pd.DataFrame:
        if target_value not in self.classes:
            raise ValueError(f"unknown target value {target_value!r}; known: {self.classes}")
        return self._generate(np.full(n, self.classes.index(target_value)))
