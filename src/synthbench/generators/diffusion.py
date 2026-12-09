"""Conditional Gaussian diffusion for mixed-type tabular data (TabDDPM-style).

Differences from TabDDPM (Kotelnikov et al., 2023):
  * categoricals are diffused as one-hot vectors with Gaussian noise and decoded by argmax,
    rather than with a separate multinomial diffusion process;
  * the denoiser is a residual MLP that predicts the noise (epsilon parameterisation).

Conditioning: the target label is embedded and added to the denoiser input. During training the
label is replaced by a null token with probability `cond_dropout`, so one network learns both the
conditional and unconditional score and supports classifier-free guidance at sampling time.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import torch
from pydantic import Field
from torch import nn

from synthbench.data.schema import Schema
from synthbench.encoding import TabularEncoder
from synthbench.generators.base import Generator, GeneratorParams
from synthbench.generators.registry import register

logger = logging.getLogger(__name__)

PAYLOAD_FILE = "diffusion.pt"
ENCODER_FILE = "encoder.joblib"
LOG_EVERY_EPOCHS = 50


class DiffusionParams(GeneratorParams):
    timesteps: int = Field(500, ge=10, le=4_000)
    hidden_dim: int = Field(512, ge=16, le=4_096)
    n_layers: int = Field(4, ge=1, le=16)
    epochs: int = Field(600, ge=1, le=20_000)
    batch_size: int = Field(1_024, ge=16)
    lr: float = Field(1e-3, gt=0, lt=1)
    cond_dropout: float = Field(0.1, ge=0, lt=1)
    guidance_scale: float = Field(1.0, ge=0, description="1.0 = plain conditional; >1 sharpens toward the label")
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"


def cosine_alpha_bar(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cumulative signal fraction alpha_bar_t of the cosine schedule (Nichol & Dhariwal, 2021)."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, dim=0).float()


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    embedding: torch.Tensor = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    return embedding


class _ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + self.net(x)
        return out


class Denoiser(nn.Module):
    TIME_DIM = 128

    def __init__(self, data_dim: int, n_classes: int, hidden: int, n_layers: int) -> None:
        super().__init__()
        self.null_class = n_classes  # extra embedding index = "no label" (classifier-free guidance)
        self.label = nn.Embedding(n_classes + 1, hidden)
        self.time = nn.Sequential(nn.Linear(self.TIME_DIM, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(data_dim, hidden)
        self.blocks = nn.Sequential(*[_ResBlock(hidden) for _ in range(n_layers)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, data_dim))

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) + self.time(timestep_embedding(t, self.TIME_DIM)) + self.label(y)
        out: torch.Tensor = self.out(self.blocks(h))
        return out


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@register
class DiffusionGenerator(Generator):
    name = "diffusion"
    params_model = DiffusionParams
    params: DiffusionParams

    def __init__(self, schema: Schema, seed: int = 7, **params: Any) -> None:
        super().__init__(schema, seed, **params)
        self.device = resolve_device(self.params.device)
        self.encoder = TabularEncoder(schema, exclude=(schema.target,))
        self.classes: list[str] = []
        self.class_prior = np.array([])
        self.model: Denoiser | None = None
        self.loss_history: list[float] = []
        self._alpha_bar = cosine_alpha_bar(self.params.timesteps).to(self.device)

    # ------------------------------------------------------------------ training
    def _fit(self, data: pd.DataFrame) -> None:
        p = self.params
        x = torch.from_numpy(self.encoder.fit(data).transform(data)).to(self.device)
        labels = data[self.schema.target]
        self.classes = sorted(labels.unique())
        self.class_prior = labels.value_counts(normalize=True).reindex(self.classes).to_numpy()
        index = {c: i for i, c in enumerate(self.classes)}
        y = torch.tensor(labels.map(index).to_numpy(), device=self.device)

        self.model = Denoiser(x.shape[1], len(self.classes), p.hidden_dim, p.n_layers).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=p.lr, weight_decay=1e-4)
        steps_per_epoch = max(1, math.ceil(len(x) / p.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=p.lr, total_steps=p.epochs * steps_per_epoch)

        self.model.train()
        for epoch in range(p.epochs):
            perm = torch.randperm(len(x), device=self.device)
            running = 0.0
            for i in range(steps_per_epoch):
                idx = perm[i * p.batch_size : (i + 1) * p.batch_size]
                loss = self._loss(x[idx], y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()  # type: ignore[no-untyped-call]
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                running += loss.item()
            self.loss_history.append(running / steps_per_epoch)
            if not math.isfinite(self.loss_history[-1]):
                raise FloatingPointError(f"loss diverged at epoch {epoch + 1}")
            if epoch % LOG_EVERY_EPOCHS == 0 or epoch == p.epochs - 1:
                logger.info("diffusion epoch", extra={"epoch": epoch + 1, "loss": round(self.loss_history[-1], 5)})

    def _loss(self, x0: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Epsilon-prediction objective ||eps - eps_theta(x_t, t, y)||^2 with label dropout."""
        model = self._net()
        t = torch.randint(0, self.params.timesteps, (len(x0),), device=self.device)
        noise = torch.randn_like(x0)
        ab = self._alpha_bar[t][:, None]
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        drop = torch.rand(len(y), device=self.device) < self.params.cond_dropout
        y_in = torch.where(drop, torch.full_like(y, model.null_class), y)
        return nn.functional.mse_loss(model(x_t, t, y_in), noise)

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def _reverse_process(self, y: torch.Tensor) -> np.ndarray:
        """Ancestral DDPM sampling from pure noise, optionally with classifier-free guidance."""
        model = self._net()
        model.eval()
        ab = self._alpha_bar
        alphas = torch.cat([ab[:1], ab[1:] / ab[:-1]])
        x = torch.randn(len(y), self.encoder.width, device=self.device)
        null = torch.full_like(y, model.null_class)
        guidance = self.params.guidance_scale
        for step in reversed(range(self.params.timesteps)):
            t = torch.full((len(y),), step, device=self.device, dtype=torch.long)
            eps = model(x, t, y)
            if guidance != 1.0:
                eps_uncond = model(x, t, null)
                eps = eps_uncond + guidance * (eps - eps_uncond)
            a, a_bar = alphas[step], ab[step]
            mean = (x - (1 - a) / (1 - a_bar).sqrt() * eps) / a.sqrt()
            if step > 0:
                var = (1 - a) * (1 - ab[step - 1]) / (1 - a_bar)  # posterior variance
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = mean
        result: np.ndarray = x.cpu().numpy()
        return result

    def _decode(self, label_idx: np.ndarray) -> pd.DataFrame:
        y = torch.tensor(label_idx, device=self.device)
        frame = self.encoder.inverse_transform(self._reverse_process(y))
        frame[self.schema.target] = [self.classes[i] for i in label_idx]
        return frame

    def _sample(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(torch.initial_seed())  # base class reseeds torch per batch
        return self._decode(rng.choice(len(self.classes), size=n, p=self.class_prior))

    def _sample_conditional(self, label: str, n: int) -> pd.DataFrame:
        return self._decode(np.full(n, self.classes.index(label)))

    def _net(self) -> Denoiser:
        if self.model is None:
            raise RuntimeError("denoiser is not initialised; fit or load the generator first")
        return self.model

    # ------------------------------------------------------------------ persistence
    def _save_payload(self, directory: Path) -> None:
        torch.save({k: v.cpu() for k, v in self._net().state_dict().items()}, directory / PAYLOAD_FILE)
        joblib.dump(
            {
                "encoder": self.encoder,
                "classes": self.classes,
                "class_prior": self.class_prior,
                "loss_history": self.loss_history,
            },
            directory / ENCODER_FILE,
        )

    def _load_payload(self, directory: Path) -> None:
        state = joblib.load(directory / ENCODER_FILE)
        self.encoder, self.classes = state["encoder"], state["classes"]
        self.class_prior, self.loss_history = state["class_prior"], state["loss_history"]
        p = self.params
        self.model = Denoiser(self.encoder.width, len(self.classes), p.hidden_dim, p.n_layers).to(self.device)
        weights = torch.load(directory / PAYLOAD_FILE, map_location=self.device, weights_only=True)
        self.model.load_state_dict(weights)
