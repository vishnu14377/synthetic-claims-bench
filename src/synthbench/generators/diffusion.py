"""Conditional Gaussian diffusion for mixed-type tabular data (TabDDPM-style).

Differences from TabDDPM (Kotelnikov et al., 2023):
  * categoricals are diffused as one-hot vectors with Gaussian noise and decoded by argmax,
    rather than with a separate multinomial diffusion process;
  * the denoiser is a residual MLP that predicts the noise (epsilon parameterisation).

Conditioning: the target label is embedded and added to the denoiser input. During training the
label is replaced by a null token with probability `cond_dropout`, so one network learns both the
conditional and unconditional score and supports classifier-free guidance at sampling time.

Checkpointing: given a checkpoint directory, training saves model, optimizer, scheduler and RNG state
every `CHECKPOINT_EVERY_EPOCHS` epochs and resumes from it when the same fit (same data, parameters and
seed) is restarted, as after a Spot interruption. On CPU a resumed fit matches an uninterrupted one exactly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import pickle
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
CHECKPOINT_FILE = "diffusion-checkpoint.pt"
LOG_EVERY_EPOCHS = 50
CHECKPOINT_EVERY_EPOCHS = 25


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
    supports_checkpoints = True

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

        self.loss_history = []
        fingerprint = self._fit_fingerprint(data)
        start = self._resume(opt, sched, fingerprint)
        self.model.train()
        for epoch in range(start, p.epochs):
            self.loss_history.append(self._train_epoch(x, y, opt, sched, steps_per_epoch))
            if not math.isfinite(self.loss_history[-1]):
                raise FloatingPointError(f"loss diverged at epoch {epoch + 1}")
            if epoch % LOG_EVERY_EPOCHS == 0 or epoch == p.epochs - 1:
                logger.info("diffusion epoch", extra={"epoch": epoch + 1, "loss": round(self.loss_history[-1], 5)})
            if (epoch + 1) % CHECKPOINT_EVERY_EPOCHS == 0 and epoch + 1 < p.epochs:
                self._write_checkpoint(epoch + 1, opt, sched, fingerprint)

    def _train_epoch(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        opt: torch.optim.Optimizer,
        sched: torch.optim.lr_scheduler.LRScheduler,
        steps: int,
    ) -> float:
        batch = self.params.batch_size
        perm = torch.randperm(len(x), device=self.device)
        running = 0.0
        for i in range(steps):
            idx = perm[i * batch : (i + 1) * batch]
            loss = self._loss(x[idx], y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(self._net().parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        return running / steps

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

    # ------------------------------------------------------------------ checkpoints
    def _fit_fingerprint(self, data: pd.DataFrame) -> str:
        """Identifies one fit (data, parameters, seed), so a checkpoint is only resumed by the same fit."""
        digest = hashlib.sha256()
        settings = {"params": self.params.model_dump(mode="json"), "seed": self.seed}
        digest.update(json.dumps(settings, sort_keys=True).encode())
        digest.update(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes())
        return digest.hexdigest()

    def _write_checkpoint(
        self,
        epoch: int,
        opt: torch.optim.Optimizer,
        sched: torch.optim.lr_scheduler.LRScheduler,
        fingerprint: str,
    ) -> None:
        if self._checkpoint_dir is None:
            return
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "fingerprint": fingerprint,
            "epoch": epoch,
            "model": self._net().state_dict(),
            "optimizer": opt.state_dict(),
            # Plain data only. torch < 2.4 (the SageMaker image) keeps OneCycleLR's annealing function in its
            # state, which the weights_only load refuses; load_state_dict keeps the one __init__ set.
            "scheduler": {k: v for k, v in sched.state_dict().items() if not callable(v)},
            "loss_history": list(self.loss_history),
            "rng_cpu": torch.get_rng_state(),
            "rng_device": self._device_rng_state(),
        }
        final = self._checkpoint_dir / CHECKPOINT_FILE
        partial = final.with_suffix(".tmp")
        torch.save(state, partial)
        partial.replace(final)  # atomic rename: an interruption mid-write never leaves a half-written checkpoint
        logger.info("wrote checkpoint", extra={"epoch": epoch, "path": str(final)})

    def _resume(self, opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler, fingerprint: str) -> int:
        """Restore training state from the checkpoint directory; return the epoch to continue from."""
        if self._checkpoint_dir is None or not (self._checkpoint_dir / CHECKPOINT_FILE).exists():
            return 0
        path = self._checkpoint_dir / CHECKPOINT_FILE
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as err:
            logger.warning("ignoring unreadable checkpoint", extra={"path": str(path), "error": str(err)})
            return 0
        if not isinstance(state, dict) or state.get("fingerprint") != fingerprint:
            logger.warning("ignoring checkpoint from a different fit", extra={"path": str(path)})
            return 0
        self._net().load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        self.loss_history = [float(v) for v in state["loss_history"]]
        torch.set_rng_state(state["rng_cpu"])
        self._set_device_rng_state(state["rng_device"])
        epoch = int(state["epoch"])
        logger.info("resumed from checkpoint", extra={"epoch": epoch, "path": str(path)})
        return epoch

    def _device_rng_state(self) -> list[torch.Tensor]:
        if self.device.type == "cuda":
            return list(torch.cuda.get_rng_state_all())
        if self.device.type == "mps":
            return [torch.mps.get_rng_state()]
        return []

    def _set_device_rng_state(self, states: list[torch.Tensor]) -> None:
        if self.device.type == "cuda" and states:
            torch.cuda.set_rng_state_all(states)
        elif self.device.type == "mps" and states:
            torch.mps.set_rng_state(states[0])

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
