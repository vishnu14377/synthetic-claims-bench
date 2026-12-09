# ADR 0003: Implement the diffusion model rather than depend on a research codebase

**Status:** accepted

## Context

TabDDPM's reference implementation is research code. It is pinned to old dependencies, configured
through script arguments, and has no conditional sampling API or save/load contract. The benchmark needs
a diffusion model that fits the same `Generator` interface as the SDV models, supports conditional
generation for minority augmentation, and serializes for serving.

## Decision

Implement a compact conditional Gaussian diffusion model in PyTorch (`generators/diffusion.py`, about
250 lines). It uses a cosine noise schedule, epsilon prediction, and a residual MLP denoiser. Label
conditioning uses classifier-free guidance. Categoricals are diffused as one-hot vectors with Gaussian
noise and decoded by argmax.

## Consequences

- It is simpler than TabDDPM's multinomial diffusion for categoricals. That is a known fidelity cost on
  high-cardinality columns, and it is listed in the README limitations.
- It needs more optimizer steps than GANs. It ranked last at about 2K steps and first at about 12K. The
  training budget is a first-class hyperparameter in the HPO search space.
- It owns its persistence: weights saved with `weights_only` loading, and an artifact format version
  checked on load.
