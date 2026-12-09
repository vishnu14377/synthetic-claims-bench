# ADR 0001: Privacy is a gate, not a score component

**Status:** accepted

## Context

The composite score averages fidelity and utility. Privacy could have been a fifth term. But a generator
that copies training rows gets near-perfect fidelity and utility. Averaging would let those terms outweigh
the privacy failure, and the model that is least safe to release could rank first.

## Decision

Privacy is reported separately as pass/fail and excluded from the score. A model passes when its synthetic
rows are no closer to training records than unseen real patients are (distance-to-closest-record ratio
≥ 0.9), and its exact-match rate is within 1.5× of the holdout's own rate. Thresholds live in config
(`evaluation.privacy_gate`).

Every run includes a `copy_of_train` baseline. It must fail the gate, which proves the gate works on that
dataset.

## Consequences

- In the published benchmark, TVAE has respectable marginals but fails the gate.
- HPO maximizes `synth_score`. `privacy_pass` is emitted as its own metric, and registered models start
  as `PendingManualApproval` so a reviewer checks it before deployment.
- DCR is a heuristic. Releasing data outside the organization still needs a membership-inference test or
  differentially private training.
