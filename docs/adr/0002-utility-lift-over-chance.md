# ADR 0002: Measure utility as lift retained over chance

**Status:** accepted

## Context

The usual utility metric is the ratio TSTR AUC / TRTR AUC. On this task the real-data model reaches AUC
0.636. A generator whose data carries no signal at all scores 0.5 / 0.636 = 0.79, which reads as
"keeps 79% of utility". The first version of this benchmark used the ratio, and TVAE generated no
readmissions at all yet scored 0.79.

## Decision

Utility is the share of the real model's lift over chance that synthetic training keeps:
`(TSTR − 0.5) / (TRTR − 0.5)`, clipped to [0, 1]. When a generator produces a single target class, the
run records `target_collapsed` and scores it at chance rather than crashing.

## Consequences

Weak generators now score near zero, which matches what their data is worth for modeling. The metric is
undefined when the real model itself is at chance; it then returns 0.
