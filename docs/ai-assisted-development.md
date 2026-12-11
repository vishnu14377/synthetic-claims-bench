# How AI-generated code in this repo was reviewed

I built this project with Claude Code as a pair programmer. The rule I follow, here and at work: AI-generated
code is a draft, and it merges only after it passes the same checks as human code. This file records what
those checks were and what they caught.

## Checks

1. **Verify library APIs against current docs, not memory.** Generated code tends to reproduce older APIs.
   I checked SDV, scikit-learn and the SageMaker SDK against current documentation before writing the wrappers.
2. **Probe before building.** I ran small throwaway scripts against the installed libraries to confirm
   real input and output shapes before writing the wrappers.
3. **Tests that can fail for the right reason.** Each evaluation metric has a positive and a negative test.
   Identical tables must score 1.0. A copied training set must fail the privacy gate. A constant column must
   be trivially detectable. Shuffling a correlated column must lower the pairwise score.
4. **Sanity rows in the results.** The benchmark always includes `copy_of_train`, which must score near-perfect
   fidelity and **fail** privacy. If it ever passes, the metrics are broken.
5. **Gates in CI.** ruff (including the bandit `S` security rules), `ruff format`, `mypy --strict`, and pytest
   with an 80% branch-coverage floor run on every push on Python 3.11 and 3.12. The serving image is
   built, and the SageMaker job specs are generated in dry-run mode.
6. **Exercise the real path end to end.** Unit tests mock nothing that matters. Integration tests save a
   generator, load it back, and serve it over HTTP, because persistence bugs hide until something reloads
   an artifact.

## What review caught

- **SDV 2.x API change.** Early drafts called `synthesizer.fit(df)` and `Metadata.detect_from_dataframe(...)`,
  the SDV 1.x API. SDV 2.2 requires `{"table": df}` dicts in and returns dicts out, and the single-table
  detection helper no longer exists. A probe script exposed both before any wrapper was written. Metadata is
  now declared explicitly, which is also more correct, because auto-detection mistypes the 0/1 target.
- **Invalid metadata keys.** `computer_representation` on numerical columns is rejected by SDV 2.2's validator.
  Removed it.
- **A test that passed by luck.** The utility test's synthetic fixture had such a weak planted signal that ROC
  AUC landed at 0.599 against a 0.6 threshold. The fix was to strengthen the fixture's signal so the test
  measures the model rather than noise, not to lower the threshold.
- **A metric that flattered bad models.** The first utility metric was TSTR AUC ÷ TRTR AUC. Reviewing the first
  full results showed TVAE, whose synthetic data contained no positive rows at all, still scoring 0.79 "utility",
  because a useless model gets AUC 0.5, not 0. The metric now measures lift retained above chance:
  (TSTR − 0.5) / (TRTR − 0.5). TVAE correctly drops to 0, and the composite score and rankings were recomputed.
- **A crash that would have hidden a finding.** The first full run crashed when TVAE generated no minority-class
  rows, and it lost the earlier models' results with it. Collapse is now recorded as a result (chance-level
  utility plus a `target_collapsed` flag), and results are written after every model.
- **CTGAN batch-size constraint.** CTGAN requires an even `batch_size` that is a multiple of `pac` (10 by
  default). The HPO search space uses only valid values rather than letting trials fail at runtime.
- **A persistence bug only a reload exposes.** Saving SDV models worked, but `CTGANSynthesizer.load` no longer
  exists in SDV 2.x; loading moved to `sdv.utils.load_synthesizer`. Unit tests that only saved would have
  passed. The serving integration test loads the artifact into the HTTP service, and it failed on the first
  run. Loading now uses the module-level function and checks the loaded type.
- **Test isolation.** A test that registered a deliberately failing generator leaked it into the global
  registry, which broke an unrelated test depending on run order. The registration is now scoped to the
  test with `monkeypatch`.
- **SageMaker image availability.** I confirmed the `pytorch-training:2.3-gpu-py311` image resolves for the
  pinned `framework_version`/`py_version` before writing the launcher.

## What a second review caught

After the first results were published, I had the code reviewed again against how SageMaker actually runs
it. That review found six problems the tests did not cover. Each is fixed and now has a test:

- **Tuning trials would have failed at startup.** SageMaker Automatic Model Tuning adds a
  `_tuning_objective_metric` hyperparameter to every trial. The entry point passed every unknown flag to the
  generator's params model, which rejects unknown keys. SageMaker-reserved keys are now dropped first, and an
  integration test runs the entry point with the flags a tuning trial receives.
- **Early stopping could never fire.** `synth_score` needs a full evaluation, so it is printed once, after
  training. Automatic early stopping acts on objective values reported during training, so it had nothing to
  act on. It is now explicitly off, and the docs no longer claim savings it couldn't deliver.
- **No checkpoints on Spot.** Jobs had a two-hour `max_run` and no checkpoint, so a Spot interruption late in
  a long diffusion fit lost everything. Diffusion now checkpoints and resumes, and a test checks that a
  resumed fit matches an uninterrupted one weight for weight.
- **Generated rows were conformed, not validated.** Despite the contract docstring, sampling only coerced
  types: a null category would have become the string "nan" and an unknown label would have passed through.
  Output is now validated before it is conformed.
- **A hard-coded constant.** The CTGAN check used 10 instead of the configured `pac`, and missed CTGAN's
  separate even-batch requirement.
- **The privacy gate ignored the tail.** `too_close_rate` was reported but not gated. It now is. The published
  pass/fail results don't change, but TVAE now fails on two counts instead of one.

A review of those fixes found one more serious problem. The SageMaker image runs PyTorch 2.3, whose
`OneCycleLR` keeps a function in its saved state. The checkpoint loader uses `weights_only=True`, which refuses
to unpickle functions, so in the container every resume would have quietly started from epoch 0. The
resume test passed only because the development environment runs a newer PyTorch. The checkpoint now stores
only plain scheduler data, and the resume test also runs with a scheduler that behaves like 2.3. The same
review moved contract failures in generated output from HTTP 422 to a logged 500, since the model is at fault,
not the caller. It also added milliseconds to job names so two jobs started in the same second can't collide,
and tightened tests that would have passed against the old code.

## What I would not delegate

Metric definitions, the privacy gate threshold, and the train/holdout protocol (one row per patient, holdout
never shown to a generator) are design decisions, not code-generation tasks. They get line-by-line review, a
written rationale ([ADRs](adr/)), and a negative test each, because a subtle error there produces convincing
but wrong results.
