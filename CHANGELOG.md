# Changelog

## v0.3.1 — 2026-12-10

- Make T4 training → frozen Jetson evaluation the only supported workflow.
  Retire Jetson training instructions and the old 36-group experiment recipe.
- Point every setup and evaluation guide to the T4-to-Jetson workflow; name the
  Jetson bootstrap output an evaluation environment.
- Keep model, harness, training, evaluation and verifier code, dependencies,
  measured results and released adapter bytes unchanged from v0.3.0.

## v0.3.0 — 2026-12-10

- Publish a reproducible two-program duration study: T4 RL training and frozen
  Jetson evaluation, with all 160 paired episode records and training rewards.
- Report +35.5% relative graded-score improvement on the historical test suite;
  fully correct test attempts remain 0/64 for both policies.
- Add the generated repair suite, short-action mini-swe-agent interface, resident
  QLoRA updates, portable NF4 identity checks and T4 grouped-attention support.
- Add checkpoint selection, exact optimizer rollback, numerical preflight,
  cross-device verifier conformance and released-checkpoint reproduction tools.
- Release clean model-file cache pages before loading on Jetson. Retain the
  native expandable allocator for full Harbor tasks; explicitly select the
  asynchronous allocator for the shorter duration study.
- Preserve the three standalone Harbor tasks and their graded-only reward.
  Regenerate verifier files with explicit SM75/SM87 support and case-deck hashes.

## v0.2.0 — 2026-12-08

Three standalone Harbor CUDA repair packages, fresh-install validation on Jetson,
protected verifier controls and full-budget QLoRA diagnostics.

## v0.1.0 — 2026-12-08

Initial public experimental release.
