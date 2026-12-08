# Harbor comparison criteria: family-balanced-v1

The primary question is: **Does the RL checkpoint produce better verified CUDA submissions than the base model under the same mini-swe-agent budget?**

The primary score measures correctness across balanced case families. Full-task success and speed remain separate outcomes with their original requirements. A higher score supports a claim of improved verified submission quality; a speed claim requires fully correct kernels and measured speed gains.

## Primary score

For each completed episode, let **C_family** be the mean of its three family correctness rates. Every family has weight 1/3, irrespective of its number of cases. All original checks still run.

| Task | Case family | Checks | Weight |
|---|---|---:|---:|
| TopK | Contract and edge cases | 64 | 1/3 |
| TopK | Production shapes, normal inputs | 12 | 1/3 |
| TopK | Production shapes, varied distributions | 120 | 1/3 |
| Contours | Exhaustive 3×3 topologies | 1,024 | 1/3 |
| Contours | Structure, patterns and edge shapes | 96 | 1/3 |
| Contours | Full-size scored shapes and density variants | 36 | 1/3 |

The versioned assignments are in `family_rewards.catalog`. Unknown, missing or duplicated case identities and unexpected input seeds fail validation. In the current raw-count reward, 88.6% of contour checks are 3×3 masks; balancing prevents their count from setting almost the entire score. These weights express the chosen task priorities; they are fixed before the model comparison, not fitted to observed model gains.

The episode score **F** is:

- Policy-ineligible or invalid submission: **0**.
- Some correctness checks fail: **0.80 × C_family**.
- All correctness checks pass: **0.80 + 0.15 × S + 0.05 × B**.

**S** and **B** retain the existing graded reward definitions and original speed thresholds. No speed credit is given without complete, correct timing evidence. Input mutation and policy violations force F to zero even if some cases pass. Infrastructure failures and incomplete eligible grades are unresolved trials, never fabricated zero scores.

The study's primary result is the **mean episode F for each task, followed by an equal-weight mean of the two task means**. Report the RL-minus-base difference in score points. Do not pool all correctness checks across tasks or treat those checks as independent model trials.

## Evidence that explains the improvement

Show one comparison table with base, RL, difference and uncertainty, with rows for:

1. The primary family-balanced score, overall and per task.
2. Each correctness family's pass fraction, plus its assessed coverage.
3. Valid-artifact rate and automated policy-eligible rate, using all planned episodes as denominators.
4. Full-correctness rate and original full-task success rate B.
5. Speed diagnostics only for fully correct, completely timed submissions, with the eligible sample count shown.

Unassessed correctness is marked unassessed. It does not become a measured family accuracy. Policy-ineligible episodes still contribute zero to the primary score and remain in its denominator.

The account of the result follows the evidence. If improvement is confined to small topology cases, say that. If full-size correctness improves, show its family row. If both policies still have B=0, do not describe the result as more tasks solved or as kernels beating the reference. Report any task regression beside the aggregate.

## Matched comparison contract

- **Policies:** the pinned Qwen2.5-Coder model in the selected training configuration versus one frozen, real RL adapter on that same base. Both use the same NF4 quantization and runtime. Synthetic optimizer-smoke adapters are ineligible. The initial 1.5B attempt was superseded after eight completed graded episodes all scored zero and additional rollout inspection showed repeated setup/format failures. The pinned 3B variant uses the clearer `cuda-ready-v2` system prompt. This choice uses training evidence only, and the final report must name the selected model. Base and RL receive exactly the same selected prompt and budgets.
- **Checkpoint choice:** fix the checkpoint before the final evaluation, using the training budget or a separate development set. Final evaluation outcomes never enter the optimizer or select a checkpoint.
- **Harness:** identical mini-swe-agent version, system/task prompts, initial files, tool access, context management and retry rules.
- **Budgets:** initially the existing 6 actions, 5,120 prompt tokens per turn, 2,048 output tokens per turn, 180 seconds per command, 3,600 seconds per episode, temperature 0.8, top-p 1 and top-k 0. Any revised budget applies to both policies and defines a new comparison.
- **Seeds:** paired generation seeds and paired grader-input seeds for base and RL, disjoint from training and development seeds. Save the full seed manifest before starting.
- **Hardware:** same Jetson and frozen grader image; run GPU phases sequentially. Alternate which policy runs first across seed pairs. Each candidate's speed normalization uses the same trusted reference protocol.
- **Outcomes:** grade the final artifact from every planned episode. Format errors, invalid code and unsuccessful attempts remain in the denominator. Never select only the best generated kernels.
- **Infrastructure:** retain failed attempts and diagnostic logs. Retry the same manifest entry under a predeclared retry limit; if it remains unresolved, the study is incomplete. Do not replace difficult seeds or silently shrink the denominator.

Use a separate four-pair-per-task development pilot to estimate runtime and variance. For the first final comparison, plan **20 paired generation seeds per task**: 40 episodes per model, 80 total. Freeze that count before final outcomes are examined. This is an initial comparison budget, not a promise of enough power to detect a small gain.

Report a 95% paired, task-stratified percentile bootstrap interval for the primary score difference, using 10,000 resamples with analysis seed 73021. Each resample draws whole seed pairs with replacement within each task, takes that task's mean RL-minus-base difference, then averages the two task means equally. Show all per-pair differences. If the bootstrap is degenerate or fewer than the planned 20 independent pairs per task complete, label the uncertainty unresolved rather than presenting a zero-width interval as certainty. Use 95% Wilson intervals for each model's per-task full-success rate. A headline improvement needs a positive observed difference whose interval excludes zero; an interval containing zero or unresolved evidence is reported as inconclusive. Per-family and speed outcomes are explanatory diagnostics, not extra independent significance tests.

The result sentence should be filled from the frozen comparison: "On these two full tasks, the RL checkpoint improved the equally weighted family score from [base] to [RL], a difference of [delta] points (95% paired interval [low, high]), under the same mini-swe-agent budget. The gain came from [observed families]; full-task success was [base B] versus [RL B]." Use "the observed difference was inconclusive" when the evidence does not support improvement.

## Scope of the claim

Both policies are evaluated on the same two full tasks used in training. Fresh generation and input seeds measure task-specific improvement. Some masks and edge cases are deterministic, so new seeds do not make the entire deck unseen. Broad kernel-writing generalization would require a separately frozen, withheld shape/topology bank or new tasks.

One successful checkpoint comparison supports a claim about that checkpoint. A claim about the reliability of the RL procedure needs independent training runs as well.

## Current implementation and readiness

`python -m rlvr.family_rewards` computes this score from protected complete-deck graded-v1 reports. `python -m rlvr.harbor_tasks` creates versioned ARM64 Harbor packages whose `tests/test.sh` invokes the protected full-deck grader and publishes F in `reward.txt`. The original task packages under `tasks/` retain their binary behavior as a separate benchmark version.

The Harbor wrapper writes F only after a valid protected report exists, with raw graded reward, C_family, C_raw, S, B, per-family counts and source/report hashes alongside it. The comparison manifest pins model/adapter identity, runtime/task hashes, image and budgets. Infrastructure failure leaves the trial unresolved rather than writing reward zero. `rlvr.harbor_eval` runs actual Harbor trials through the same local mini-swe-agent implementation used for training, and produces the paired summary and report.

The evaluation initializer requires a finished declared training run with at least one verified-reward optimizer update. It checks the checkpoint's source group and rewards, and rejects absent or synthetic optimizer-smoke adapters. Consult the run's `state.json` for current training readiness. Implementing the scoring protocol or passing infrastructure controls does not establish a model improvement.

Example report scoring:

```bash
python -m rlvr.family_rewards --task opencv-contours \
  --report path/to/protected-result.json --output path/to/family-score.json
```
