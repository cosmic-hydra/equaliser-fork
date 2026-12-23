# Methodology

What makes a number from Equaliser reportable, and what does not.

## 1. The score is never alone

Every headline number ships with `n` and a 95% interval. On these fixture sizes
the intervals are wide, and that is the honest presentation: an 8-item
evaluation cannot distinguish 0.75 from 0.50 with any confidence, and a report
that prints only `0.75` invites exactly that misreading.

The interval is a seeded percentile bootstrap over per-item scores
(`stats.bootstrap_ci`, 10,000 resamples). Seeded, because two runs of the same
configuration must produce byte-identical intervals — an interval that moves
between runs is not an interval, it is noise being reported as precision.

Wilson score intervals are available (`stats.wilson_interval`) for binomial
proportions, where the normal approximation misbehaves near 0 and 1.

## 2. Comparisons are paired, and tested

Wherever a paper compares two conditions on the same items — direct answering
versus chain of thought, greedy versus self-consistency — the report includes an
exact McNemar test on the discordant pairs. Comparing two accuracies as if they
came from independent samples overstates significance, because the same items
appear in both conditions.

The report prints the discordant counts `b` and `c` alongside the p-value, so a
reader can recompute the test by hand.

## 3. Graders are deterministic, and there is no model judge

Every grader in `metrics.py` is a pure function of the prediction and the
target: normalised exact match, numeric match on the final literal, token-bounded
containment, token F1, deterministic majority vote.

No default task calls a model to grade. A judge is a second model whose error
rate is measured nowhere and reported nowhere, sitting between the subject and
its score. Where a paper's published protocol uses one, the task says so in its
"what is not implemented" section rather than substituting a quiet approximation.

## 4. Aggregation cannot lose items

`Task.evaluate` raises on a missing model output instead of skipping the item. A
silently dropped item changes the denominator, and a changed denominator is a
changed score that no one asked for.

Ties in majority voting break toward the candidate whose first occurrence came
earliest. Deterministic, and stated, because a random tie-break makes the
harness disagree with its own previous report.

## 5. Provenance

Every run writes a manifest: commit SHA, Python version, platform, seed, item
limit, the exact command, timestamps, and a `config_hash` over the
configuration. Two reports can be compared without trusting the prose around
them.

`equaliser verify <report.json>` replays a fixture report and exits non-zero if
any score moves or the config hash differs. This is the strongest claim the
harness makes about itself, and it is a check anyone can run.

## 6. Fixture versus measurement

The `fixture` adapter replays recorded outputs. It is not a model. A fixture run
validates:

- the task loads and its examples are consistent
- the prompt renders
- the grader parses what it is given
- the aggregation and intervals compute

It validates **nothing** about model capability. The report artifact carries that
warning itself, and `Manifest.is_fixture` is in the JSON, so a number cannot be
lifted out of the report without the caveat travelling with it.

A real measurement requires an adapter that actually generates
(`OpenAICompatibleModel`) and a key. Nothing else about the pipeline changes,
which is the point: the fixture exercises the same code path.

## 7. What is deliberately not claimed

- No leaderboard. These fixtures are too small to rank models, and a ranking on
  them would be noise with a table around it.
- No claim of bit-identical reproduction against the original papers. Each task
  states its deviations (reduced exemplars, synthetic items, folded feedback
  steps).
- No pass@k over executed code. Grading generated code by running it needs a
  real sandbox; a bare subprocess is not one, so that is out of scope rather
  than silently unsafe. See `tasks/passk.py`.
- No contamination analysis. Any published benchmark may be in a model's
  training data; Equaliser does not attempt to detect that, and does not imply
  otherwise.
