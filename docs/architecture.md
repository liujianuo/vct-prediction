# System architecture and repository layout

> Archived verbatim from `README.md` at commit `22e242f`
> (2027-01-01). Sections keep their original numbers; the
> [section map](README.md#section-map) locates every old
> section.

**Contents**

- [2. System architecture](#2-system-architecture)
- [15. Repository layout and engineering process](#15-repository-layout-and-engineering-process)
  - [15.1 The dependency graph](#151-the-dependency-graph)
  - [15.2 Process](#152-process)
- [Licence](#licence)

## 2. System architecture

```
Upcoming match (Team A, Team B, Bo3/Bo5, map pool, as-of date)
        |
        v
+-----------------------------------------------------------+
| STAGE 1 - Veto predictor                                   |
|  conditional logit over the shrinking candidate set        |
|  ban model + pick model + forced decider                   |
|  -> distribution over 7! = 5,040 full veto sequences       |
+-----------------------------------------------------------+
        |  sampled for the marginal, enumerated exactly for the ranking
        v
+-----------------------------------------------------------+
| STAGE 2 - Map outcome model                                |
|  ordinal (proportional-odds) logit over 14 features        |
|  (13 in the v1 development model)                          |
|  + one-parameter temperature calibration                   |
|  -> 4-way distribution per played map                      |
+-----------------------------------------------------------+
        |  collapsed to a per-map binary (regulation + OT per side)
        v
+-----------------------------------------------------------+
| STAGE 3 - Series aggregator                                |
|  exact recursion over (a_wins, b_wins, map_index)          |
|  averaged across veto sequences, weighted by sequence prob |
|  -> scoreline distribution (Bo3: 4 outcomes, Bo5: 6)       |
+-----------------------------------------------------------+
```

Two deliberate choices about *exactness*:

- **Stage 3 enumerates; it never simulates.** Scoreline probabilities from
  ordered per-map win probabilities are a cheap recursion over
  `(a_wins, b_wins, map_index)`, shared by Bo3, Bo5 and Bo7. Simulating would
  only add Monte Carlo variance to a quantity available in closed form.
- **The veto *ranking* enumerates too.** A 7-map pool has six chosen steps and
  one forced decider, giving exactly `7! = 5,040` sequences. Each sequence's
  joint probability is the product of its per-step conditional-logit
  probabilities, with the forced decider contributing 1.0, so the top-N listing
  is deterministic and free of any random number generator. Only the Stage-3
  *marginal* still samples, at 30 ancestral draws by default, because
  marginalising a full Stage-2 pass over 5,040 sequences is not worth its cost.

**The live system.** The deployed predictor instantiates this architecture
as follows.

- *Corpus.* The rolling all-region `world` dataset (§3.1), rebuilt by the
  scheduled workflow from the tracked-events registry (§14.8a).
- *Map model.* The `m48_sep_wide` model form (§6.8, §6.12): the thirteen
  development features plus a hierarchical, as-of region-strength
  differential, an ordinal logit at L2 λ = 1.0, and one out-of-fold
  temperature refitted at every retrain. The `model_form.json` sidecar
  selects this serving path; without it the 13-feature v1 path is used.
- *Veto models.* Ban and pick conditional logits trained on all regions
  with per-match tag derivation and observed veto pools (§6.6).
- *Cold start.* A new or rebuilt team receives a player-based starting
  Elo instead of the flat 1500 (§3.8). The same offset shifts its six
  other team-strength features along their league-wide relation to Elo
  (§5.4), so a cold side carries a consistent strength gradient.
- *Train/serve parity.* Training, the bootstrap replicates, the promotion
  gate and serving use the same feature builders, whose single-row and
  batched paths are bit-identical, and the same in-corpus cold-start
  priors.
- *Retraining.* The daily chain retrains only when new completed matches
  exist. A candidate replaces the served model only if it passes a paired,
  noise-aware promotion gate on the held-out split (§14.7); otherwise the
  previous model is restored.

---

## 15. Repository layout and engineering process

### 15.1 The dependency graph

```
utils/          leaf-level utilities: config, table I/O, scoring, as-of queries,
                chronological splits, series-path recursion
   ^
features/       trainable point-in-time estimators. May depend downward on
                utils/, never sideways on each other. Logic shared by two
                features is lifted into _shared.py or round_detail.py.
   ^
models/         fitted model families. _shared.py holds the common feature
                assembly, standardiser, and optimiser constants.
   ^
evaluation/     pure metric and diagnostic modules, with no sibling imports
   ^
presentation/   wire contract, derived quantities, reshaping, leverage. Exactly
                one permitted edge into drivers/, namely the public surface of
                drivers/predict.py, and no features/ or models/ import at all.
   ^
drivers/        CLI entry points, deliberately not a node in the graph
```

The rules above are not a style guide. They are **executable assertions** in
`tests/test_module_boundaries.py`, read from module *source text*, so that a rule
holds even for a module whose import would be broken by the very violation under
test. The single permitted intra-`utils/` exception, where `asof.py` imports a
`Path` constant from `table_io.py`, is named explicitly, as is every
shared-module carve-out.

The governing principle is that `utils/` is reserved for genuine leaf-level
utilities. Code that implements a *trainable feature*, meaning an estimator that
a later model consumes, is not a utility and lives under `features/`. This
distinction was enforced retroactively by a dedicated refactor, after `utils/`
began accumulating estimators.

### 15.2 Process

The project is built through a file-based plan, build, review and fix loop in
which state passes through files in the repository rather than through chat
memory. Durable milestones live in a roadmap, an append-only log identifies the
active task, and each task owns a directory carrying its checklist and, where
review found problems, its findings. The review phase re-runs the test suite
itself rather than trusting an earlier phase's self-reported result.

As of 2026-12-27 (counted from the local task log and the repository):

| Metric | Value |
|---|---|
| Tasks completed | 167 |
| Reviews returning findings, requiring a fix pass | 95 |
| Fix passes ending blocked | **0** |
| Commits | about 870 |
| Tracked Python files / lines, including tests | 294 / about 257,000 |
| Python tests | 3,755 fast, plus 41 slow real-data tests |
| Frontend tests | 569 across 65 files |

Review returned findings 95 times across 167 tasks, which is the point of
separating the roles. Every function, method and class carries a
docstring stating what each parameter is, what is returned, what the code
actually does, and every exception it can raise, including ones propagated from
its calls. Docstrings are updated whenever a signature or raise-set changes, so
they cannot go stale.

---

## Licence

MIT. See `LICENSE`.
