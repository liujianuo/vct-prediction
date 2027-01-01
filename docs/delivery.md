# Delivery surface

> Archived verbatim from `README.md` at commit `22e242f`
> (2027-01-01). Sections keep their original numbers; the
> [section map](README.md#section-map) locates every old
> section.

**Contents**

- [13. Delivery surface](#13-delivery-surface)
  - [13.1 The frozen contract](#131-the-frozen-contract)
  - [13.2 Export and presentation](#132-export-and-presentation)

## 13. Delivery surface

### 13.1 The frozen contract

The boundary between the prediction system and every layer above it is the
`Predictor` class in `drivers/predict.py` and its `predict()` method. **That
contract does not change.** Implementation below the line is free to be
rewritten, covering which models are fitted, how the veto is enumerated, and even
whether `predict.py` remains the module housing the machinery, as long as the
method keeps behaving as documented. Consumers depend on the *method*, never on
the module: no importing private helpers, and no reaching around `predict()` into
`models/` or `features/` to recompute something already present on the result.

Change is **additive only**, meaning new optional keyword arguments with defaults
and new fields on the returned dataclasses. That is how `top_vetos`, `top_n`,
`event_name`, `series_stage`, `pre_debut_entries` and `cold_start_priors`
arrived. Removing or renaming a parameter or field, changing a
default's meaning, reordering a probability vector, or narrowing a type is not
permitted, regardless of what it would simplify downstream.

```python
Predictor(output_dir, version, *, n_samples=30, seed=2026, ci_level=0.9,
          bootstrap_models=None, pre_debut_entries=None,
          cold_start_priors=None)   # loads tables and artifacts once

result = predictor.predict(
    team_a, team_b, best_of, map_pool, as_of_date, *, top_n=10,
    event_name="VCT 2026: EMEA Stage 2", series_stage=None,
)
```

`PredictionResult` carries:

| Field | Contents |
|---|---|
| `predicted_veto` | the deterministic greedy veto sequence |
| `per_map` | one `PerMapPrediction` per played map: four probabilities, epistemic `interval_low` and `interval_high`, and `n_games_backing` |
| `series` | a `SeriesPrediction`, holding scoreline probabilities in `outcome_order` |
| `veto_sensitivity` | a `VetoSensitivity`, holding the structural bands, `mean_band_width`, and the weighted mean and variance |
| `top_vetos` | up to 5,040 `RankedVetoPrediction` entries, each a `veto_probability` plus a full conditional `PredictionResult` |

Two asymmetries are deliberate and documented rather than accidental. The greedy
`predicted_veto` is **not assumed to be the top-ranked entry**. The two are
computed independently, and the listing honestly reports where the greedy veto
lands. And each ranked entry's own `veto_sensitivity` is `None`, because a
*fixed* veto has no Monte Carlo spread and conflating the two uncertainty
channels would be a category error.

The CLI supports both one-shot use and a persistent JSONL stream mode via
`--stream`, which builds the `Predictor` once and answers a query stream,
amortising the table and artifact load across many queries.

### 13.2 Export and presentation

`presentation/` is a separate node in the dependency graph with exactly one
permitted edge into `drivers/`, namely the public surface of `drivers/predict.py`,
and that restriction is enforced by test rather than by convention. The package
holds a JSON-Schema-validated wire contract in `presentation/contract.schema.json`,
derived display quantities, artifact reshaping with team-name resolution, and the
per-map **leverage** attribution in `presentation/leverage.py`. For every map the
latter reports `p_played`, `p_a_given_played`, `p_a_given_not`, their `swing`,
whether that swing sets `flips_favorite`, and `n_vetos_backing`.

`drivers/export_predictions.py` writes a validated JSON artifact atomically, by
schema-checking, then writing a temporary file in the target directory, then
calling `fsync` and `os.replace`. Upcoming fixtures veto over the era pool
covering their own `scheduled_at` UTC calendar date (not the export's as-of
date), so a fixture scheduled after a pool rotation is forecast on the new
era's pool as soon as it is listed. It applies a per-fixture failure taxonomy and a
`--max-failure-fraction` abort that writes nothing rather than a partial
artifact.

Because the top-N listing covers only part of the 5,040-sequence space, the
artifact carries `coverage_mass` explicitly, and the interface is required to show
it, so that the ranked list reads as *partial* rather than as a complete
decomposition that ought to sum to one.

A Next.js and TypeScript frontend under `web/`, in strict mode with no `any` and
hand-rolled SVG charts rather than a charting library, consumes the artifact. It
provides a fixture list and a match detail view carrying the overall result, the
ranked veto list, and its expanded per-veto detail, covered by the Vitest suite
under `web/`. Fixtures the export flags with `bo5_unvalidated` are **marked, not
omitted**: the fixture list appends a muted "experimental format" suffix, and
the match detail view shows a short caveat above the numbers. Both key on the
exported flag (never on the literal `best_of`), so validating Bo5 later needs
no frontend change.

Each fixture also carries a one-or-two sentence **narrative**, generated in the
export by `presentation/narrative.py` and shown at the top of the match view's
Tier A. It picks one of four deterministic branches — decline, a map that flips
the favourite, an odds range across the ranked vetos, or "little effect" — from
the same numbers the page already shows. The thresholds live in `config.json`
under `narrative`, fixed in advance and deliberately not tuned to real output;
an LLM layer, if ever built, is a separate endpoint (presentation-layer
specification §10, a local design document; not README §10).

A `/methodology/` page explains how the model works (the two stages, the
ranked veto list, all-region training with league strengths, and the
cold-start rating and strength fill-in), how forecasts are made (features
use only earlier matches, one forecast per match, and an append-only log),
the daily retrain, how well it does (the held-out metrics tables or the
empty state), the things that look like bugs but aren't (sampled versus
exact, uncertainty ranges when intervals ship, coverage and a v1-only
discrepancy item) and how much to trust it. It renders the held-out
evaluation numbers only from `artifact.metrics` (the committed
`metrics_summary.json`, P21a), and shows an empty state until that file is
committed.

**Results view (P34).** Completed matches are listed on the Past events page
and on each event page, grouped by event (newest first), each row linking to
the same `/match/<id>/` route fixtures use. A result page shows the actual
score, the frozen forecast beside it, the predicted-vs-actual veto step by
step, the series-score distribution with the actual score highlighted, and
the per-map four-way prediction against each map result.

**Site navigation (P41b).** Every page carries a header with a wordmark and a
tab bar (**Home** `/`, **Events** `/events/`, **Past events** `/past/`,
**Methodology** `/methodology/`), plus a skip link and wrapping tabs on
narrow screens. Home lists `artifact.home.match_ids` in order under a heading
chosen by `home.mode`: "This week" or "Next N days" for `window`, "Next
fixtures" with the first-to-last date range for `next`, and an "Upcoming
fixtures" empty state pointing at Events and Past events for `empty`. Events
lists current then upcoming events with their fixtures; Past events lists
completed events, each previewing its newest five results with an "All N
results" link; `/events/<key>/` serves every event (fixtures and/or results)
regardless of status, statically generated for each event key with a `_none`
off-season placeholder. Event and match detail pages keep the same chrome:
an event page marks Events current (`aria-current="true"`) or Past events
when completed; a fixture page marks Events; a result page marks Events when
its event is current or upcoming and Past events when it is completed or not
found. The 404 page has the header with no tab current, and no page loads
the artifact from the 404.

Every screen also carries a client-side stale-data banner: when the artifact's
`generated_at` is more than 14 days old against the viewer's clock, the page
warns that the automatic update may have stopped. The cutoff is judged in the
browser after hydration (not at build time, which would keep serving a "fresh"
page after a broken export), so without JavaScript there is no banner by
design — the always-visible `generated_at` freshness line is a separate
milestone.

---

