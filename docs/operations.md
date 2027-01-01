# Operations: prediction, export, pipeline and deployment

> Archived verbatim from `README.md` at commit `22e242f`
> (2027-01-01). Sections keep their original numbers; the
> [section map](README.md#section-map) locates every old
> section.

**Contents**

- [14.5 Prediction and export](#145-prediction-and-export)
- [14.5a Upcoming fixtures (P17)](#145a-upcoming-fixtures-p17)
- [14.5b Forecast log (P30)](#145b-forecast-log-p30)
- [14.5c Retrospective forecasts (P32)](#145c-retrospective-forecasts-p32)
- [14.5d Team identity (P39a/P39b)](#145d-team-identity-p39ap39b)
- [14.5e Event index and home window (P41a)](#145e-event-index-and-home-window-p41a)
- [14.5f Data backing and veto impact (P43/P44)](#145f-data-backing-and-veto-impact-p43p44)
- [14.7 Pipeline script](#147-pipeline-script)
- [14.8 Scheduled refresh workflow — live all-region job](#148-scheduled-refresh-workflow--live-all-region-job)
  - [External scheduler (P45)](#external-scheduler-p45)
  - [Metrics summary workflow (task 167)](#metrics-summary-workflow-task-167)
- [14.8a Event discovery and tracking (P36)](#148a-event-discovery-and-tracking-p36)
- [14.8b Live all-region job (P37/P38)](#148b-live-all-region-job-p37p38)
- [14.9 Deployment (Vercel)](#149-deployment-vercel)
- [14.10 Production hardening (P25)](#1410-production-hardening-p25)

### 14.5 Prediction and export

```bash
python -m drivers.predict --version v1 --team-a 397 --team-b 20085 \
    --best-of Bo3 --as-of-date 2026-08-23T12:15:00 --top-n 10

# persistent session: one load, many queries
printf '%s\n' '{"team_a":"397","team_b":"20085","best_of":"Bo3","as_of_date":"..."}' \
  | python -m drivers.predict --version v1 --stream

# scrape the upcoming schedule first, then export it by default
python -m drivers.scrape_fixtures --version v1
python -m drivers.export_predictions --version v1
cd web && npm install && npm run dev:live   # reads ../data/v1/predictions.json
```

`--fixtures PATH` (e.g. the hand-maintained `fixtures.json`) overrides the
default. `fixtures.example.json` documents the fixture-file shape. The
scrape-fixtures-then-export pair above is the tail of
`scripts/pipeline.sh refresh` (see §14.7).

`--site-version S` (additive, default `--version`) splits the export paths:
the output `predictions.json`, the `forecast_log.jsonl` and
`results_archive.json` reads come from `data/<S>/`, while the `Predictor`,
all tables, `model_provenance.json`, `metrics_summary.json`, the default
fixtures path and `dataset_version` stay on `--version`. `data/v1/` is the
site directory (a historical name) and the live export is
`--version world --site-version v1`; `predictions.json.dataset_version` is
`"world"` and `model_version` comes from
`data/world/model_provenance.json`. For a model-form version (a
`model_form.json` sidecar) the null-interval count is logged at INFO with
"model-form version: bootstrap intervals are not produced" when no
`model_form_bootstrap_replicates.json` exists; when that file exists but
intervals are still null (a stale fingerprint / soft suppression) it is logged
at WARNING naming `train_bootstrap_replicates.py`.

`--team-a`/`--team-b` are vlr.gg **page ids**; the predictor maps each to
its identity feature key at the as-of date (same-date side, else the
latest strictly-before side, else the id unchanged). A teardown that
happens after a team's last scraped match and before a fixture cannot be
seen (fixtures have no rosters), so that fixture uses the last known
identity.

**Metrics block (P21a).** The artifact's `metrics` object is the committed
`data/<version>/metrics_summary.json`, embedded verbatim — the one curated
copy of the held-out evaluation numbers (per-map, series and veto step
metrics), mapped from the five raw evaluation reports by
`presentation/metrics.py`. When the summary file is absent the export ships
`metrics: {}` and logs a WARNING; when it is present but malformed the export
aborts. The Metrics summary workflow regenerates it after each promoted
CI retrain (§14.8); the manual runbook in §14.7 covers v1 and recovery.

**Results block (P33).** The artifact carries `contract_version: 7` and a
top-level `results` array alongside `fixtures` (every upcoming fixture now
carries `status: "upcoming"`). Contract v7 adds `display_levels`, plus
`Fixture.data_backing` / `veto_impact` and `Forecast.data_backing` /
`veto_impact` (see §14.5f). Contract v6 adds `events`, `home`, and the
per-record `event_id`/`event_key` (plus `Fixture.in_home_window`) fields
(see §14.5e). Contract v5 adds the required-nullable
`Team.tag` / `Team.logo` / `Team.color` identity fields (see §14.5d); the
frozen `forecast` block and the forecast log store identity-stripped
fixtures, so forecasts are unchanged. Contract v4 adds
`Comparison.veto_aligned_actions` and `Comparison.veto_step_swapped` and
makes the veto comparison stage-aligned (P35): a veto is compared in stages
of two consecutive steps (the decider stands alone, and a stage where one
team acts twice is never swapped), the two predicted steps of a stage are
swapped when their acting teams are the reverse of the actual stage's so
each row lines up with the team that actually acted, and
`veto_step_matches`, `veto_steps_matched` and `actual_veto_rank` count
matches on those aligned rows and entries while `forecast.top_vetos` keeps
its original order. Contract v3 had added the per-map comparison's
`probabilities`, `p_a_wins_map` and `n_games_backing` fields plus
`Comparison.predicted_score_index`. A completed match is in scope when its
`match_id` has at least one forecast-log entry OR its `event_name` appears in
the config key `results_scope.event_names` (default
`["Valorant Champions 2026"]`; the exact Champions Shanghai 2026 event string
is confirmed when M47.1a scrapes it). Each in-scope completed match is
exported with its actual result read from the materialised tables — veto
sequence with acting teams resolved through `TEAM_ABBREVIATION_TO_ID`,
per-map scores with the OT label (`min(a_score, b_score) >= 12`), and series
score — oriented to the frozen forecast's `team_a`/`team_b` when a usable
pre-match forecast is used (else to the matches table's team1/team2). When no
usable forecast exists, the match is still exported with `forecast: null`,
`comparison: null` and a reason code (`no_logged_forecast`,
`no_pre_match_forecast`, `forecast_teams_mismatch`,
`forecast_best_of_mismatch`, `forecast_invalid`); a schema-invalid frozen
forecast degrades to `forecast_invalid` rather than aborting the export.
Forecast provenance (`forecast_kind`, `cutoff`, `logged_at`, `model_version`,
`dataset_version`) comes from each match's own log entry, never from the
artifact's top-level `model_version`, and every comparison scalar is computed
in Python. An upcoming spec whose `match_id` is already in `results` is
dropped from the upcoming loop (and is not counted as attempted).

### 14.5a Upcoming fixtures (P17)

```bash
python -m drivers.scrape_fixtures \
    [--event-url URL ...] [--output-dir data] [--version v1] \
    [--select-version NAME] [--out PATH]
```

Resolves the scheduled (not yet played) matches for the configured
`fixture_event_urls` (the legacy `?group=upcoming` variants in `config.json`),
or for the registry-selected events with
`--tracked-events tracked_events.json --event-policy PATH` (the refresh
default; see §14.8a), and writes them to
`data/<version>/upcoming_fixtures.json`. `--select-version NAME` (additive,
default `--version`) picks the policy version key used only for
`select_events`; the output path still follows `--version`. The live tail
runs `--version world --select-version site`, so fixture scope follows
`event_discovery.json` `versions.site` while the file lands under
`data/world/`.

```json
{"fixtures": [{"match_id": "...", "event": "...", "scheduled_at": "...",
               "best_of": "Bo3", "team_a_id": "...", "team_b_id": "...",
               "team_a_name": "...", "team_b_name": "...", "url": "..."}],
 "scraped_at": "...", "source_event_urls": [...]}
```

The six `match_id`/`event`/`scheduled_at`/`best_of`/`team_a_id`/`team_b_id`
keys are exactly the P5 export's D2 fixture shape; the extra
`team_a_name`/`team_b_name`/`url` keys are ignored by the export.

The resolver never reads or writes the M7 page/match caches
(`fetch_page(..., use_cache=False)`): schedules move and a listed match
becomes completed once played, so a cached upcoming page would poison the
completed-match scraper. Politeness is otherwise unchanged (one robots.txt
fetch per run, `assert_allowed` on every URL, `POLITE_DELAY_SECONDS` before
every fetch but the first).

The write is all-or-nothing. Exit codes: `0` success (including off-season
`"fixtures": []`), `1` fetch/parse failure, `2` robots.txt fetch failure,
`3` robots-disallowed-only; any nonzero code writes nothing. This file is the
export's default input (`python -m drivers.export_predictions --version v1`).

### 14.5b Forecast log (P30)

Every export is followed by `python -m drivers.append_forecast_log`, which
freezes each upcoming fixture's prediction into the append-only
`data/<version>/forecast_log.jsonl` (one JSON object per line), committed by
the refresh bot alongside `predictions.json`. Nothing is appended for a match
whose `scheduled_at <= generated_at`, and a fixture counts as unchanged when its
most recent logged entry has the same `content_hash` (a SHA-256 over the frozen
fixture plus `model_version`/`dataset_version`, excluding `logged_at`) or —
the M54 tolerant fallback — the same `model_version` and `dataset_version` with
a fixture equal within an absolute 1e-9 per float (strings, ints, bools and
structure must match exactly); only a change beyond that appends. So a later
retrain can never rewrite a past forecast, and an unchanged rerun does not
rewrite the file at all. The stored `content_hash` and fixture values are
unchanged by M54, so the first run after it appends nothing; the 12
`2026-12-21T23:49:49` entries are historical noise duplicates kept by the
append-only rule. A match's live forecast is
its latest entry logged before `scheduled_at`; P33/P34 read this log to show
"what we predicted" next to the real result. A retrain (the `daily` chain,
§14.7) appends new entries for any upcoming fixture whose forecast changed,
without rewriting past entries.

P33 added the required `status: "upcoming"` field to every fixture, so the
first export after that change produces a new `content_hash` for each
still-upcoming fixture and the log appends one extra line per fixture. That is
expected append-only churn (past entries are never rewritten) and is harmless.

P32 added `log_schema: 2` retrospective entries (see §14.5c); live entries stay
schema 1, and the live append deduplicates against live entries only.

```bash
python -m drivers.append_forecast_log [--version v1] [--output-dir data]
```

Exit codes: `0` success (including a no-op rerun and an off-season run that
creates no log), `2` when `predictions.json` is missing for the version; any
other failure (a corrupt log, an artifact that fails contract validation, a
bad timestamp) raises, so `scripts/pipeline.sh` stops.

### 14.5c Retrospective forecasts (P32)

Champions Shanghai 2026 matches are forecast retrospectively: every match is
predicted by a model retrained on data strictly before that match's calendar
day. The batch driver does the whole event:

```bash
python -m drivers.retrospective_forecasts \
    --work-dir ~/.cache/vctpredictor/p32-work --target-dir data
```

- **Work dir.** `--work-dir` is required and must lie outside the repository.
  Each day lives under `<work-dir>/<day>/` with its own linked source tables,
  per-step trainer logs (`logs/<step>.log`), four fitted model JSONs and a
  `train_done.json` marker. The fitted models stay in the work dir; only
  their sha256 appears in the log provenance.
- **Cutoff semantics (D1).** For a match on day `D` the feature and training
  cutoff coincide at `D T00:00:00`: `splits --train-before D` trains only on
  matches dated before `D`, and `predict(..., as_of_date="<D>T00:00:00",
  event_name=...)` resolves features as of the same instant through the
  pending-placeholder path.
- **Manual per-day fit.** The same per-day recipe can be run by hand for
  one cutoff `D` (the `--train-before` split of §14.3). Always work in a
  scratch directory outside the repo; **never train into
  `data/world2026/`**, whose `.gitignore` negation would make
  `*_model.json` committable:

  ```bash
  W=/tmp/fit-$D
  mkdir -p $W/world2026
  ln -s "$PWD"/data/world2026/*.parquet "$PWD"/data/world2026/*.json \
    $W/world2026/
  python -m drivers.splits --version world2026 --output-dir $W \
    --train-before $D
  python -m drivers.train_ordinal_logit --version world2026 --output-dir $W
  python -m drivers.train_temperature_scaling --version world2026 \
    --output-dir $W
  python -m drivers.train_conditional_logit_ban --version world2026 \
    --output-dir $W --multi-region
  python -m drivers.train_conditional_logit_pick --version world2026 \
    --output-dir $W --multi-region
  ```

- **Resume.** Re-running the identical command is safe: matches already in
  the log are skipped, and a finished day's models are reused after their
  recorded sha256 is re-verified. The log is append-only; the archive is
  rewritten only when its bytes change.
- **Re-forecast (P35).** `--reforecast --days D` re-predicts every match
  of the selected days with the saved day models (re-verified by sha256, so
  no retraining), appends the new schema-2 entries to the log (the latest
  retrospective entry wins), and skips appending an entry whose
  `content_hash` matches the latest retrospective entry for that match (a
  reforecast is a no-op on the log when re-run at the same code commit,
  since `content_hash` covers provenance, including `code_commit`).
  Example: the 2026-10-18 Champions Grand Final (754737) was re-forecast
  for the M47.1d advantage veto format with
  `--reforecast --days 2026-10-18`.
- **P35b model-form re-forecast.** `--model-form NAME` trains and predicts
  with a named `MODEL_FORM_SPECS` form (`adopted` resolves to
  `ADOPTED_MODEL_FORM`, currently `m48_sep_wide`). The per-day pipeline
  becomes `splits` -> `drivers.train_model_form --model-form <resolved>` ->
  ban/pick (each `--multi-region`): `drivers/train_model_form.py` fits the
  extended region feature matrix with the exact `region_splits.fit_window`
  procedure the M49/M50b evaluations used and writes `ordinal_logit_model.json`,
  `temperature_scaling_model.json` and the `model_form.json` sidecar. The
  sidecar is what switches the serving path: when `model_form.json` is present
  the map-model factory serves the extended features recorded in it (and routes
  cross-region rows through `select_temperature` when the temperature artifact
  carries a cross temperature); when absent (all v1 artifacts) the historical
  13-feature path is unchanged and `predict()`'s frozen signature is untouched.
  In form mode the day's `model_version` prefix is `retro-<form>-...`, the
  provenance carries `model_form`, resume is form-specific (only entries whose
  `provenance.model_form.name` matches count as logged, and a day marker is
  reused only when its `model_form` matches), and the results archive is
  unchanged. A future arm is enabled by changing `ADOPTED_MODEL_FORM` only.
  The Champions 2026 re-forecast was run with:

  ```bash
  W=~/.cache/vctpredictor/p35b-work; mkdir -p "$W"
  python -m drivers.retrospective_forecasts --model-form adopted \
      --work-dir "$W" --target-dir data
  ```

- **Run tag (`--run-tag TAG`).** Form-mode only (it requires
  `--model-form`) and the value must be lowercase alphanumeric
  (`^[a-z0-9]+$`); otherwise the driver exits `64`. When set, the day's
  `model_version` becomes `retro-<form>-<tag>-<source-version>-<day>-<hash>`,
  the provenance gains a `run_tag` key, resume/done matching counts only
  entries with both the same form name and the same `run_tag`, and a day
  marker is reused only when its recorded `run_tag` matches. The results
  archive is still built from the generic retrospective set, so it stays
  byte-identical. Example (task 123 re-forecast of Champions 2026 with
  the fixed `days_since_diff` feature):

  ```bash
  W=~/.cache/vctpredictor/t123-work; mkdir -p "$W"
  python -m drivers.retrospective_forecasts --model-form adopted \
      --run-tag r2 --work-dir "$W" --target-dir data
  ```

- **Log schema 2.** Retrospective entries carry `log_schema: 2` plus
  `forecast_kind: "retrospective"`, `cutoff` and `provenance` (generator,
  train cutoff, source table hashes, code commit/dirty flag, model hashes,
  training-set size and predict knobs). Their `content_hash` covers those
  extra keys. Schema-1 live entries are unchanged. Result selection prefers a
  live pre-match entry, then the last retrospective entry whose cutoff
  precedes the match.
- **Results archive.** `data/<version>/results_archive.json` freezes the
  event's matches, maps, veto rows, resolved veto-tag maps and no-forecast
  notes without timestamps, so CI (which has no `world2026` tables) can
  rebuild the same results from committed files. The export treats the
  archive as authoritative for its match ids and never writes it.
- **No-forecast notes.** A match that fails training or prediction is never
  dropped: it still appears in the archive and exports with `forecast: null`
  and `no_forecast_reason: "no_logged_forecast"`. The detailed reason lives in
  the archive's `no_forecast_notes` and `<work-dir>/failures.json`, and the
  driver exits `1` while any event match lacks a retrospective entry.

Exit codes: `0` when every event match has a retrospective entry (or for
`--dry-run`), `1` when at least one match lacks one, `64` for usage errors
(including `--reforecast` without `--days` and an unknown `--model-form`
name), a dirty tree without `--allow-dirty`, a work dir inside the repo, or a
bad `--days` value.

### 14.5d Team identity (P39a/P39b)

Contract v5 gives every `Team` in `fixtures` and `results` three
required-nullable identity fields: `tag` (short team tag or `null`), `logo`
(site path `"/logos/<id>.png"` to the self-hosted 64x64 thumbnail, or `null`)
and `color` (`{"light": "#rrggbb", "dark": "#rrggbb"}` or `null`). The logo
PNGs live under `web/public/logos/` and the extracted colours/tags come from
`data/<site>/team_branding.json`, both produced by the P39a driver:

```bash
python -m drivers.fetch_team_branding --version world --site-version v1
```

**Team colour is never text.** It is only a swatch/bar/marker channel, and
labels stay grayscale. The export (`presentation/branding.py`) clamps each
team's light variant to at least 3:1 contrast against the light surface
envelope `#f2f2f2` (every P40 light surface must be this light or lighter)
and its dark variant to at least 3:1 against the dark surface envelope
`#2a2a2a` (every P40 dark surface must be this dark or darker). A team with
no usable colour gets the neutral gray pair (`#7a7a7a`; conflict alternative
`#2e2e2e` light / `#d4d4d4` dark), and `color: null` (only in hand-built
corpus/edge artifacts where identity was not computed) must be rendered with
that neutral token — the frontend never computes a colour.

Hand-edited overrides live in the committed repo-root
`team_branding_overrides.json` (the bot never writes it), keyed by team id
under `schema_version: 1` / `teams`:

```json
{
  "schema_version": 1,
  "teams": {
    "2059": {
      "name": "Team Vitality",
      "primary": "#ffe500",
      "reason": "VLR logo is monochrome (extracted null); Vitality's brand yellow"
    }
  }
}
```

Allowed entry keys are `name`, `reason` (required one-line justification),
`primary`, `secondary` and `tag`. Present keys override the extracted value
(`primary`/`secondary` are `#rrggbb` or explicit `null` to force no colour;
`tag` is a non-empty string); absent keys keep the extracted value. An
override may name a team absent from `team_branding.json`. Loading is
fail-soft: a missing/malformed file logs one WARNING/INFO and applies no
overrides; an invalid entry logs one WARNING naming the team and reason and
only that entry is ignored.

**Clash rule.** Each team has a primary theme pair and optionally a
secondary pair. For each fixture/result (orientation `team_a`/`team_b`),
`palette_delta` is the smaller per-theme CIE76 distance between the two
primaries; a clash is `palette_delta < 30` (strict). Resolution, first match
wins: (1) no clash keeps both primaries; (2) use B's secondary if it does
not clash with A's primary; (3) use A's secondary if it does not clash with
B's primary; (4) otherwise keep A's primary and give B the per-theme neutral
alternative farther in CIELAB lightness. Overrides from the file above are
applied before this clamp/resolution pass.

**Forecast log.** Team identity is display-only and must not enter frozen
forecasts or their hashes, so `presentation/forecast_log.py::freeze_fixture`
strips each team to `{"id", "name"}` before storing/hashing; existing log
entries and their hashes are unchanged. After editing the overrides (or to
migrate an artifact to the current contract version), refresh the committed
artifact without re-running the model export:

```bash
python -m drivers.rebrand_artifact --output-dir data --site-version v1
```

The rebrand driver re-applies the same identities, bumps `contract_version`,
and writes atomically; it is idempotent and leaves every forecast field
(and both `data/v1/forecast_log.jsonl` and `results_archive.json`) untouched.

### 14.5e Event index and home window (P41a)

Contract v6 ships the event index and the Home page's fixture selection in
the artifact so the frontend never computes a date window or an event
status. Everything is derived in `presentation/events.py`:

- **Catalog.** Event metadata comes from two sources merged by VLR event id:
  the repo-root `tracked_events.json` registry (read fail-soft by
  `load_tracked_events` — a missing or malformed file only logs a WARNING)
  and the dataset version's `config.json` `event_scopes.<version>.events`
  (so the `world` dataset's scope backfills Valorant Champions 2026 as id
  2766). The registry entry wins on conflicts; the scope fills missing
  fields. Names resolve by exact, whitespace-normalised lookup, and every
  source name (registry and scope) is indexed. Missing `kind`/`season` are
  inferred from the name (`Champions`/`Masters`/`VCT 20xx: <region>` and the
  first `20xx` token); `region` is never inferred.
- **Keys.** A resolved event's key is `str(event_id)`; an unresolved event's
  key is `n-<slug>-<sha8>` (or `n-<sha8>` when the slug is empty), where the
  hash is the first 8 hex chars of `sha256(normalised_name)` and the slug is
  the NFKD-ASCII lowercased name truncated to 48 chars. Records keep their
  verbatim `event` string and carry `event_id` + `event_key`.
- **Listed events.** Exactly the events that have at least one fixture or
  result in the artifact (registry events with nothing to show are not
  listed). Events are ordered current → upcoming → completed; current and
  upcoming by `first_match_at` ascending, completed by `last_match_at`
  descending (nulls last; ties by name then key). `first_match_at` /
  `last_match_at` are the original `scheduled_at` strings of the earliest /
  latest parseable fixture or result (the last known match for a current
  event).
- **Status rules (D4; `IMMINENT_DAYS = 7`).** First match wins: (1) no
  fixtures and the tracked status is not `ongoing`/`upcoming` → `completed`;
  (2) no fixtures but tracked `ongoing`/`upcoming` → `current`; (3) any
  result or tracked `ongoing` → `current`; (4) earliest parseable fixture
  is within 7 days of `generated_at` (inclusive) → `current`; (5) otherwise
  `upcoming`. Invariants: completed ⇒ no fixtures and ≥1 result; upcoming ⇒
  no results and ≥1 fixture.
- **Home window (D6; `HOME_WINDOW_DAYS = 7`).** `Fixture.in_home_window` is
  `generated_at <= scheduled_at <= generated_at + 7 days` (inclusive;
  unparseable/timezone-aware timestamps are false and excluded with one
  WARNING). Top-level `home` carries `window_days`, `window_start`
  (`generated_at` verbatim), `window_end`, `mode` and `match_ids`:
  `"window"` = the in-window fixtures; `"next"` = the window is empty but
  future fixtures exist, listing the first week of upcoming fixtures from
  the earliest candidate (`F0 <= scheduled_at <= F0 + 7 days`); `"empty"` =
  no candidate fixtures. `match_ids` are ordered by `(scheduled_at,
  match_id)`.
- **Forecast log.** `event_id`, `event_key` and `in_home_window` are
  display-only, so `presentation/forecast_log.py::freeze_fixture` strips
  them (along with team identity) before freezing and hashing; existing log
  entries and hashes are unchanged.
- **Re-deriving without export.** `python -m drivers.rebrand_artifact
  --output-dir data --site-version v1` re-applies team identity **and**
  re-derives `events`, `home`, the record event keys and `in_home_window`
  from `--tracked-events` plus the dataset scope, using the artifact's own
  `generated_at` (never the current time). It is idempotent and validates
  the result before writing atomically. The export itself accepts
  `--tracked-events` (default `<repo>/tracked_events.json`).

### 14.5f Data backing and veto impact (P43/P44)

Contract v7 ships two Python-computed display levels on every upcoming
`Fixture` and every non-null results `Forecast`, plus a top-level
`display_levels` object carrying the thresholds both levels use. The
frontend maps the shipped levels to copy and never thresholds a number.

**Inputs and cutoffs.** The counts are each team's completed matches
(`utils.asof.matches_as_of`) and finished maps (`utils.asof.maps_as_of`)
strictly before the record's cutoff, read from the identity-keyed dataset
tables the predictor itself uses. Fixtures use the artifact's
`generated_at`; results forecasts use the forecast's own `cutoff`. The
record's team id is mapped through `identity_keys.feature_key_for_page`;
when `team_identities.parquet` is absent the lookup falls back to raw page
ids, and any other table-loading failure logs a WARNING and ships
`data_backing: null` on every record (display-only, never aborts an
export). `data_backing` carries counts and a level only, never a
timestamp, so unchanged tables re-export identically and the artifact
no-op gate still skips volatile-only runs. Null means "not computed",
never zero history.

**Level rules (`presentation/levels.py`, standard library only).**

- `veto_impact` (`low` / `moderate` / `high`) from the forecast's
  `overall.veto_sensitivity.mean_band_width`: `low` when the width is
  below `moderate_from`, `moderate` below `high_from`, `high` at or above
  it. The thresholds are `VETO_IMPACT_MODERATE_FROM = 0.02` and
  `VETO_IMPACT_HIGH_FROM = 0.03`, the 0.005-rounded tertiles of the pooled
  `mean_band_width` over live fixtures and results forecasts. On the live
  artifact (46 values: live 0.0007–0.0263, results 0.0100–0.0447) the raw
  tertiles were 0.01802 and 0.02787, rounding to 0.02 and 0.03. That gives
  11 `low` and 1 `moderate` live fixture, and 5 `low`, 15 `moderate`, 14
  `high` results.
- `data_backing` (`solid` / `limited` / `no_history`) from the weaker
  side's prior finished-map count: `no_history` when the minimum is zero
  (a cold start is zero completed maps, even if the team has matches),
  `limited` when it is below `DATA_BACKING_LIMITED_BELOW_MAPS = 20`, and
  `solid` otherwise. The threshold is the median prior-map count per team
  appearance in the live dataset's completed matches, rounded down to a
  multiple of 5. The 1,004 team appearances in the 502 completed `world`
  matches have median 21 (p10 2, p25 9, p33 13, p67 31, p75 37), rounding
  to 20; 20 also sits inside the live pool's natural gap (12 to 32). On
  the live artifact that gives 2 solid, 2 limited and 8 no-history
  fixtures, and all 34 results solid.

**Self-describing thresholds and checks.** `display_levels` ships
`data_backing.limited_below_maps` and `veto_impact.moderate_from` /
`high_from`. After schema validation, `presentation.contract.validate_artifact`
checks that `moderate_from < high_from`, that every fixture's and
non-null forecast's `veto_impact` equals
`levels.veto_impact_level(mean_band_width, ...)`, and that every non-null
`data_backing` has `cold_start == (maps == 0)` per side, zero maps when
matches are zero, the top-level `cold_start` as the OR of both sides, and
a `level` matching `levels.data_backing_level` under the shipped
threshold. `overall.per_map[*].n_games_backing` remains the per-map
backing figure; `data_backing` is team-level only.

**Forecast log and regeneration.** `data_backing` and `veto_impact` are
display-only, so `presentation/forecast_log.py::freeze_fixture` strips
both before freezing and hashing; existing log entries and hashes are
unchanged. `python -m drivers.rebrand_artifact --output-dir data
--site-version v1 --tables-dir data` re-derives both levels,
`display_levels` and the other display-only fields from the dataset
tables under `<tables-dir>/<dataset_version>` using the artifact's own
`generated_at` (the tables default to `data`, the parent of the dataset
version). The frontend renders the grayscale `DataBackingBadge` in
fixture rows, match pages and result forecasts, and the three-step
`VetoImpactIndicator` (`Veto impact: <level>`) in fixture rows and on the
match page's distribution chart.

### 14.7 Pipeline script

`scripts/pipeline.sh` sequences the existing `python -m drivers.*` CLIs into
five entry points. It reimplements no driver logic: it threads one
`--version` and `--output-dir` through every versioned driver and stops at
the first nonzero exit, propagating that driver's code.

```bash
scripts/pipeline.sh refresh                 # scheduled chain, 9 steps
scripts/pipeline.sh retrain                 # triggered refit, 16 steps
scripts/pipeline.sh daily                   # P31 daily retrain (gated)
scripts/pipeline.sh report                  # reproducible-results chain, 19 steps
scripts/pipeline.sh metrics --all-region    # world held-out metrics summary, 6 steps
scripts/pipeline.sh refresh --config-events # legacy config-driven path, 8 steps
```

**`refresh`** runs `discover_events` → `scrape` → `reparse_cache` →
`materialize` → `resolve_identities` → `labels` → `scrape_fixtures` →
`export_predictions` → `append_forecast_log`, against the already-fitted
artifacts. `discover_events` runs without `--version`/`--output-dir`;
`scrape` receives `--tracked-events tracked_events.json --tracked-version
"$VERSION"` and `scrape_fixtures` receives `--tracked-events
tracked_events.json` (see §14.8a). `--config-events` restores the legacy
8/15/18-step config-driven chains with no discovery step and no registry
flags. The fixture scrape runs immediately
before the export so the export reads the file this run wrote; the resolver
runs right after `materialize` so an unresolved side stops the chain before
labels/training/export.

**`retrain`** runs `discover_events` and the data head first (`scrape`,
`reparse_cache`, `materialize`, `resolve_identities`, `labels`), then
`splits`, then the five
export-consumed trainers in dependency order (`train_ordinal_logit`,
`train_temperature_scaling`, `train_conditional_logit_ban`,
`train_conditional_logit_pick`, `train_bootstrap_replicates`), then
`model_provenance` (which stamps only after every trainer has succeeded),
then the refresh tail (`scrape_fixtures`, `export_predictions`,
`append_forecast_log`). Running the
data head first is a deliberate deviation from the roadmap's literal
"splits → … then refresh" order: Parquet is gitignored, so `splits` has no
input on a fresh checkout. Every refresh step still runs exactly once.
`train_binary_logit` and `train_multinomial_logit` are evaluation baselines
and are not run here.

Before training, `retrain` removes any existing `model_provenance.json`, so a
half-finished retrain never leaves a stale completed stamp next to a new
ordinal artifact.

**`daily`** is the P31 once-a-day chain. It runs the refresh data head, then
`check_training_set check`: if no new completed matches exist (exit `10`) — or
the current match set is unchanged since a previous rejection — it runs the
refresh tail only and finishes with `retrained=no`; otherwise it snapshots the
current fitted files, retrains (`splits` plus the five export-consumed
trainers), and runs `check_model_promotion` against the snapshot. The gate now
uses a noise-aware paired rule (a metric fails only when its mean per-map
difference exceeds `max(floor, 2·SE)`). On a rejection it restores the old
models, writes `promotion_rejected.json`, runs the refresh tail, and exits `0`
as `retrained=rejected`; on a pass it re-stamps `training_set.json` (removing
any old rejection), stamps `model_provenance.json`, and runs the refresh tail
as `retrained=yes`. `--force-promote` (daily only) overrides a metric-only
rejection and ignores the sticky rejection record. See §14.8 for the trigger
and §14.5b for the forecast-log interaction.

**`report`** runs the M42 reproducible-results chain, meant to be invoked
manually **after** `retrain` (`scripts/pipeline.sh retrain &&
scripts/pipeline.sh report`). It refits the two comparison-only trainers
(`train_binary_logit`, `train_multinomial_logit` — not export-consumed and not
in the provenance stamp), runs the four `evaluate --model …` arms plus every
evaluation/diagnostic driver (proportional-odds, granularity, temperature
calibration, veto baselines, conditional-logit ban/pick, series, stage
isolation, compounding, conditional variance, reliability, bootstrap
intervals), and finishes with `summarize_metrics`. It never touches
`model_provenance.json`. It is long-running and is **not** in CI; the full
reproduction is `retrain && report`.

**`metrics`** runs the six drivers behind the curated held-out summary
(P21a, task 167): `evaluate --model four_way_baseline` → `evaluate --model
ordinal_logit_temperature` → `evaluate_conditional_logit_ban` →
`evaluate_conditional_logit_pick` → `evaluate_series` →
`summarize_metrics`, and finishes with `pipeline: metrics ok (6 steps)`.
`--all-region` adds `--multi-region` to the ban and pick evaluators. The
drivers run with their prior-aware defaults (see **Prior-aware scoring**
below). The chain writes only evaluation outputs and
`metrics_summary.json`; it never touches the models,
`model_provenance.json`, `predictions.json` or the forecast log. The
Metrics summary workflow runs it in CI after each promoted retrain
(§14.8).

Contract and options:

- `--version V` (default `v1`) and `--output-dir D` (default `data`) thread
  through every versioned driver. A relative `--output-dir` resolves against the
  repo root, not the caller's working directory.
- `--config-events` (refresh/retrain/daily only; usage error `64` with
  `report` or `metrics`) uses the legacy `config.json`
  `event_urls`/`fixture_event_urls` path instead of the event registry
  and skips discovery.
- `--all-region` selects the world chain for `daily` and `refresh`; with
  `metrics` it passes `--multi-region` to the ban and pick evaluators.
  `daily --all-region` without `--site-version` is the P37 shadow chain
  (16/8/14 steps, no live tail). `daily --all-region --site-version S`
  appends the six-step live tail (22/14/20 steps);
  `refresh --all-region --site-version S` runs the 7-step world head
  plus the six-step live tail (13 steps). These counts are with both
  shadow flags off; the deployed workflow sets both (26/18/24 and 15
  steps; §14.3f, §14.3m). `refresh --all-region`
  without `--site-version`, any
  `--site-version` without `--all-region`, `retrain`/`report` with
  `--all-region`, and `metrics` with `--site-version` exit `64`.
  `--site-version S` is validated like `--version` and threads the site
  directory to `export_predictions --site-version S` and
  `append_forecast_log --version S` (the fixture scrape uses
  `--select-version site`).
- `PYTHON=` overrides the interpreter (`python` by default).
- Exit codes: `0` success, `64` usage error, otherwise the failing driver's own
  code (including `2` for robots fetch failure or invalid event
  registry/policy, and `5` for a vlr.gg block — never retried). A nonzero exit
  from any driver stops the chain — including `discover_events`' `5`,
  `scrape`/`scrape_fixtures` exit `3` (robots-disallowed only), the resolver's
  `2` (invalid overrides) and `3` (unresolved team identities), and
  `reparse_cache`'s `2` (empty cache) — so nothing downstream runs on stale
  or unresolved inputs.

The scheduled GitHub Actions workflow that runs `refresh`, delta-checks the
result and commits `predictions.json` is §14.8.

**Metrics regeneration runbook (P21a).** The evaluation reports are
gitignored, so a committed `metrics_summary.json` is regenerated from a
fresh evaluation after each retrain. For v1 that is a manual sequence:

1. `scripts/pipeline.sh retrain`
2. `scripts/pipeline.sh report`
3. commit `data/v1/metrics_summary.json`

**World (live) summary.** The live site reads
`data/world/metrics_summary.json` (see §14.8); the v1 summary from the runbook
above is not read by the live export. After a promoted CI retrain the
Metrics summary workflow regenerates and commits it (§14.8). A local
regeneration (after a local world retrain, or after a failed workflow run
whose artifact has expired) runs the `metrics` chain detached on a frozen
copy of `data/world` plus a `git archive` of the code. The archive supplies
`data/tier2`, which the priors read from `<output-dir>/tier2`, and the
fixed copy stops a concurrent retrain from mixing model builds:

```bash
T=$(mktemp -d); mkdir -p "$T/code" "$T/data"
git archive HEAD | tar -x -C "$T/code"
cp -r data/world "$T/data/world"
cp -r "$T/code/data/tier2" "$T/data/tier2"
cd "$T/code"
bash scripts/pipeline.sh metrics --all-region --version world --output-dir "$T/data"
```

Locally the chain takes about 30 minutes, of which the series driver takes
about 23: its driver-local memo of the deterministic Stage-2 map model
answers 1,908 of the 2,430 map queries of a run from cache. The chain is
equivalent to these six driver commands, which can also be run one at a
time from `$T/code` on the same frozen layout, keeping the `$T` from the
setup above (the block's first line only records that layout):

```bash
T=$(mktemp -d)   # holds $T/code (git archive) and $T/data/world (cp -r)
python -m drivers.evaluate --model four_way_baseline --version world --output-dir "$T/data"
python -m drivers.evaluate --model ordinal_logit_temperature --version world --output-dir "$T/data"
python -m drivers.evaluate_conditional_logit_ban --multi-region --version world --output-dir "$T/data"
python -m drivers.evaluate_conditional_logit_pick --multi-region --version world --output-dir "$T/data"
python -m drivers.evaluate_series --version world --output-dir "$T/data"
python -m drivers.summarize_metrics --version world --output-dir "$T/data"
```

Copy the resulting `$T/data/world/metrics_summary.json` into the
repository's `data/world/` and commit `data/world/metrics_summary.json`.
`python -m drivers.rebrand_artifact --tables-dir data --metrics` re-embeds the
committed summary into `predictions.json` without re-exporting.
`summarize_metrics` refuses (`ValueError`) a summary whose optional
`map_model_form` differs from the live `model_form.json` sidecar, and the
export ships `metrics: {}` with a warning when the committed summary's
`map_model_form` differs from the live sidecar. The frozen copy and the
complete six-driver chain keep one summary from describing two model
builds under one `model_version`.

**Prior-aware scoring (task 167).** On the model-form path (a
`model_form.json` sidecar is present) the `ordinal_logit_temperature` arm
of `drivers.evaluate` and `drivers.evaluate_series` score the live model
with `drivers.cold_start_priors.in_corpus_initial_ratings_soft`, the
mapping that training, serving and `check_model_promotion` use (§3.8).
`--no-cold-start-prior` scores flat, and `--tier2-dir DIR` (default
`<output-dir>/tier2`) locates the tier-2 tables. If the mapping cannot be
built, the driver logs a WARNING and scores flat. Both reports carry
`cold_start_priors: {applied, n_keys}` (15 keys for the live summary).
`summarize_metrics` refuses (`ValueError`, nothing written) to combine a
flat per-map report with a prior-aware series report or the reverse; when
either report lacks the block, as a legacy report does, it logs one INFO
line and skips that check. The four-way baseline and the ban and pick
reports do not depend on the priors and are byte-identical under both
regimes; the per-map contrast between the regimes is in §6.12. The series
report's Bo5 group (9 series) scores slightly worse with the priors than
flat (mean RPS 0.83547 against 0.83538); the summary and the site use only
the Bo3 `two_stage` group.

**Model version and recurrence.** `model_provenance.json` stamps the
`git rev-parse HEAD` SHA at training time (the `model_provenance` step of
the `retrain` chain above), so every promoted retrain gives the artifact a
new `model_version`, and the export logs a WARNING while the committed
summary's `model_version` differs from it. After a promoted CI retrain the
Metrics summary workflow (§14.8) commits a summary for the new
`model_version`, and the next committing refresh embeds it. Until then the
site's methodology page renders the model-form design paragraph for a
`map_model_form` summary and does not show the v1 mismatch note, so the
displayed numbers stay visible but describe the earlier build.

### 14.8 Scheduled refresh workflow — live all-region job

`.github/workflows/refresh.yml` (roadmap P23, extended by P25 and P38) runs
the rolling all-region `world` chain, exports the site artifact from
`data/world` tables and models, gates the fresh
`data/v1/predictions.json`, and commits it so git history is the prediction
log. It has two jobs, both gated on `refs/heads/master`:

- **gate** — a cheap, stdlib-only decision that runs weekly (Monday 06:00
  UTC, `0 6 * * 1`), every 30 minutes (`13,43 * * * *`), daily
  (`41 7 * * *`), and on `workflow_dispatch`. A weekly, manual or
  daily-retrain run always proceeds; a cadence tick (the 30-minute
  schedule, or `workflow_dispatch` with `cadence=true`) proceeds only
  when the event-cadence gate decides to run (see **Event refresh
  cadence** below). The two cadence paths are equivalent: the same gate
  runs the same in-progress check and driver with the same arguments. Its
  artifact check reads `data/v1/predictions.json` (the site artifact). A
  workflow-level `run-name:` labels each run (`Refresh: cadence dispatch`,
  `Refresh: daily-retrain schedule`, and so on) so the Actions list shows
  what fired.
- **refresh** — the live all-region job: `scripts/pipeline.sh daily
  --all-region --version world --site-version v1` on the daily-retrain
  trigger (plus `--force-promote` when `force_promote` is set), otherwise
  `scripts/pipeline.sh refresh --all-region --version world --site-version
  v1`. Cadence runs use the incremental fetch mode (`--incremental`, see
  **Fetch budget** below). It runs only when the gate outputs `run=true`.
  It can be run manually from the Actions tab via `workflow_dispatch`,
  with `baseline_reset`, `retrain`, `force_promote` and `cadence`
  boolean inputs (`retrain=true` or `force_promote=true` runs the daily
  chain and wins over `cadence`; `force_promote=true` also overrides a
  metric-only rejection; `cadence=true` goes through the event-cadence
  gate for external schedulers). `retrain=true` is the conditional
  daily, the same as the `41 7 * * *` schedule: `pipeline.sh daily`
  retrains only when new completed matches exist.

**Site directory versus dataset version (P38 D1).** The site artifacts
stay under `data/v1/`, a historical directory name: it holds
`predictions.json`, the append-only `forecast_log.jsonl` and the frozen
`results_archive.json`. The `world` dataset version under `data/world/`
holds the tables, models, `model_provenance.json`, `metrics_summary.json`
and `upcoming_fixtures.json`. The export's `--site-version
v1` writes the artifact and reads/logs the archive under `data/v1`, while
`--version world` supplies the predictor, tables, provenance and
`dataset_version` (`"world"`). `predictions.json.dataset_version` names the
predicting dataset; `model_version` comes from
`data/world/model_provenance.json`. The web build path
(`PRESENTATION_ARTIFACT_PATH=../data/v1/predictions.json`) and
`vercel.json` are unchanged.

```bash
scripts/pipeline.sh refresh --all-region \
  --version world --site-version v1   # 13 steps: world data head + live tail
```

The 13 steps are the count with both shadow flags off; the workflow,
which sets both, runs 15 (§14.3f, §14.3m).

**Rollback to v1 (P38 D11).** The live switch is two commits: the workflow
switch and the methodology copy. To roll back, `git revert` both switch
commits and push; the next scheduled run uses the v1 chain again. Its
training-set check sees the new matches and retrains v1; the v1 export
overwrites `data/v1/predictions.json` with `dataset_version: "v1"`.
Forecast-log entries written while world was live stay in the append-only
log, and the v1 cache may have been evicted, in which case the first v1 run
is a cold scrape (about 250 pages). No dual-mode YAML switch is needed.

**Event refresh cadence (P42, D6).** The 30-minute schedule at minutes
`13` and `43` avoids GitHub's `:00`/`:30` backlog, and `07:43` lands two
minutes after the `41 7 * * *` daily retrain so the in-progress check
sees the daily run and skips (never use `:41`, which would race it).
The trigger name for cadence ticks stays `event-window`.

The gate decides run/skip/mode in this order (first match wins) from the
committed artifact, the TBD sidecar and the forecast log, plus an
optional refresh-attempt stamp restored from the Actions cache:

| mode | when | rate limit / gap | shipped defaults |
|---|---|---|---|
| `backoff` | last attempt stamp is `failure` and its `started_at` parses: exit 5 (vlr.gg block) under `blocked_backoff_hours`, or any other failure under `failure_backoff_minutes` | skip until the window passes | `blocked_backoff_hours=6`, `failure_backoff_minutes=60` |
| `tbd` | the event is active **and** the sidecar has `now < scheduled_at <= now + tbd_horizon_hours` (D4) | run unless inside `tbd_min_gap_minutes` | `tbd_horizon_hours=12`, `tbd_min_gap_minutes=20` |
| `active` | the event is active (D3) without a qualifying TBD slot | run unless inside `active_min_gap_minutes` | `active_lead_hours=2`, `active_tail_hours=8`, `active_min_gap_minutes=45` |
| `lead` | legacy window: `S = now` floored to `cron_interval_hours`; `last_success < S` and a fixture in `[S+lead_hours, S+lead_hours+cron_interval_hours)` | skip when `last_success >= S` | `cron_interval_hours=6`, `lead_hours=6` |
| `none` | disabled, artifact unreadable, no fixture in window, or nothing qualifies | — | — |

The active/TBD decision is **final**: when inside its gap it skips with
`"<mode> cadence: refreshed <N> min ago (min gap <G>)"` and never falls
through to the lead window. `last_success` is the later of the
artifact's `generated_at` and a `success` stamp's `started_at`.

The event is **active** (D3) when either holds, with `results_ids` the
string `match_id`s in `predictions.json.results`:

- **E1** — a `predictions.json` fixture with a parseable
  `scheduled_at` in `[now - active_tail_hours, now +
  active_lead_hours)` whose `match_id` is not in `results_ids`.
- **E2** — a `forecast_log.jsonl` entry with a parseable `scheduled_at`
  in `[now - active_tail_hours, now]` whose `match_id` is not in
  `results_ids`.

E2 remembers a match that started and dropped out of `fixtures` (live
matches are excluded as `not_upcoming`) until its result lands, which is
what makes results appear within about an hour. Half-hourly TBD mode
additionally requires an active event (D4): a TBD slot can only resolve
when an earlier match finishes, and the next morning's bracket slots
must not cause half-hourly runs all night.

The **TBD sidecar** is the committed, timestamp-free
`data/v1/tbd_fixtures.json` (schema version 1):

```json
{
  "schema_version": 1,
  "tbd_fixtures": [
    {"event": "VCT 2027: Pacific Kickoff", "match_id": "800961",
     "scheduled_at": "2027-01-13T05:00:00"}
  ]
}
```

`drivers/scrape_fixtures.py --tbd-out PATH` writes it only on its success
path (after `upcoming_fixtures.json`, atomically), with no timestamp or
team name so it changes only when the TBD schedule does; an off-season
run writes `"tbd_fixtures": []`. It is operational gate input, not a
contract field, so it did not require a v7 bump. A missing sidecar or
forecast log is silent; malformed entries are skipped and add a short
note to the gate reason (e.g. `(tbd sidecar ignored: not valid JSON)`).

The gate also checks, fail-open, that no earlier `refresh.yml` run is
active (`gh run list --workflow refresh.yml --json databaseId,status
--limit 100 --jq`, keeping runs with `status != "completed"` and
`databaseId < $GITHUB_RUN_ID`) and skips with "an earlier refresh run is
active" if one is; if `gh` errors, a `::warning::` is emitted and the
check is skipped. A duplicate refresh only wastes minutes because the
refresh job's `concurrency` group serialises it. The gate job runs with
no `pip install` (`drivers/check_event_window.py` is stdlib-only). Run
IDs increase over time, so of two bunched ticks the older one proceeds
and the newer one sees it active and skips; they never both skip. A long
earlier refresh still blocks newer cadence ticks.

**Refresh-attempt stamp (D7).** When a no-op commit is skipped,
`generated_at` in git stays old, so the refresh job records every
attempt (every trigger) in `.refresh-stamp/last_attempt.json` in the
Actions cache: `{"schema_version": 1, "started_at": "...", "outcome":
"success"|"failure", "pipeline_rc": "<rc or empty>"}`. The gate restores
the most recently created entry with `actions/cache/restore@v5`
(`key: refresh-stamp-gate-${run_id}`, `restore-keys: refresh-stamp-`,
`continue-on-error: true`) and passes `--stamp`; a missing or invalid
stamp is ignored fail-open. The stamp steps are `continue-on-error` and
never fail the job. GitHub evicts unused cache entries after 7 days and
the gate then falls back to `generated_at`.

**No-op commits and the 24 h heartbeat (D8).**
`drivers/check_artifact_noop.py` compares the previous and current
`predictions.json` with top-level `generated_at` and
`home.window_start`/`home.window_end` removed. If nothing else differs
and the two `generated_at` values are under 24 h apart, the commit is
skipped (`committed=false`); any other staged file — `forecast_log.jsonl`,
`tbd_fixtures.json`, branding, logos, `tracked_events.json`, model files
or the rejection record — forces a commit, so a forecast-log append is
never dropped. After 24 h a volatile-only change is committed anyway, so
the 14-day stale banner can never fire falsely. This cuts bot commits
(and Vercel Hobby daily deploy count) and non-fast-forward rejections.
The deploy hook runs only when `committed == 'true'`.

**Push retry (D9).** The commit step retries `git pull --rebase origin
master && git push origin HEAD:master` up to 3 times; a failed attempt
runs `git rebase --abort`, sleeps `attempt * 10` seconds, and tries
again; after 3 failures it logs `::error::push failed after 3 attempts`
and exits 1 (notify-failure stage `commit`). The refresh job checks out
the master tip at job start (`ref: master`), so a run that waited in the
concurrency queue starts from the latest bot commit and serialised bot
runs never rebase over each other's files. A rebase conflict can only
happen when a human commit touched a bot-owned file, e.g. a task
regenerating `predictions.json`: resolve by rebasing and taking the
newer regenerated file, then `git add` it, `git rebase --continue`, and
push.

**GitHub schedule delays.** Scheduled ticks can be heavily delayed or
dropped (on 2026-12-21 the `41 7 * * *` daily ran at 17:12 UTC and a
`17 */6` tick at 00:17 ran at 05:43; after the 17:12 UTC run that day no
scheduled run fired through at least 23:44 UTC). The gap-based gate
degrades to "as often as ticks arrive"; there are no extra workflows or
retries. An external scheduler calling the `workflow_dispatch` API with
`cadence=true` runs the same gate on time; see **External scheduler
(P45)** below for the setup, the token and the user checklist.

#### External scheduler (P45)

**Why.** GitHub delays and drops scheduled runs (see **GitHub schedule
delays**). An external scheduler (cron-job.org, free) calls the
`workflow_dispatch` API on time, and the same gate decides run/skip
exactly as it does for scheduled ticks. The weekly `0 6 * * 1` run stays
GitHub-only: it is a repair/bootstrap full refresh and lateness does not
matter.

**Equivalence.** `cadence=true` dispatch and the `13,43 * * * *` schedule
both map to `event-window` and run the same in-progress check, driver
arguments, stamp restore and `--incremental` pipeline command.
`retrain=true` dispatch and the `41 7 * * *` schedule both map to
`daily-retrain` and run `pipeline.sh daily --all-region --version world
--site-version v1` with no `--force-promote`; the retrain itself is
conditional on new completed matches. The external jobs must **never**
send `force_promote` or `baseline_reset`. **A dispatch with no inputs is
`manual`: an unconditional full refresh (~110 vlr.gg requests), not a
cadence tick.** The `run-name` makes the source visible in the Actions
list, and the post-push verification below checks for it.

**Double firing and the fallback.** All three GitHub crons stay as a
fallback in case the external scheduler stops (expired token,
cron-job.org outage, auto-disable after failures). Double firing is
harmless: the in-progress check counts only non-completed runs with an
earlier ID (`status != "completed" and databaseId <` this run), so
simultaneous gates resolve to one run (the older one proceeds and the
newer one skips) instead of both skipping; and the refresh job checks
out the master tip at job start (`ref: master`), so a queued run never
rebases over bot-owned files. The cadence gate itself
makes zero vlr.gg requests: a late GitHub tick finds the external run
active or its stamp inside the rate-limit gap and skips, so the vlr.gg
request rate stays bounded by the gate's gaps. At worst a late tick
lands after a gap has expired and runs a legitimate incremental cadence
refresh (about 11–16 requests). A duplicate daily is one extra full fetch
(~110 requests, same as one weekly run) with no retrain when there are no
new matches, which is well inside the ~600–900 requests/day cadence
budget. Removing the `41 7 * * *` cron was rejected because it loses the
fallback for a small saving; a "daily already ran today" gate was
rejected as more code and state for one extra full fetch a day.

**Token.** Create a fine-grained personal access token (PAT):

- resource owner: the repository owner's account;
- "Only select repositories" → this repository;
- Repository permissions → **Actions: Read and write** (Metadata:
  read-only is added automatically); nothing else.

Actions read/write lets the token dispatch any input (including
`force_promote` and `baseline_reset`), cancel and re-run runs, delete
caches and runs, and enable or disable workflows. It cannot push code
(no Contents permission). The token lives only in the external scheduler
— never in this repository, issues, commits or chat. To revoke it, open
GitHub Settings → Developer settings → Personal access tokens →
Fine-grained tokens → the token → Revoke. To rotate it, regenerate (or
create a new token) and paste it into **both** scheduler jobs.

**Request** (identical for both jobs except the body):

- URL:
  `https://api.github.com/repos/liujianuo/vct-prediction/actions/workflows/refresh.yml/dispatches`
- Method: `POST`
- Headers:
  - `Authorization: Bearer <YOUR_FINE_GRAINED_PAT>`
  - `Accept: application/vnd.github+json`
  - `X-GitHub-Api-Version: 2022-11-28`
  - `Content-Type: application/json`
- Body, cadence job: `{"ref":"master","inputs":{"cadence":"true"}}`
- Body, daily job: `{"ref":"master","inputs":{"retrain":"true"}}`
- Success: HTTP 204 with an empty body (or 200 with run details); any
  2xx is OK.
- Error meanings:
  - 401: bad or expired token;
  - 403: token lacks Actions write;
  - 404: wrong URL, or the token has no access to this repository;
  - 422: wrong `ref`, or an unknown input name/value.

**Schedules (UTC).**

- cadence: crontab `13,43 * * * *` (every hour at :13 and :43);
- daily: crontab `41 7 * * *` (07:41 UTC).

Set the job timezone to UTC (cron-job.org has a per-job timezone setting).

**Failure notifications.**

- In each cron-job.org job, enable notifications for a failed execution,
  for success after a failure, and for the job being disabled
  automatically after repeated failures (cron-job.org disables failing
  jobs).
- Enable saving responses in the job history.
- GitHub-side failures still file `refresh-failure` issues as today.

**Token expiry.** Pick an expiry (at most 1 year) and put a calendar
reminder a week before; GitHub also emails before expiry. On expiry the
dispatches return 401, cron-job.org notifies, and the site falls back to
GitHub's late schedule. To rotate, regenerate the token in GitHub
settings and paste it into **both** jobs.

**Turning it off.** Disable both cron-job.org jobs (GitHub's crons keep
running). Alternatively, set `event_window.enabled: false` in
`automation.json` to stop cadence refreshes entirely.

**Step-by-step checklist (user).**

1. Create the PAT: GitHub Settings → Developer settings → Personal
   access tokens → Fine-grained tokens → Generate new token. Name it e.g.
   `vct-prediction-refresh-dispatch`, choose an expiry, grant access to
   this repository only, set Repository permissions → Actions: Read and
   write, and copy the token once.
2. Create a cron-job.org account. Set the account or job timezone to UTC.
3. Create the **cadence** job: title, the URL above, schedule
   `13,43 * * * *`, method `POST`, the four headers, the cadence body,
   notifications and saved responses.
4. Press **Test run**. Expect 204, then verify the run (see the
   verification note below).
5. Enable the cadence job.
6. Create the **daily** job the same way, with the daily body and
   schedule `41 7 * * *`. Do not test-run it unless an extra daily run is
   acceptable (harmless: it is a full daily).
7. Set the expiry reminder.

**Verification note (after the test run).**
`gh run list --workflow refresh.yml --event workflow_dispatch --limit 3
--json databaseId,displayTitle,createdAt,conclusion` should show a run
named `Refresh: cadence dispatch`. Its gate log should show the
in-progress check and the `drivers.check_event_window` call. A skip with
reason "no fixture in window" before 2027-01-10 is the expected result.
The token never appears in that output; never paste it into a command.

**Politeness and request volume.** Each refresh still obeys robots.txt,
`POLITE_DELAY_SECONDS`, the 5xx block stop (exit 5) and the 6 h block
backoff. Before the P42 fetch reduction a refresh fetched about 110
pages (about 93 upcoming match pages); cadence runs are 8–12× today's
volume without the amendment. The incremental mode described in
**Fetch budget** below keeps typical Kickoff-day volume to roughly
1.5–2× today's.

**Cost note.** The repository is public, so standard-runner GitHub
Actions minutes are free. Set `event_window.enabled: false` in
`automation.json` to turn the cadence decisions off without editing the
YAML.

**Fetch budget (Amendment 1, D13–D19).** A one-day, 8-match synthetic
Kickoff simulation (4 regions, known feeder + TBD later same day, 30-minute
ticks, `drivers/check_event_window.decide`) gives 4 runs/day today
(3 lead + 1 daily), 41 runs/day under P42 without the fetch amendment and
the same 41 runs/day with it (40 cadence + 1 daily). The offline
request-count simulator (`tests/test_incremental_fetch_budget.py`, V10)
uses the saved upcoming-listing and match fixtures; a real one-off
`scrape_fixtures` run (V8, 2026-12-21) measured the full fetch directly:

| source (per refresh run) | full mode | incremental cadence (V12 measured) | notes |
|---|---:|---:|---|
| robots.txt | ~4 | ~4 | one per driver; scrape_fixtures itself uses 1 |
| discover_events season hubs | ~1–2 | ~1–2 | always run so Kickoff flips to ongoing |
| scrape: completed listings | ~2–6 | 0–2 | events completed in both the pre-discovery snapshot and current registry use the cached listing (a newly completed event refreshes once, D17); ongoing still refresh |
| scrape: new completed match pages | ~0–2 | ~0–2 | fetched once, then cached |
| scrape_fixtures: upcoming listings | 7 | 3 fetched + 4 skipped | empty listings (Masters/Champions 2027) are skipped for 6 h after two consecutive empty fetches |
| scrape_fixtures: match pages | 93 | 0 (93 reused) | every listed upcoming page was re-fetched uncached before |
| **total** | **~110** (V8 scrape_fixtures alone: 101 = 1 robots + 7 listings + 93 match pages) | **~11–16** (V12 scrape_fixtures alone: 4 = 1 robots + 3 listings) | |

The V10 synthetic fixture has one listing with 31 match pages: a full run
is 33 requests (1 robots + 1 listing + 31 matches), an unchanged immediate
incremental run is 2 (listing + robots), and a hot TBD or one resolved card
is 3. From those counts the V11 simulation gives 132 requests/day today
(4 full runs), 1,353/day for P42 before the amendment (41 full runs), and
136/day with the amendment (1 full daily + 40 incremental cadence runs,
counting 23 hot-TBD runs at 3 requests). Calibrating to the real
`scrape_fixtures` measurement (full 101, incremental 4) and the measured
workflow floor (~11–16 requests per cadence run) gives roughly **600–750
requests/day typical and ~900 at peak**, about 1.5–2× today against 8–12×
without the amendment. Exact day totals depend on the match schedule.

**Full vs incremental (D13).** `full` is today's behaviour and runs on the
daily retrain, the weekly run, manual dispatch, and any run with missing
incremental state. `incremental` runs only on `event-window` cadence ticks
(including `workflow_dispatch` with `cadence=true`): the workflow passes
`--incremental` to `scripts/pipeline.sh refresh --all-region ...`,
`pipeline.sh` forwards `--incremental --scope "$VERSION"` to
`scrape_fixtures` and copies `tracked_events.json` to a temp
pre-discovery snapshot passed to the head `scrape` as
`--cached-completed-listings <snapshot>` (P42 D17). A completed event
uses its cached listing only when it was already completed in that
snapshot **and** in the current registry; an event that flips to
completed on this run refreshes its listing once, so the grand final
and any late results land on the same cadence run. A missing or invalid
snapshot fails safe by refreshing all completed listings. Any other
`--incremental` combination is a usage error (exit 64). Both modes write
state, so a full run re-baselines it.

**Incremental state (D14).** `scraper/cache.py` adds a dedicated
`upcoming_state` table (key `match:<id>` or `listing:<url>`, nullable
fingerprint, JSON data, naive-UTC `fetched_at`) in the scope's cache DB
(`cache/vlr_cache_world.sqlite3`). It is **never** read by `get_match` or
`get_matches_from_event`; P17 kept the fixture scraper off `pages`/`matches`
precisely so an upcoming page can never poison a later completed-match
cache lookup. An empty table (cold CI cache) is a safe full run.

**Incremental rules and correctness (D15/D16).**
`scraper.vlr.parse_event_listing_items` adds a SHA-256 fingerprint per
listing card over the two team names, match time, nearest preceding
`wf-label mod-large` date header, `.ml-status`,
`.match-item-event-series` and `.match-item-event`; ETA/countdown text,
scores and VODs are excluded, and any missing field yields `None`
("unknown → fetch"). A listing is fetched unless its stored
`item_count` and `prev_item_count` were both 0 (two consecutive empty
fetches) and the last fetch was under 6 h ago; a >0→0 transition or a
first-ever empty fetch is re-fetched once so a single transient empty
page cannot hide an event for 6 h. A match page is re-fetched when
there is no stored `match:<id>` row, either fingerprint is `None` or
changed, the stored outcome is a TBD record due within 3 h or already
past, the stored `fetched_at` is at least 24 h old, or the stored data is
malformed; otherwise the stored outcome (fixture record, TBD record or
exclusion reason) is reused with no request, robots check or delay. State
is written in one transaction only after the fixtures and sidecar writes
succeed; a failed run (`VlrBlockedError`, fetch/parse failure, exit 2/3/5)
leaves the old state. Correctness guarantee: a fixture whose teams or time
change changes its listing card fingerprint and is re-fetched in the same
run (~30–60 min worst case); TBD slots near start and `best_of`-only
changes are caught by the 3 h hot check and 24 h max age, with the daily
and weekly full runs as backstops. Politeness is unchanged: every real
fetch still checks robots.txt, sleeps `POLITE_DELAY_SECONDS`, increments
the 5xx counter and stops on exit 5. Reused outcomes make no request and
so need no delay.

**Follow-ups (out of scope).** Getting below the ~8 listing pages + 4
robots.txt requests per cadence run would need either a lower cadence or
switching to vlr.gg's global `/matches` page; both are left for later.

The steps and gates, in order:

1. **attempt** — records `started_at` (UTC, second precision) first for
   the refresh-attempt stamp.
2. **previous** — `git show HEAD:data/v1/predictions.json` into a temp file
   *before* the pipeline overwrites it (failure tolerated: an empty file means
   "no previous").
3. **world cache** — restores `cache/vlr_cache_world.sqlite3` under
   `vlr-world-cache-${run_id}` (`restore-keys: vlr-world-cache-`). On a
   true miss (`cache-matched-key == ''`) it restores the v1 cache read-only
   and seeds the world cache from it; the copy refuses to overwrite an
   existing world cache. `world-cache-before` records the cache's sha256
   (or empty) before the pipeline and `world-cache-after` records it after
   (`if: always()`).
4. **pipeline** — `scripts/pipeline.sh daily --all-region --version world
   --site-version v1` (or `scripts/pipeline.sh refresh --all-region
   --version world --site-version v1` for other triggers, adding
   `--incremental` on the `event-window` trigger; `--force-promote`
   is added when the dispatch input is true); the driver's exit code is
   captured as `outputs.rc` and propagated. The pipeline's
   `check_map_pool_drift` appends `drift_count=N` to the step's
   `GITHUB_OUTPUT` when that variable is set.
5. **cache-save** — saves the world cache (`if: always()`) only when the
   file exists and its sha256 differs from `world-cache-before` (so an
   unchanged cache is not re-saved).
6. **tracked-guard** — the refresh chain must not modify any tracked path
   other than `data/v1/predictions.json`,
   `data/v1/forecast_log.jsonl`, `data/v1/tbd_fixtures.json`,
   `data/v1/team_branding.json`, `web/public/logos/<id>.png`,
   `tracked_events.json`, and the nine world files
   `data/world/{ordinal_logit_model.json,temperature_scaling_model.json,
   model_form.json,model_form_bootstrap_replicates.json,
   conditional_logit_ban_model.json,conditional_logit_pick_model.json,
   model_provenance.json,training_set.json,promotion_rejected.json}`. v1
   model files are no longer allowed to change.
7. **delta** — `python -m drivers.check_artifact_delta --version v1
   --provenance-version world --tracked-events tracked_events.json
   --registry-version site …` classifies the old→new site change (rules
   below, with `compare_common_events` on) and fails the job on `FAIL`.
8. **build-gate** — `npm ci && npm run build:live` in `web/` (a hard gate;
   `build:live` sets `PRESENTATION_ARTIFACT_PATH=../data/v1/predictions.json`
   in the npm script), so the static export validates the fresh artifact with
   the exact command Vercel runs (see §14.9).
9. **artifact-noop** — `drivers/check_artifact_noop.py --previous
   $RUNNER_TEMP/previous.json --current data/v1/predictions.json` writes
   `commit=true|false` and a reason for the commit step (above).
10. **commit** — stage the site files (`data/v1/predictions.json` and, when
    present, `data/v1/forecast_log.jsonl`, `data/v1/tbd_fixtures.json`,
    `data/v1/team_branding.json`), `web/public/logos/*.png`,
    `tracked_events.json` and the eight world model files (each when
    present), and stage an add/modify or a deletion of
    `data/world/promotion_rejected.json`. It writes `committed=false` on
    the no-staged-changes and volatile-only skip paths and
    `committed=true` after a successful push. It commits as
    `retrain: models <trained_at> + predictions <generated_at> (<status>)`
    when `model_provenance.json` is staged, as
    `retrain-rejected: predictions <generated_at> (<status>)` when an
    added/modified `promotion_rejected.json` is staged, otherwise
    `refresh: predictions <generated_at> (<status>)`, then pushes with
    the 3-attempt rebase retry. It also writes `retrained=true` when
    `model_provenance.json` was staged (a promoted retrain) and
    `retrained=false` otherwise. Only when the step succeeds with
    `committed == 'true'` and `retrained == 'true'` does the next step
    upload `data/world/` as the `world-eval-inputs` artifact (7-day
    retention, `continue-on-error`), the input of the Metrics summary
    workflow below.
11. **refresh-stamp / refresh-stamp-save** — write
    `.refresh-stamp/last_attempt.json` (`if: always()` when an attempt
    start exists, `continue-on-error`) and save it to the Actions cache
    under `refresh-stamp-${run_id}-${run_attempt}`.
12. **deploy-hook** — only when `steps.commit.outputs.committed ==
    'true'`; posts the optional Vercel Deploy Hook URL (never echoed).
13. **notify** — on failure (or a zero-fixture `ALERT`), file a GitHub issue via
    `gh`; a pipeline exit `4` is labelled as a convergence-only rejection
    (previous models kept). A green run that staged a rejection record also
    files/updates a `promotion-rejected` issue with the reasons and a
    `force_promote=true` override hint. A nonzero `drift_count` also
    files/updates a `map-pool-drift` issue saying `<N> completed match(es)
    after <ignore_through> used a map pool that differs from config.json's
    era; add or adjust the era in config.json`.

**Delta rules (D6), evaluated top to bottom, first match wins.**

| Order | Condition | Status | Exit |
|---|---|---|---|
| 1 | new artifact invalid (schema validation fails, or any team id is empty/whitespace) | `FAIL` | 1 |
| 2 | no previous committed artifact (absent, empty, or unparseable/invalid) | `SKIP` | 0 |
| 3 | `--baseline-reset` given | `RESET` | 0 |
| 4 | new fixtures `0`, old `> 0`, inside an off-season window | `QUIET` | 0 |
| 4 | new fixtures `0`, old `> 0`, `--tracked-events/--registry-version` given and no selected event is `ongoing` | `QUIET` | 0 |
| 4 | new fixtures `0`, old `> 0`, otherwise | `ALERT` | 0 |
| 5 | new `0`, old `0` | `PASS` | 0 |
| 6 | old `0`, new `> 0` (season resumed) | `PASS` | 0 |
| 7 | `\|new - old\| > max(min_count_change_abs, max_count_change_fraction * old)` | `FAIL` | 1 |
| 8 | team-set Jaccard `< min_team_jaccard` | `FAIL` | 1 |
| 9 | otherwise | `PASS` | 0 |

With `artifact_delta.compare_common_events` true (the shipped setting) and
both artifacts non-empty, rules 7 and 8 compare only fixtures whose event
appears in both artifacts; if the event sets are disjoint the result is
`PASS` with "event set changed", and otherwise the reason is prefixed
"common events: ". The zero-count rules 4 and 6 still use the full counts.
The `>0 → 0` tracked-events rule turns an otherwise-`ALERT` drop to zero
into `QUIET` when no selected `site` event has status `ongoing`; an
off-season window still wins.

Exit `0` means the artifact is acceptable (commit + continue); `1` means `FAIL`
(no commit); `2` means a usage/config/unreadable-new-artifact error.

The delta driver's additional flags are additive and default off:
`--provenance-version V` (default `--version`) picks the
`model_provenance.json` for the age line; `--tracked-events PATH
--registry-version NAME [--event-policy PATH]` (all-or-none group) enables
the no-ongoing-event `QUIET` rule above and exits `2` on an invalid
registry/policy. `drivers/check_event_window.py`'s strict loader accepts the
`map_pool_drift` top-level key without validating it.

The driver prints one `artifact-delta: <STATUS> — <reason>` line and appends a
markdown block to the job summary, including the **fitted-artifact age line** —
`Fitted artifacts: trained <date>, git <sha12>, age N days` — read from
`data/<provenance-version>/model_provenance.json` (the workflow passes
`--provenance-version world`, so the age line describes the world models;
`UNSTAMPED` when the file is missing or malformed). That line is the
decision-F cadence signal: it shows how old the fitted artifacts behind this
week's export are. A `retrain` (see §14.7) resets it.

**Configuration** lives in `automation.json` (separate from `config.json` so it
never perturbs `utils.config` or anything hashed off it):

```json
{
  "artifact_delta": {
    "max_count_change_fraction": 0.6,
    "min_count_change_abs": 4,
    "min_team_jaccard": 0.2,
    "off_season_windows": [],
    "compare_common_events": true
  },
  "event_window": {
    "enabled": true,
    "cron_interval_hours": 6,
    "lead_hours": 6,
    "active_lead_hours": 2,
    "active_tail_hours": 8,
    "active_min_gap_minutes": 45,
    "tbd_horizon_hours": 12,
    "tbd_min_gap_minutes": 20,
    "failure_backoff_minutes": 60,
    "blocked_backoff_hours": 6
  },
  "map_pool_drift": {
    "ignore_through": "2026-08-23"
  }
}
```

`event_window.enabled` must be a bool; `cron_interval_hours` an int in
`{1,2,3,4,6,8,12}` (so it divides 24; it now names only the legacy
lead-window width, not the cron period); `lead_hours` an int in `[0, 48]`.
The P42 keys are ints (bools rejected), missing keys take their defaults,
unknown keys are rejected, and
`tbd_min_gap_minutes <= active_min_gap_minutes`:
`active_lead_hours` in `[0, 24]` (default 2), `active_tail_hours` in
`[1, 24]` (8), `active_min_gap_minutes` in `[1, 180]` (45),
`tbd_horizon_hours` in `[1, 24]` (12), `tbd_min_gap_minutes` in
`[1, 60]` (20), `failure_backoff_minutes` in `[0, 720]` (60) and
`blocked_backoff_hours` in `[0, 48]` (6). `compare_common_events` must
be a bool (default false). The
`map_pool_drift.ignore_through` date marks drifting matches on or before it
as known: `check_map_pool_drift --automation PATH` counts them separately
(`K known through DATE ignored`), excludes them from WARNING logs and from
the `GITHUB_OUTPUT` `drift_count=N`, and exits `2` on an invalid date. A
missing automation file or section means no ignore. The shipped
`2026-08-23` ignores the 28 known Americas/Pacific/China Stage 2 matches
(2026-08-19..23). `config.json` carries the `2027-kickoff-pearl` era
from 2027-01-01 (Pearl in, Sunset out).

The defaults are chosen before any real run: an EMEA league's week-to-week
fixture count moves by at most about half between group stage and playoffs
(`0.6`), the 12-team league's team set overlaps heavily week to week (`0.2`),
and `min_count_change_abs` of `4` keeps the ratio rule from firing on small
week-to-week noise. Zero-fixture and empty-id cases are caught by rules 1 and 4,
not the margins. `off_season_windows` is shipped empty because VCT 2026
inter-split dates are not in `config.json` (its eras are map-pool eras, not
competitive splits); fill it with inclusive `[start, end]` windows once the
calendar is known. A drop to zero inside a window is `QUIET` (commit, no
notify); outside a window with an ongoing tracked event it is `ALERT`
(commit, notify).

**`baseline_reset`** accepts any delta unconditionally (rule 3), for the
occasion when a deliberate structural change — a fixture-source swap, a new
season's roster turnover — should re-anchor the log rather than fail the job.
It is consumed per run (a dispatch input, not a persisted setting).

**Scrape cache.** The refresh job restores the world cache before the pipeline
and seeds it from the v1 cache on a true miss; it saves the world cache only
when its sha256 changed (and `if: always()`), so a run that scraped and then
failed later still keeps its scrape progress. GitHub evicts caches unused for
7 days, so a weekly cadence can sometimes start cold; a cold start is correct
but slower. The scraper still re-fetches the event *listing* pages every cached
run (only completed match pages stay cached), so the weekly run is never a data
no-op.

**Notifications.** `gh` files issues through `GITHUB_TOKEN` (`issues: write`).
On failure it uses the label `refresh-failure`; on a zero-fixture `ALERT`,
`refresh-alert`; on unignored map-pool drift, `map-pool-drift`. Each is
created idempotently (`gh label create … --force`) and the step comments on an
existing open issue of that label rather than opening a duplicate. The
failure body names the run URL, the trigger (`weekly`, `event-window` or
`manual`, from the gate job), the first failed step, and the pipeline exit
code with its merged label: `1` driver error, `2` usage/config error
(robots fetch, delta, overrides, an empty cache or an invalid event
registry/policy — see the run log's `FAILED at [k/n]` line), `3` robots.txt
disallowed or unresolved team identities (see the run log's `FAILED at
[k/n]` line), `4` promotion gate rejected on convergence (previous models
kept), `5` vlr.gg blocked or rate-limited the scrape (do not retry), `64`
pipeline usage error. Robots exit `3` and an unresolved identity are **not**
special-cased in the control flow — they fail the job like any other nonzero
code; the notification and summary make the policy question visible (D9).

**Auto-close on recovery (D5).** After a successful run, a `close-recovered`
step (with `continue-on-error: true`) closes every open `refresh-failure`
issue — and every open `refresh-alert` issue, unless this run is itself an
`ALERT` — with a `Recovered: <run URL>` comment. `map-pool-drift` issues are
never auto-closed; a human closes them after editing the era in
`config.json`. A GitHub API hiccup in that step emits a `::warning::` rather
than turning a good refresh into a failure issue.

**Commit scope.** The workflow commits `data/v1/predictions.json`,
`data/v1/forecast_log.jsonl`, `tracked_events.json` and the world model files
under `data/world/` (the `.gitignore` negations make them addable; the root
registry file is not ignored), and nothing else. The frontend build gate reads
the fresh artifact through `build:live`'s `PRESENTATION_ARTIFACT_PATH`, not by
overwriting a committed placeholder; the deploy reads the same path (see
§14.9). `data/world/metrics_summary.json` is committed only by the
separate Metrics summary workflow (below), never by this workflow.

#### Metrics summary workflow (task 167)

`.github/workflows/metrics.yml` (`Metrics summary`) keeps the committed
`data/world/metrics_summary.json` in step with the served model. Its only
trigger is `workflow_run` of `Refresh` with type `completed`; its
permissions are `contents: write` and `actions: read`. It runs separately
from Refresh, so it never delays or blocks a live refresh, and it has two
jobs.

- **find** runs only when the source run's `head_branch` is `master` and
  its display title does not start with `Refresh: cadence`. Its first
  step asks the GitHub API whether the source run holds an unexpired
  `world-eval-inputs` artifact and outputs `present=true|false`; with
  none, the step summary reads `no promoted retrain in run <id>; nothing
  to do`. The artifact is the promotion signal, so the source run's
  conclusion is deliberately not checked: a promoted retrain that was
  committed and uploaded still gets its summary when a later deploy-hook
  or notify step fails the Refresh run. The job has no concurrency group
  and is `continue-on-error`; if it fails, its `report-find-failure` step
  emits a `::warning::` and a step-summary line.
- **summarize** has `needs: find`, runs only when `present == 'true'`,
  and holds the concurrency group `metrics-summary`
  (`cancel-in-progress: false`), so runs without a promoted retrain never
  enter the group or displace a pending promoted one. The job has
  `timeout-minutes: 180` and `continue-on-error: true`. It checks out
  `master`, installs Python 3.10 and the requirements, downloads the
  artifact, and runs:
  1. **stage** — copies each artifact file whose `data/world/` path is
     untracked (the gitignored tables and inputs) into place. A tracked
     file is compared with `cmp` and never overwritten (the artifact's
     `metrics_summary.json` is ignored); any difference means a newer
     model is on `master`, and the run stops as superseded, leaving the
     summary to that model's own run. The run also stops when the
     summary's `model_version` already equals the `git_sha` in
     `model_provenance.json`. Later steps run only when the step outputs
     `proceed=true`.
  2. **trainset** — `check_training_set check` must exit `10`: the
     staged tables hold no completed match beyond the stamped training
     set.
  3. **metrics** — `bash scripts/pipeline.sh metrics --all-region
     --version "$DATASET_VERSION"` (§14.7), with a 150-minute step
     timeout.
  4. **guard** — fails if any tracked file other than
     `data/world/metrics_summary.json` changed.
  5. **commit** — commits that file as `metrics: summary for <sha12>
     (<summarized_at>)`, then, up to 3 times, runs `git pull --rebase
     origin master`, compares `model_provenance.json` with the artifact's
     copy (a newer model on `master` skips the push with a
     `::warning::`), and pushes.
  6. **report-failure** — on any failure, emits a `::warning::` and a
     step-summary line pointing to a re-run or the §14.7 runbook.

**Security.** Refresh has no `pull_request` trigger and `find` requires
`head_branch == 'master'`, so no fork or pull-request run can supply the
artifact. Artifact files are treated as data: untracked inputs are
copied, tracked files are only compared, and all code comes from the
`master` checkout. No `${{ }}` expression appears in a `run:` body; event
data, step outputs and the token reach shell steps only through `env:`.

**Consequences.** A metrics commit is a bot push to `master`. Where bot
commits auto-deploy (§14.9), each promoted retrain adds one deploy whose
predictions are unchanged; otherwise the commit deploys nothing, since the
workflow has no deploy-hook step. The next committing Refresh
embeds the new summary, because the changed `metrics` object defeats
`check_artifact_noop`, and its export logs no `metrics_summary` WARNING.
The Refresh upload step and both metrics jobs are `continue-on-error`,
so a metrics failure never alters the live refresh. A failed run can be
re-run from the Actions UI while the artifact exists (7 days); after
that, the §14.7 runbook regenerates the summary.

### 14.8a Event discovery and tracking (P36)

Each refresh/retrain/daily chain starts with
`python -m drivers.discover_events`, which discovers the current season's VCT
events on vlr.gg's per-season hub
`https://www.vlr.gg/vct-{season}` (Kickoff and Stages per region, Masters,
Champions) and merges them into the committed registry
`tracked_events.json`. Discovery is filtered by the human-edited policy
`event_discovery.json`, so the two files have separate owners: a human edits
the policy, and only the refresh bot writes the registry.

**Seasons scanned.** `range(max(min_season, today.year), today.year + 2)` with
`min_season = 2027`: on 2026-12-19 only `/vct-2027`; from 2027-01-01,
`/vct-2027` and `/vct-2028`. Each run makes one robots.txt GET and at most
two hub GETs (one `POLITE_DELAY_SECONDS` delay before every hub fetch but the
first). `/vct-{season}` is allowed by vlr.gg's robots.txt.

**Policy (`event_discovery.json`).**

- `rules`: strict anchored regexes on the whitespace-normalised hub title
  with `{season}` substituted. The defaults track
  `^VCT {season}: (?P<region>EMEA|Americas|Pacific|China) (?:Kickoff|Stage [12])$`
  as `regional` via `region_map` (`EMEA`→`emea`, `Americas`→`americas`,
  `Pacific`→`pacific`, `China`→`china`), `Valorant Masters <City> {season}`
  as `masters`/`international`, and `Valorant Champions {season}` as
  `champions`/`international`. Anything else is not tracked.
- `allow_ids`: explicit `{"id", "region", "kind"}` entries that track a
  hub card no rule matches (the title still comes from the hub). The run
  summary lists VCT-looking untracked cards as **unclassified** with their
  ids; add an `allow_ids` entry to track one (e.g. the 2027 Pacific Cups 1/2
  are currently reported but not tracked, pending a human decision).
- `deny_ids`: ids that are never tracked. Deny always wins and removes a
  previously tracked event on the next run; a deny id may not also be pinned.
- `pinned`: events copied into every registry regardless of discovery. The
  two 2026 EMEA events (`2863`, `2976`) are pinned so a cold CI cache can
  still rebuild v1.
- `versions`: per-version region selection. `v1` selects `["emea"]`,
  `world` selects all four leagues plus `international`, and `site` (the
  fixture-scope policy key used by `scrape_fixtures --select-version site`)
  defaults to the same five regions; `site` must be a subset of `world`.
  Other regions and Masters/Champions are recorded in the registry for all
  versions even when not scraped. On bootstrap the v1 completed-scrape URL
  set equals the legacy `config.json` `event_urls` exactly.

**Registry semantics (`tracked_events.json`).** Bot-written and committed by
the refresh workflow, so git history shows when each event started being
tracked. It is cumulative (an event absent from a later hub stays until a
human adds it to `deny_ids`), deterministic and timestamp-free (events sorted
by `(season, id)`, JSON `sort_keys=True`, no `last_seen`/`generated_at`), and
rewritten atomically only when its content changes.

**Fail-soft vs hard stops.** A hub fetch error (404 for a season with no page
yet, timeout, other non-2xx) or a hub with zero event cards logs a WARNING,
leaves that season's registry entries untouched and still exits `0`, so a hub
hiccup never costs a pre-match forecast window (the registry is cumulative, so
a stale run is safe). Hard stops: exit `2` for an invalid policy/registry or
a robots.txt fetch failure (nothing fetched or written), `3` if a hub URL is
disallowed by robots.txt (other seasons are still processed; the registry is
updated with their results), and `5` if vlr.gg blocks or rate-limits a request
(403/429 or repeated 5xx — stop immediately, do not retry, registry not
written). `python -m drivers.discover_events --dry-run` logs the diff and
writes nothing; `--hub-html SEASON=PATH` (repeatable) runs offline from a
recorded hub page and makes no HTTP requests.

**v1 refresh and the legacy path.** `drivers/scrape.py --tracked-events
tracked_events.json --tracked-version v1` scrapes
`completed_scrape_urls(select_events(..., "v1"))` (events not `upcoming`);
`drivers/scrape_fixtures.py --tracked-events tracked_events.json` uses
`fixture_scrape_urls` for its existing `--version` (events not `completed`);
`--select-version site` selects by the `site` policy key while the output
path still follows `--version`. `--event-policy PATH` overrides the policy
path. `scripts/pipeline.sh
--config-events` restores the legacy config-driven chains (no discovery step,
no registry flags; 8/15/18 steps), and plain `scrape`/`scrape_fixtures` with
no `--tracked-events` keep reading the legacy `config.json` `event_urls` and
`fixture_event_urls` keys.

**Notes for P37/P38.** Before using the registry as a materialisation
allowlist for the all-region dataset, re-verify that each 2027 hub title
equals the match-page header `event_name` used by `event_scopes` (the pinned
2026 titles already do). `config.json` carries the `2027-kickoff-pearl` era
from 2027-01-01 (Pearl in, Sunset out); `drivers/derive_map_pools.py`
produces the evidence runs for any further rotation.

### 14.8b Live all-region job (P37/P38)

**The `world` scope.** `config.json` `event_scopes.world` is the
rolling all-region dataset used by the live workflow. It owns its own cache
`cache/vlr_cache_world.sqlite3` and has two parts:

- the static 2026 **seed**: the same 11 events as `world2026` (all four
  leagues' 2026 Stage 1/2 plus Masters Santiago, Masters London and
  Champions), copied verbatim and always required;
- registry events selected for the new policy version
  `event_discovery.json` `versions.world` (all five regions). They
  follow the seed in registry order, skipping ids already in the seed
  (so pinned 2863/2976 are never duplicated), are required only when
  `completed`, use a refreshed listing (`refresh_listing=True`), and
  are not scraped while still `upcoming`.

`team_identity_overrides.world.json` is a byte copy of the world2026
overrides file. `world2026` keeps its old key-less config shape and
name-only code path.

**Id-based membership.** Match pages carry the event id from the
`.match-header-event` href (`^/event/(\d+)/`), parsed into
`Match.event_id` (`None` when absent, backfilled by `reparse_cache`).
For a registry-extended scope, `materialize` keeps a match when its
`event_id` is a member id, or (only when `event_id` is `None`) when its
`event_name` matches a member name; the region comes from the member.
An id-matched match whose match-page name differs from the member name
is still kept, counted in the report's additive
`event_name_mismatches` (`{member_name: {match_page_name: count}}`)
and logged at WARNING — the signal that hub titles and match-page names
drifted. Each report event entry also gains `required`;
`events_without_matches` lists only required members (missing optional
upcoming events are logged at INFO). Scope report additions apply to
registry-extended scopes; `world2026` and `v1` outputs are unchanged.

**Website artifacts and fixtures.** The site directory is `data/v1/`
(a historical name): `predictions.json` is exported from `data/world`
tables and models with `dataset_version: "world"`, and new forecast-log
entries append to the existing `data/v1/forecast_log.jsonl`; the frozen
`data/v1/results_archive.json` and its 34 Champions 2026 results are
unchanged. Fixture selection uses the policy key `versions.site` in
`event_discovery.json` (default: all four leagues plus international).
`drivers/scrape_fixtures.py --select-version site` selects tracked
events by that policy key while its output path still follows `--version`
(world). Changing which regions the site shows is a one-line
`versions.site` edit; `site` must remain a subset of `world` because the
world model must know the teams.

**Cache, seeding and politeness.** The world cache is separate from
the v1 cache, so all-region pages can never enter v1 training data. In
CI, a world-cache miss restores the v1 cache read-only with
`actions/cache/restore` (`key: vlr-cache-seed-${run_id}`,
`restore-keys: vlr-cache-`), copies it to `cache/vlr_cache_world.sqlite3`
and removes the v1 copy; the world cache itself is saved under
`vlr-world-cache-${run_id}` (`restore-keys: vlr-world-cache-`). A miss
is detected through `actions/cache/restore`'s `cache-matched-key`
output (empty only on a true miss), not `cache-hit`, because the
per-`run_id` primary key never exact-matches a previous run; the copy
step also refuses to overwrite an existing world cache. Cache saves now
also require the post-pipeline sha256 to differ from the pre-pipeline
value. The 11 seed event listings are frozen and served from the cache
(`refresh_listing=False`), so steady-state daily HTTP is the discovery
robots.txt + season hub (2 GETs), the scrape robots.txt (1 GET), the
listings of non-upcoming 2027 registry events (currently none, up to
about 10 late in the season) and new match pages. `drivers/scrape.py`
passes `refresh_listing` per event and sleeps `--delay` seconds between
consecutive events in scope mode (not before the first). The chain uses
`--delay 3`.

**`scripts/pipeline.sh` world modes.** The P37 shadow chain remains
`daily --all-region` without `--site-version` (16/8/14 steps, no live
tail; the promoted branch ends with the optional
`train_bootstrap_replicates --only-if-present` step after
`model_provenance`). The live modes are:

- `daily --all-region --site-version S` — the 16 world steps plus the
  six-step live tail (`scrape_fixtures --select-version site`,
  `fetch_team_branding`, `resolve_pre_debut_identities`,
  `build_cold_start_priors`, `export_predictions --version world
  --site-version S`, `append_forecast_log --version S`): 22 steps on
  retrain, 14 when up to date, 20 on a rejection.
- `refresh --all-region --site-version S` — the world data head
  (`discover_events`, scoped `scrape --delay 3`, `reparse_cache`,
  `materialize`, `resolve_identities`, `labels`,
  `check_map_pool_drift`) plus the same live tail: 13 steps, ending
  `refresh ok (13 steps)`.
- These counts are with both shadow flags off. The deployed workflow sets
  `SHADOW_ERA_D00` and `SHADOW_L0P1_LAST2` to `1`, which gives 26/18/24
  daily and 15 refresh steps (§14.3f, §14.3m).
- `refresh --all-region` without `--site-version`, or `--site-version`
  without `--all-region`, exits `64`.

Steps (daily live full retrain, 22):

1. `discover_events`
2. `scrape --scope $V --tracked-events tracked_events.json --delay 3`
3. `reparse_cache --scope $V`
4. `materialize --version $V --output-dir $D`
5. `resolve_identities --version $V --output-dir $D --overrides team_identity_overrides.$V.json`
6. `labels --version $V --output-dir $D`
7. `check_map_pool_drift --version $V --output-dir $D`
8. `check_training_set check` (exit `10` → live tail; `daily ok (14 steps,
   retrained=no)`) — then snapshot the fitted files
9. `splits --version $V --output-dir $D`
10. `train_model_form --model-form adopted` (the `model_form.json` sidecar)
11. `train_conditional_logit_ban --multi-region`
12. `train_conditional_logit_pick --multi-region`
13. `check_model_promotion` (exit `4` → restore, `check_training_set
    reject`, live tail, `daily ok (20 steps, retrained=rejected)`)
14. `check_training_set stamp`
15. `model_provenance --drivers
    train_model_form.py,train_conditional_logit_ban.py,train_conditional_logit_pick.py`
16. `train_bootstrap_replicates --only-if-present --version $V --output-dir $D`
    (optional: a failure logs a WARNING and the chain continues; the
    tracked file's existence is the opt-in switch)
17. `scrape_fixtures --tracked-events tracked_events.json --version $V
    --select-version site --output-dir $D`
18. `fetch_team_branding --version $V --site-version $S --output-dir $D`
    (optional)
19. `resolve_pre_debut_identities --version $V --output-dir $D --scope $V`
    (optional; `--no-split` unless `PRE_DEBUT_SPLIT=1`)
20. `build_cold_start_priors --version $V --output-dir $D` (optional)
21. `export_predictions --version $V --site-version $S --output-dir $D`
22. `append_forecast_log --version $S --output-dir $D`

The snapshot includes `model_form.json` and the existing `rm_stale_stamp`
rule runs before step 10; `--force-promote` adds `--ignore-rejected` to
the check and `--force` to the promotion gate. The default v1 chains keep
their old counts (9/16/19 and 8/15/18 with `--config-events`).

**Model-form promotion gate.** `check_model_promotion.py` detects
model-form mode by `model_form.json` in the candidate directory: it
requires ordinal, temperature, ban, pick and the sidecar, and **no**
`ordinal_bootstrap_replicates.json` (the v1 replicate file is excluded;
the optional `model_form_bootstrap_replicates.json` is not part of the
gate's required list); other directories keep the historical file list. It scores
each directory's served model on the M10 test split through the new
public `evaluate.model_form_model_fn_from_dir(model_dir,
player_map_stats_df)` (which loads flat artifacts, enforces the
decision-E threshold staleness guard, and returns the model-form closure
or `None` without a sidecar); a baseline without a sidecar still uses
the raw ordinal path. The report gains the additive
`"model_form": <name or null>` key.

**Committed world artifacts.** The bot commits under `data/world/`:
`ordinal_logit_model.json`, `temperature_scaling_model.json`,
`model_form.json`, `conditional_logit_ban_model.json`,
`conditional_logit_pick_model.json`, `model_provenance.json`,
`training_set.json`, the optional
`model_form_bootstrap_replicates.json` (only after the coverage gate
passed; `.gitignore` negates `!data/*/model_form_bootstrap_replicates.json`)
and, on a rejection, `promotion_rejected.json`. The Metrics summary
workflow (§14.8), not the refresh job, commits `metrics_summary.json`.
The live refresh job exports `data/v1/predictions.json` and appends
`data/v1/forecast_log.jsonl` from these models; no v1 model file is
retrained by the schedule.

**One-time live-switch gate (P38 D8).**
`python -m drivers.check_live_switch --output-dir data --baseline v1
--candidate world --report-path <path>` compares the v1 live recipe
re-fitted weekly (13-feature unweighted L2 1.0 plus OOF temperature) with
the adopted world model form on the common EMEA held-out maps and
known-veto series (194 maps / 78 matches / 76 series, common start
2026-04-27), runs a paired match-clustered bootstrap (2000 draws, seed
120) on `map_log_loss`, `map_rps` and `map_binary_log_loss`, and applies
the pre-registered rule: **BLOCK** if the `map_log_loss` point delta
(candidate minus baseline) exceeds `+0.005` or its CI95 low exceeds 0,
otherwise **PASS** (`RPS`, binary LL and series metrics are informational
only). Exit codes are `0` PASS, `4` BLOCK, `2` usage/guard error (refuses
a report path inside `<output-dir>/v1` or one ending `_model.json`); the
report records `baseline`, `candidate`, `common_start`, `n_maps`,
`n_matches`, `n_series`, per-scope metrics, `bootstrap`, `decision`,
`decision_rule`, `git_head` and `elapsed_seconds`. The real run on
`data/v1` and `data/world` passed (point delta −0.0347, CI95
[−0.0655, −0.0056], 2m49.5s). The gate is not a CI step; the daily
promotion gate keeps guarding retrains afterwards.

**Kickoff `event_stage`.** `features/h2h_context.py` adds
`KICKOFF_EVENT_STAGE = 1` and matches `\bKickoff\b` after `Stage N`
and international names, so `VCT 2027: EMEA Kickoff` (and the other
regions' Kickoffs) parse as stage `1` instead of raising. No current
dataset contains a Kickoff match, so v1 and world2026 outputs do not
change; this prevents both v1 and world feature builds from crashing
once 2027 Kickoff matches complete.

**Map-pool drift check.** `drivers/check_map_pool_drift.py` reuses
`derive_map_pools.build_match_pools`, compares each complete-veto match
dated on or after `config.active_era.start` against
`config.era_as_of(date).map_pool` (both sides normalised), and logs a
WARNING with the count and up to 5 match ids plus a one-line summary
(`--summary`, default `$GITHUB_STEP_SUMMARY`). Drifting matches dated on
or before `map_pool_drift.ignore_through` in `automation.json` are known
and never logged at WARNING. When `GITHUB_OUTPUT` is set it appends
`drift_count=N` (unignored matches only), which the workflow's
`map-pool-drift` issue uses. It always exits `0` for drift (exit `2` for
a missing table or invalid `ignore_through` date) and never edits
`config.json`. `config.json` carries the `2027-kickoff-pearl` era from
2027-01-01 (Pearl in, Sunset out) (`derive_map_pools.py` provides the
evidence runs for any further rotation); training is unaffected because
the `--multi-region` veto trainers use observed pools, but predictions
use the configured era pool.

**Measured local bootstrap (2026-12-20, seeded from world2026).** Run 1
(15 steps, `retrained=yes`): 12:25.39 wall; discover 0.45 s, scrape
30.92 s, reparse 100.28 s, model_form train 16.48 s, ban train 224.68 s,
pick train 116.32 s, promotion 250.80 s; 502 matches, 1268 maps, 63
identities; splits 427 train / 75 test matches (1071 train / 197 test
maps); promotion passed with `model_form=m48_sep_wide`, log loss 0.9242,
RPS 0.7310, baseline `null` (`paired: null`); drift check flagged 28
matches (now ignored as known through 2026-08-23). Run 2 (8 steps,
`retrained=no`): 2:13.41 wall, no tracked changes. World cache raw
220,332,032 bytes (~210.1 MiB), `gzip -c` upper bound 20,975,065 bytes
(~20.0 MiB). Cold-start estimate: 409 pages in the world cache not in the
v1 cache × (3 s + 1 s) = 1636 s (~27.3 min).

### 14.9 Deployment (Vercel)

`web/vercel.json` makes the repo deployable with Vercel's Next.js preset:
`npm ci` then `npm run build:live` — the same static-export build the P23
scheduled gate runs. The preset handles `output: 'export'`; the artifact and
schema both live outside `web/`, so the Vercel project must keep **"Include
files outside the Root Directory in the Build Step" enabled** (the default).
If it is disabled, the build fails with
`Failed to read bundled presentation artifact at …/data/v1/predictions.json`
(`ArtifactLoadError`, an `ENOENT`).

**Order of operations for the first deploy** (do these in order):

1. Push `master`.
2. Run the Refresh workflow once (`Actions → Refresh → Run workflow`), and
   wait for its commit of `data/v1/predictions.json`. Its build gate is the
   first proof the real artifact renders.
3. In Vercel: **Add New → Project → import this repo**, set
   **Root Directory** to `web`, and **Deploy**. The commands come from
   `web/vercel.json`; `engines.node: "22.x"` pins the runtime.
4. **Run Refresh again** (`Actions → Refresh → Run workflow`) and confirm
   that the *bot-authored* commit produced a production deploy. Vercel's Git
   integration may block `github-actions[bot]` commits on a Hobby project
   ("commit author does not have contributing access"). If the bot commit
   shows as blocked, create a Deploy Hook (Project → Settings → Git →
   Deploy Hooks, branch `master`), store its URL as the repo secret
   `VERCEL_DEPLOY_HOOK_URL`, and re-run Refresh — its `deploy-hook` step
   then POSTs the hook and fails the job loudly if the POST fails.
   Optionally set the project's Ignored Build Step to skip bot-authored
   commits so the hook is the sole trigger.
5. Open one preview deploy from a scratch branch, and confirm production.
6. Optionally add a domain (Project → Settings → Domains, then the DNS
   records Vercel shows).

If the order is reversed, the first Vercel build fails with the
`ArtifactLoadError` above until step 2 lands — loud and harmless.

**Environments.** Production is the `master` branch; every other branch and
PR is a preview. Both run `build:live` against that ref's committed artifact.
Whether each scheduled bot commit auto-deploys depends on Vercel's Git
integration (see step 4); the optional `VERCEL_DEPLOY_HOOK_URL` deploy hook
makes that path deterministic. **Do not set any environment variables in the
Vercel dashboard** — especially not `PRESENTATION_ARTIFACT_PATH`, which
would silently override the in-repo `build:live` script and break the
shared-command contract.

**Local flow** (what the deploy reads, locally):

```bash
scripts/pipeline.sh refresh        # writes data/v1/predictions.json
cd web && npm run dev:live         # reads ../data/v1/predictions.json
cd web && npm run build:live       # the exact production build
```

Plain `npm run dev` / `npm run build` keep using the committed placeholder
`web/src/data/placeholder-artifact.json` for frontend work that needs no
export.

**Headers (P25 D7).** Next's `headers()` does not work with
`output: "export"`, so `web/vercel.json` carries the response headers Vercel
serves:

- `/_next/static/(.*)` → `Cache-Control: public, max-age=31536000,
  immutable` (the content-hashed assets, Vercel's default made explicit);
- everything else (`/((?!_next/static/).*)`) →
  `Cache-Control: public, max-age=0, must-revalidate` (a new deploy's HTML
  is seen at once) plus `X-Content-Type-Options: nosniff`,
  `Referrer-Policy: strict-origin-when-cross-origin`, and
  `X-Frame-Options: DENY`. The negative lookahead keeps the two
  `Cache-Control` rules disjoint.

There is **no CSP**: the static export inlines bootstrap scripts, so a
useful Content-Security-Policy needs per-build hashes or `'unsafe-inline'`.
That is a known, deliberate gap (out of scope for P25).

Production URL: <https://vctpredictor.vercel.app> (first deployed
2026-12-18).

### 14.10 Production hardening (P25)

What only matters once the site is public.

**Freshness line.** Every screen renders the artifact's `generated_at` as an
always-visible server-rendered line — `Predictions generated 2026-09-01
00:00 UTC.` — with the date wrapped in a `<time>` element and the row marked
`data-freshness-line`. It works without JavaScript, unlike P16's client-only
stale banner (which still appears after 14 days and carries the relative "N
days ago" wording). An unparseable value renders
`Predictions generated at an unreadable time ("<raw>").`.

**Designed 404.** `web/src/app/not-found.tsx` renders a "Match not found"
page with one explanation — predictions cover upcoming fixtures only, so a
match drops off after it is played or rescheduled — and a link back to `/`.
Every scheduled refresh drops completed fixtures, so every shared
`/match/<id>/` link eventually 404s; the static export's `out/404.html`
serves this page for unknown paths (including the off-season placeholder
`/match/_none/`).

**No `error.tsx` / `global-error.tsx` (D3).** A missing or schema-invalid
artifact already fails `next build` (decision Q3), so the last good deploy
keeps serving — with the stale banner plus the freshness line — and the
maintainer gets P23's failure issue. Shipping an error boundary instead
would mask a broken artifact; the only error a real visitor hits is the
dead match link, which the designed 404 covers.

**Automated audit (D8).** `npm test` runs an axe-core audit over every
screen (with `color-contrast` off, since happy-dom has no layout) and a
token contrast test that computes WCAG ratios from `tokens.css` for both
palettes: text colours (text, muted, accent) reach ≥ 4.5:1 against both
surfaces, and the data-mark colours (team-neutral, regulation, overtime)
reach ≥ 3:1 (WCAG 1.4.11); `border` is decorative. The same suite guards
that every hex literal in the CSS is grayscale (R = G = B), that the light
and dark surfaces stay inside the contrast envelope the export clamps team
colours against (light ≥ #f2f2f2 luminance, dark ≤ #2a2a2a), that the focus
ring clears 3:1, and that every shipped contract team colour (placeholder,
corpus fixtures and the live artifact when present) clears 3:1 against both
surfaces of its theme and the in-segment label halo (the surface colour); the
label ink itself resolves to the text token, so it clears 4.5:1 on that halo;
a separate guard rejects
hard-coded colour literals and Tailwind palette utilities in `web/src`.
A build-size baseline is kept in the local task-083 measurements record
(no CI size budget — chunk sizes shift across Next patch releases).

**Manual audit checklist (run on production after deploy):**

- Lighthouse (mobile) on `/` and one match page — no red accessibility or
  performance scores.
- Keyboard-only pass on both screens (tab, Enter/Space on every disclosure
  and link, Escape on the veto rows).
- Screen-reader spot check (VoiceOver or TalkBack): fixture list, one match
  page, the 404 page.
- 320 px reflow and 200 % zoom on both screens.
- Dark mode (both screens).
- Header checks (see the expected values in §14.9):

  ```bash
  curl -sI https://<project>.vercel.app/ \
    | grep -i 'cache-control\|x-content-type-options\|referrer-policy\|x-frame-options'
  curl -sI https://<project>.vercel.app/_next/static/<chunk>.js \
    | grep -i cache-control
  ```

  The HTML response must show
  `cache-control: public, max-age=0, must-revalidate` plus `nosniff`,
  `strict-origin-when-cross-origin` and `DENY`; a `/_next/static/` asset
  must show `public, max-age=31536000, immutable`.
- Confirm a dead link (e.g. `/match/999999/`) serves the designed 404 page.

Anything the checklist turns up becomes a new task; `REVIEW|CLEAN` does not
depend on the manual pass (as with P24's live deploy).

---

