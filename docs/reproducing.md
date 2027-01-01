# Reproducing the results

> Archived verbatim from `README.md` at commit `22e242f`
> (2027-01-01). Sections keep their original numbers; the
> [section map](README.md#section-map) locates every old
> section.

**Contents**

- [14. Reproducing the results](#14-reproducing-the-results)
  - [14.1 Data pipeline](#141-data-pipeline)
  - [14.2 Training](#142-training)
  - [14.3 Evaluation and diagnostics](#143-evaluation-and-diagnostics)
  - [14.3a Temporal decay half-life selection (M43.5a)](#143a-temporal-decay-half-life-selection-m435a)
  - [14.3b Temporal policy CV (M43.5a re-tune + M43.5c Elo season policy)](#143b-temporal-policy-cv-m435a-re-tune--m435c-elo-season-policy)
  - [14.3c Era-aware map win-rate shrinkage (M43.5b, task 150)](#143c-era-aware-map-win-rate-shrinkage-m435b-task-150)
  - [14.3d Cross-season temporal holdout (M45, task 151)](#143d-cross-season-temporal-holdout-m45-task-151)
  - [14.3e Off-season roster churn (M46a, task 152)](#143e-off-season-roster-churn-m46a-task-152)
  - [14.3f era_d00 shadow test (2027, pre-registered)](#143f-era_d00-shadow-test-2027-pre-registered)
  - [14.3g Churn-scaled Elo season regression (M46b, task 154)](#143g-churn-scaled-elo-season-regression-m46b-task-154)
  - [14.3h Player-continuity form (M46.5, task 155)](#143h-player-continuity-form-m465-task-155)
  - [14.3i Post-158 re-run of the research CV (task 159)](#143i-post-158-re-run-of-the-research-cv-task-159)
  - [14.3j Cold-side strength imputation (task 160)](#143j-cold-side-strength-imputation-task-160)
  - [14.3k Model-scale / flatness study (M56, task 162)](#143k-model-scale--flatness-study-m56-task-162)
  - [14.3l Calibration-procedure follow-up (M56b, task 164)](#143l-calibration-procedure-follow-up-m56b-task-164)
  - [14.3m l0p1_last2 shadow lane (Kickoff 2027, descriptive; M56c, task 165)](#143m-l0p1_last2-shadow-lane-kickoff-2027-descriptive-m56c-task-165)
  - [14.4 The no-skill reference floors of section 4.4](#144-the-no-skill-reference-floors-of-section-44)
  - [14.6 Tests](#146-tests)

## 14. Reproducing the results

```bash
pip install -r requirements.txt
```

This appendix is the operations record. Sections 14.1-14.3 give the
development-corpus procedure (`--version v1`), together with the implementation
detail behind §3.4-§3.8 and §6.6-§6.11; the v1 numbers in §5-§9 are those of
the `2b6d401` snapshot (§3.1.1) and are not reproduced byte-for-byte by a fresh
v1 build, because the v1 scope has since gained four matches. The same applies
to every "Regenerate with …" line for a v1 result. The live system is built by
the all-region chain `scripts/pipeline.sh … --all-region --version world
--site-version v1`, whose runbooks are §14.7 and §14.8b. Sections 14.3a-14.3k
reproduce the research reports of §10 and §11. Code comments of the form
`# section N` refer to the sections of this README.

### 14.1 Data pipeline

```bash
python -m drivers.scrape                      # polite, cached, robots-aware
python -m drivers.reparse_cache               # offline player-id backfill
python -m drivers.materialize --version v1    # matches, maps, veto_actions, player_map_stats
python -m drivers.resolve_identities --version v1  # team_identity_id
python -m drivers.labels     --version v1     # four-way labels plus signed margin
python -m drivers.splits     --version v1     # chronological train/test split
```

These steps are the data head of `scripts/pipeline.sh refresh` and
`retrain` (see §14.7). The scheduled GitHub Actions workflow that runs the
chain end to end, gates the result and commits it is §14.8: a cadence
refresh at minutes 13 and 43 of every hour, a daily retrain at 07:41 UTC,
and a weekly Monday 06:00 UTC backstop.
By default the chains scrape the tracked-events registry (see §14.8a);
plain `drivers.scrape` with no flags still reads the legacy `config.json`
`event_urls` key, and `scripts/pipeline.sh --config-events` restores that
config-driven path.

`player_map_stats` carries an additive `player_id` column (the player's
numeric vlr.gg id from its `/player/<id>/` link, or null when the link is
missing), and `report.json` gains `player_rows_missing_id` — the count of
player rows whose id is null.

M44 adds trailing `season`/`region` columns to `matches`, `labels` and
`splits`, and `report.json` gains `season_counts` (per-year match
counts), `season_source_counts` (`event_name`/`date`/`missing`) and
`season_date_year_mismatch`.

**Backfilling player IDs (M43a).** The `reparse_cache` step now runs
automatically after `scrape` in both chains, so a cache scraped before the
player-id column is re-parsed offline (no network) on every refresh/retrain.

**Multi-season history (M43).** 2024/25 history is *opt-in* and never
enters the scheduled refresh or CI cache:

```bash
python -m drivers.scrape --include-history   # event_urls + history_event_urls
```

`config.json` holds four verified 2024/25 EMEA Stage event URLs under
`history_event_urls`, the input of the EMEA-only `v2` corpus. (Kickoffs were
originally excluded because `event_stage` then required a `Stage N` token; it
now parses Kickoff names, and the multi-year all-region corpus of §10.1, built
from its own scope, includes them.) The `dataset_scopes` key pins `v1` to
`{"from": "2026-04-01"}`, so `materialize --version v1` drops any cached match
dated before the first 2026 era and records the dropped count as
`matches_skipped_out_of_scope` in `report.json` — a cache that later gains
history can never silently change v1. (A dateless completed match is also
dropped under a floor, since it has no chronological position; downstream as-of
feature parsing already rejects null dates.) A version with no scope entry
materialises every cached completed match (the pre-M43 behaviour).

The 2024/25 map pools are not guessed: `derive_map_pools` reads the
scraped vetoes and writes evidence runs (consecutive matches that
vetoed the same 7-map pool) to `data/<version>/map_pool_runs.json`:

```bash
python -m drivers.derive_map_pools --version v2
```

**M43c2 runbook** (needs network):

```bash
python -m drivers.scrape --include-history
python -m drivers.reparse_cache
python -m drivers.materialize --version v2
python -m drivers.derive_map_pools --version v2
# write the 2024/25 eras into config.json from the evidence runs
python -m drivers.resolve_identities --version v2
```

**M43c2 outcome.** The runbook above produced 258 matches (2024 S1/S2,
2025 S1/S2 and 2026 S1/S2) with every metric at parity with the 2026
reference, so no parser fix was needed. The veto evidence yielded five
pre-2026 eras (M43c2), expanded by M47b's `world_multi`/`tier2`
evidence to fifteen eras, now extended by M47c's 2023 evidence to
seventeen eras, now committed in `config.json` (the five eras from
`2026-s1-bind` on are unchanged and v1's tables are byte-identical):

| era | start | end | pool |
|---|---|---|---|
| 2023-lockin | 2023-02-13 | 2023-04-29 | Ascent Fracture Haven Icebox Lotus Pearl Split |
| 2023-league-bind | 2023-04-29 | 2024-02-16 | Ascent Bind Fracture Haven Lotus Pearl Split |
| 2024-s1 | 2024-02-16 | 2024-06-25 | Ascent Bind Breeze Icebox Lotus Split Sunset |
| 2024-s2-haven | 2024-06-25 | 2024-07-15 | Ascent Bind Haven Icebox Lotus Split Sunset |
| 2024-s2-abyss | 2024-07-15 | 2025-01-11 | Abyss Ascent Bind Haven Icebox Lotus Sunset |
| 2025-kickoff | 2025-01-11 | 2025-03-13 | Abyss Bind Fracture Haven Lotus Pearl Split |
| 2025-s1-fracture | 2025-03-13 | 2025-06-07 | Ascent Fracture Haven Icebox Lotus Pearl Split |
| 2025-toronto | 2025-06-07 | 2025-07-03 | Ascent Haven Icebox Lotus Pearl Split Sunset |
| 2025-s2-bind | 2025-07-03 | 2025-09-12 | Ascent Bind Corrode Haven Icebox Lotus Sunset |
| 2025-champions | 2025-09-12 | 2025-11-04 | Abyss Ascent Bind Corrode Haven Lotus Sunset |
| 2025-offseason | 2025-11-04 | 2026-01-09 | Abyss Bind Corrode Haven Pearl Split Sunset |
| 2026-s1-pre | 2026-01-09 | 2026-03-31 | Abyss Bind Breeze Corrode Haven Pearl Split |
| 2026-s1-bind | 2026-03-31 | 2026-05-02 | Bind Breeze Fracture Haven Lotus Pearl Split |
| 2026-s1-ascent | 2026-05-02 | 2026-07-15 | Ascent Breeze Fracture Haven Lotus Pearl Split |
| 2026-s2-breeze | 2026-07-15 | 2026-08-17 | Ascent Breeze Haven Lotus Split Summit Sunset |
| 2026-abyss | 2026-08-17 | 2027-01-01 | Abyss Ascent Haven Lotus Split Summit Sunset |
| 2027-kickoff-pearl | 2027-01-01 | — | Abyss Ascent Haven Lotus Pearl Split Summit |

`v2` is **local-only**: `data/v2/` is gitignored, CI never scrapes or
materialises v2 (it builds the all-region `world` scope from the tracked-events
registry, §14.8b), and no model is trained on v2. The v2 identity resolution
now resolves fully: 37 identities, with 10 recency decisions that all carry
Liquid's Stage 2 roster to `474@644710` (each logged as a `disambiguate` event
in `data/v2/identity_transitions.json`).

#### `world2026` scope (M47.1a)

`world2026` is a separate, isolated 2026 all-region dataset scope: all
completed matches from the eight 2026 Stage 1/2 league events (EMEA,
Americas, Pacific, China), the two 2026 Masters events (Santiago,
London), and Valorant Champions 2026. Each match carries its *event's*
region (`emea`, `americas`, `pacific`, `china`, or `international`),
and the three-player identity rule runs across all regions (502
matches, 63 identities at first build). `config.json` declares it under
`event_scopes`, with an explicit event-name allowlist and its own cache
`cache/vlr_cache_world2026.sqlite3`; identity overrides live in the
tracked `team_identity_overrides.world2026.json` (never the global
overrides file). Materialising `world2026` reads the scope cache,
filters by the event allowlist, ignores `dataset_scopes`, and adds an
additive `scope` block to `report.json`.

Rebuild it locally (staged, strictly sequential, robots.txt respected,
`--delay 3`; stop immediately on HTTP 403/429):

```bash
cp cache/vlr_cache.sqlite3 cache/vlr_cache_world2026.sqlite3  # optional seed
python -m drivers.scrape --scope world2026 --delay 3
python -m drivers.reparse_cache --db-path cache/vlr_cache_world2026.sqlite3
python -m drivers.materialize --version world2026
python -m drivers.resolve_identities --version world2026 \
    --overrides team_identity_overrides.world2026.json
python -m drivers.labels --version world2026
```

`world2026` is **not** run by `scripts/pipeline.sh` or the scheduled
refresh workflow (the rolling all-region `world` scope in §14.8b is
what CI builds), and `data/world2026/` is not committed. `v1` and `v2`
are unaffected: their default cache, scrape URLs, identity overrides,
and materialised artifacts stay byte-identical.

#### Multi-year world dataset (`world_multi`, M47a)

`world_multi` is the local multi-year all-region dataset scope that
feeds M43.5/M45/M46 (season boundaries): **55 verified events** from
2023, 2024, 2025 and 2026 (the 10 events on vlr's VCT 2023 overview
page, the four league regions x Kickoff/Stage 1/Stage 2 of 2024-2026
plus each year's Masters and Champions, and the 11 rolling `world`
events), with **Kickoffs included** and **showmatches excluded** (the
scope sets `exclude_showmatches: true`, so materialising drops completed
matches whose `series_stage` starts with `showmatch` and counts them
under `matches_skipped_showmatch` in `report.json`). Each match carries
its event's region and the M44 `season` column. The 2023 list includes
the China Champions Qualifier (id 1664, region `china`): China was not
partnered in 2023 and that event was its only path to Champions 2023,
so M47c included it for 2023 warm-up symmetry across all four regions.
In total 1,885 matches and 4,794 maps were materialised (10 showmatches
dropped, 0 failed pages). The pre-M47c state is preserved in
`data/world_multi_pre148/` and
`cache/vlr_cache_world_multi.pre148.sqlite3` (both local/gitignored).

It is **local and offline only**: its cache
(`cache/vlr_cache_world_multi.sqlite3`) and output (`data/world_multi/`) are
gitignored, it is not in CI, and the live `world` model and site do not use it.
Seed the cache read-only from the world cache, crawl with the polite, resumable
`drivers.scrape_tier2` (see the tier-2 subsection of §14.1 for its flags and
exit codes: `0` complete, `1` failed matches, `2` robots.txt failed, `3`
disallowed URLs, `4` configuration error, `5` blocked by vlr.gg — stop, never
retry, `6` fetch cap — re-run to resume), and materialise:

```bash
# seed from the world cache (read-only source; 673 pages / 658 matches)
python - <<'EOF'
import sqlite3
src = sqlite3.connect(
    "file:cache/vlr_cache_world.sqlite3?mode=ro", uri=True)
dst = sqlite3.connect("cache/vlr_cache_world_multi.sqlite3")
src.backup(dst)
dst.close()
src.close()
EOF
python -m drivers.scrape_tier2 --scope world_multi \
    --listings-only --max-fetches 60 --delay 1.5
python -m drivers.scrape_tier2 --scope world_multi \
    --max-fetches 1370 --delay 1.5
python -m drivers.materialize --version world_multi --output-dir data
# M47c 2023 extension: first a listings-only pass (--max-fetches 40;
# 10 new listing fetches, the 45 old listings cached), then the match
# pass (--max-fetches 590; 333 match fetches, 0 failed, 0 disallowed)
# against the existing world_multi cache.
```

**M47b: eras, identities and audits.** `config.json` held the 15
evidence-backed eras (M47c added two 2023 eras; see the era table
near the M43c2 outcome above:
`2024-s1` starts 2024-02-16 and the new `2025-kickoff`, `2025-toronto`,
`2025-champions` and `2025-offseason` eras plus the earlier
`2026-s1-pre` start are derived from the `world_multi` + `tier2` veto
pools); `features.h2h_context.event_stage` accepts the 2024
`Champions Tour 2024: Masters Madrid` / `Masters Shanghai` names as
`1.5`. The scope's identity overrides live in
`team_identity_overrides.world_multi.json` (the shared 712804 Liquid
override plus a `continue` override for FURIA's 427994 stand-in match),
and resolved into 109 identities before M47c (138 on the extended
2023-2026 corpus, with no new overrides needed). Rebuild and audit
locally with:

```bash
python -m drivers.resolve_identities --version world_multi --output-dir data \
    --overrides team_identity_overrides.world_multi.json
python -m drivers.labels --version world_multi --output-dir data
python -m drivers.splits --version world_multi --output-dir data
python -m drivers.diagnose_rating_graph --version world_multi --output-dir data
```

Known Bo5 actor-order exceptions (recorded for M45 to report or exclude;
`utils/veto_format.py` is unchanged): the 2023 LOCK//IN Grand Final
167393, the 2023 China Qualifier Grand Final 235559, the 2024 Kickoff
Grand Finals 297258, 298835, 303086, 303095 and the 2025 China Stage 1
Grand Final 473244.

**M47c: 2023 season extension.** The 10 VCT 2023 events added in
`config.json` `event_scopes.world_multi` were crawled with the same
polite, resumable driver (343 new HTTP fetches total: 10 listings + 333
match pages; 0 failed, 0 disallowed), materialised, and audited. Two
2023 map-pool eras were derived from the veto evidence and prepended to
`config.json` `eras` (`2023-lockin` 2023-02-13..2023-04-29 with the
Icebox pool, and `2023-league-bind` 2023-04-29..2024-02-16 with Bind
instead of Icebox; the 15 existing eras are byte-identical).
`features.h2h_context.event_stage` maps the 2023 names: LOCK//IN and
the two international events to `1.5`, the three regional Leagues to
`1`, and the three Last Chance Qualifiers plus the China qualifier to
`2`. The extended corpus resolves into 138 identities with the same two
`team_identity_overrides.world_multi.json` overrides; the 2026 side
partition equals `data/world`'s and the 2024-2026 partition equals the
pre-M47c snapshot's. Labels/splits were regenerated (1,602 train / 283
test; the trailing-15% test now starts 2026-06-19, while M45 uses the
whole 2026 season). `world_multi` remains local and offline: its cache
and output are gitignored, it is not in CI, and the live `world` dataset,
live model artifacts, export, site and caches are byte-identical.

#### Score parser: final-page tolerance (§3.4)

Final-page tolerance (M55b2, task 156) is opt-in: `parse_match` parses
map blocks strictly by default. Only a caller that passes the
keyword-only `tolerate_final_map_errors=True` opts in, and even then a
tolerant retry happens only when a block raises `VlrMapDataError` (a
data-validity failure: illegal score, overtime margin under 2, broken
half-split invariant or a winner that contradicts the score) on a
finished page (status `completed`, first header note exactly `final`,
both series scores parsed). Tolerant mode drops each invalid map block
with a WARNING (match id, block index, map name, reason) and keeps the
rest, so a page whose only valid data is the series score becomes a
completed series-only match (`maps == []`). The live scrape path
(`get_match`, `drivers.scrape`, `drivers.upcoming`) and the live
`reparse_cache` step never pass the flag, so a data typo or a vlr
layout change still fails loudly (exit 1, chain stops) instead of
being cached as a partial match. Only the offline tier-2 backfill
(`drivers.reparse_cache --scope tier2 --include-unmatched
--tolerate-final-map-errors`) opts in. Structural failures (missing map
name, `.ovw-table` count other than 0 or 2, an unnamed player row)
still raise plain `VlrParseError` on a final page even with the flag,
and forfeit pages (`forfeited by ...`) keep raising. A final page with
no winner span, no `live` note, both scores parsed, a drawn `N:N`
(`N > 0`) and `best_of == "Bo2"` is marked `completed`; a non-Bo2 1:1,
a 0:0 or an unequal-score final without a winner span stays `upcoming`.
An `"N Maps"` header note sets `best_of` to `Bo<N>` when no `Bo<N>`
note is present (`"2 Maps"` -> `"Bo2"`).

#### Team identity resolver (§3.5)

`python -m drivers.resolve_identities` writes
`data/<v>/team_identities.parquet` (one row per side) **only when every
side resolves**, and always writes `data/<v>/identity_transitions.json`
(events plus the unresolved list). Exit codes: `0` all resolved, `1` input
error, `2` invalid overrides, `3` unresolved. The checked-in
`team_identity_overrides.json` lets a human force a `roster` (replace an
incomplete five), a `new` identity (a deliberate split), or a `continue`
(a deliberate merge), each with a required `reason`.

A stand-in split (§3.5) **resolves without stopping** rather than failing
with `multiple_predecessors`. The signal is the WARNING log line
(`disambiguated: match … by recency`) plus the `disambiguate` events in
`data/<v>/identity_transitions.json`. After every refresh, read those
events (and the resolver log); a `continue` override (point the
low-retention side at the last regular match before it) re-links the
split and remains the fix.

The M43a cache backfill (`reparse_cache`) runs automatically after
`scrape` in every pipeline chain, and the resolver runs right after
`materialize`; an exit `3` stops the chain, so a CI run fails loudly when
a real roster is incomplete. The remedy is local: run the same chain with
`scripts/pipeline.sh` (for example `scripts/pipeline.sh refresh`), read
`data/<version>/identity_transitions.json` (`data/v1/identity_transitions.json`
for the default chain), edit the overrides file
(`team_identity_overrides.json` for the default scope) until the resolver
exits 0, and commit the overrides.

`drivers.evaluate.load_feature_matches_table` re-keys
`matches.parquet`'s `team1_id`/`team2_id` to a feature key: an identity
whose every side sits on one page and whose page hosts only it collapses
to the raw page id, and anything else keeps its `team_identity_id` (which
contains `@`). The loader raises on a missing `team_identities.parquet`
(telling you to run the resolver), a missing side row, an extra
`match_id`, or a `team_id` mismatch — a stale table fails rather than
mis-keying.

#### Pre-debut identities (§3.6)

`python -m drivers.resolve_pre_debut_identities` reads the upcoming
fixtures' team ids, fetches each team's current vlr.gg page roster (scope
cache with a 48 h TTL; an immediate stop on a block), and compares the
starters (roster entries without a role tag) with every identity's last
complete roster. The driver runs as an optional step of the live tail in
`scripts/pipeline.sh` right before the export. Per-page decisions are
`keep`, `continue` (carry-over from the matched identity), `new` (a
rebuilt page starts a fresh `<page>@predebut` identity; `--no-split`
disables this), `debut`, `inconclusive`, `ambiguous`, `no_evidence`,
`conflict` (a duplicate effective key is demoted) and
`override_unresolved`.

The live workflow runs splits: `.github/workflows/refresh.yml` pins
`PRE_DEBUT_SPLIT: "1"`, so rebuilt rosters split into new identities
before their first match and get the player-based cold-start prior
(M55c). `scripts/pipeline.sh` keeps its own carry-over-only default
(`--no-split` unless `PRE_DEBUT_SPLIT=1`) for manual runs.

The artifact is `data/<version>/pre_debut_identities.json` (gitignored,
regenerated each run; the export and `rebrand_artifact` read it
fail-soft and drop stale or dangling entries). Manual overrides live in
the checked-in `pre_debut_identity_overrides.json`
(`{"schema_version": 1, "overrides": []}`): each entry has a `page_id`,
`action` (`continue` with `from_page_id`, `new` or `ignore`) and a
`reason`; a structurally invalid file exits 2. The export summary line
ends with `pre_debut_continue=<n> pre_debut_new=<n>
cold_start_priors=<n>` (fixture-side override counts and the number of
cold-start priors applied). To run it without network access, pass `--offline`
(uses cached pages regardless of TTL); a missing or empty fixtures file
writes a zero-entry artifact and exits 0.

#### Tier-2 scrape and compact artifact (§3.7)

The tier-2 cache DB is `cache/vlr_cache_tier2.sqlite3`. The scrape
(`drivers.scrape_tier2`) counts listing, pagination and match pages
against the per-run `--max-fetches` cap (robots.txt is not counted).
Cached listings and cached matches are reused, so a re-run resumes where
a capped run stopped. Progress is written atomically to
`data/tier2/scrape_progress.json` after every event, every 25 HTTP
fetches and at exit. Exit codes: `0` complete, `1` complete with failed
matches, `2` robots.txt fetch failed (nothing fetched), `3` complete with
robots-disallowed URLs, `4` configuration error, `5` blocked by vlr.gg
(stopped immediately, never retried), `6` fetch cap reached (re-run to
resume). Useful flags: `--event-id` to restrict to one or more events,
`--listings-only` to fetch/count the event listings without match pages,
`--offline` for zero HTTP (cached coverage only), `--refresh-listings` to
re-fetch cached listings.

```bash
# scrape (one-off, about 3.5k match pages; resume with the same command)
python -m drivers.scrape_tier2 --scope tier2 --max-fetches 5000 --delay 1.5
# recover cached final pages that never produced a matches row (zero HTTP;
# --tolerate-final-map-errors is the explicit opt-in to final-page tolerance)
python -m drivers.reparse_cache --scope tier2 --include-unmatched \
  --tolerate-final-map-errors
# materialise the full tables under data/tier2/ (gitignored)
python -m drivers.materialize --version tier2 --output-dir data
# build and verify the small committed artifact
python -m drivers.tier2_data build --output-dir data
python -m drivers.tier2_data verify --output-dir data
```

The committed artifact is four files under `data/tier2/` (negated back
into git; the materialised tables, `report.json` and progress/log files
stay ignored):

- `tier2_matches.parquet` — one row per completed series with both team
  ids present: `match_id`, `event_id`, `event_name`, `region`, `date`,
  `season`, `series_stage`, `best_of`, `team1_id`, `team1_name`,
  `team2_id`, `team2_name`, `team1_score`, `team2_score` (maps won).
- `tier2_maps.parquet` — `match_id`, `map_index`, `map_name`,
  `team1_score`, `team2_score` (rounds), for the kept matches.
- `tier2_rosters.parquet` — one row per match, side and player:
  `match_id`, `team_id`, `player_id`, `player_name`, `maps_played`,
  `on_first_map` (the same first-map roster rule as
  `resolve_identities.build_side_rosters`).
- `tier2_manifest.json` — `schema_version` 1, `scope`, `built_at`,
  `window`, `counts`, per-event match counts and dates, per-file
  `sha256`/`rows`/`bytes`, and a `scrape` summary copied from the
  progress file when present.

`drivers.tier2_data.load_tier2_compact(directory)` is the reader for
downstream code (M55c): it validates the manifest schema version, file
hashes, row counts, required columns and match-id referential integrity,
raising `Tier2ArtifactError` on any mismatch. A diagnostic coverage
audit (`drivers.audit_tier2_coverage`) traces each 2026 Stage 2 debut
team's starters and each live pre-debut roster to their last league or
tier-2 team before the debut time.

#### Cold-start priors (§3.8)

The pure estimator is `features/cold_start_prior.py`; as-of input
assembly is `drivers/cold_start_priors.py`; the additive keyword-only
`initial_ratings` mapping threads through `features.elo`, the batched
and single-row `models._shared` region paths, `drivers.evaluate`, the
trainer, the replicates and the promotion gate (`None` or `{}` is
bit-identical to the default path; it requires
`region_offset_prior_sd == 0.0`). Flat Elo comes from
`elo.ratings_as_of`, last appearances from `last_appearances`, and the
static region from `elo.team_league_regions`. The activity window of
`DEFAULT_PARAMS` uses `activity_anchor="region_last_map"` (review A1
option (i)); `D4_PARAMS` uses `activity_anchor="as_of"`.

The backtest driver is:

```bash
# rolling evaluation of flat, prior and exploratory arms; JSON report
# at data/world/cold_start_prior_evaluation_report.json (gitignored)
python -m drivers.evaluate_cold_start_prior --version world --output-dir data
```

Flags: `--tier2-dir` (default `<output-dir>/tier2`), `--prior-from`
(default `2026-07-01`), `--eval-start`, `--refit-days`,
`--bootstrap-draws`, `--seed`, `--no-exploratory`, `--report-path`
(must not end in `_model.json`). The pre-registered adoption test uses
the production temperature arm's per-map four-way log loss, paired
match-clustered percentile bootstrap (10000 draws, seed 2026 + subset
offset), primary set P = played eval rows where exactly one side is
among the 14 promoted Stage 2 debut keys, overall set O = all played
eval rows, and rejects iff the 95% CI of Δ = loss(prior) − loss(flat)
has `ci95_low > 0` on P or O; binary log loss, RPS, the ordinal kind,
the secondary sets S1–S3 and the exploratory arms E1–E6 are reported
and never gate (results in §10.7). M55c2's confirmatory re-run under
the amended anchor (`--no-exploratory`, report
`cold_start_prior_evaluation_report_amended.json`) gave the same
verdict **adopt** with the identical P/O numbers. None of the 15
in-corpus priors changed beyond 4.6e-13 (float summation order): on the
2026 corpus the two anchors select the same active sets at every debut
cutoff, while the amendment fixes the anchor for the off-season live
fixtures. The exploratory arms never change `DEFAULT_PARAMS`. The report
adds the non-gating `prior_d4` arm (the task-143 `D4_PARAMS`),
`priors_d4`, `prior_change` and the `prior_d4` vs `flat` and `prior` vs
`prior_d4` bootstrap comparisons.

**Live wiring (M55c2, task 144).** The live tail gains an optional
step between `resolve_pre_debut_identities` and `export_predictions`:

```bash
python -m drivers.build_cold_start_priors \
  --version world --output-dir data   # optional; failure -> flat export
```

It deletes its `--out` path first (so a failed run leaves no stale
artifact), exits 0 without writing when
`<output-dir>/<version>/model_form.json` is absent, and otherwise
writes `data/<version>/cold_start_priors.json` (gitignored, never
committed): `schema_version` 1, `dataset_version`, `computed_at`,
`as_of`, `dataset_max_date`, `prior_from`, `params`,
`tier2_built_at`, `counts` (`in_corpus`, `fixture_cold`,
`fixture_cold_with_roster`, `fixture_cold_anchor_only`) and `entries`
sorted by key. Each entry carries `key`, `kind` (`in_corpus` or
`fixture_cold`), `team_name`, `page_id`, `pre_debut_decision`,
`region`, `region_source` (`league`, `fixture_event`, `starters` or
null), `as_of`, `region_mean`, `cohort_gap`, `anchor`, `n_valued`,
`raw_mean`, `weight`, `prior` and its `starters` values. In-corpus
entries use the D2 rule (first completed side on or after
`2026-07-01`, as-of each key's own first side); fixture-cold entries
cover fixture pages whose effective identity key has no completed map
before `--as-of` (never a key with history). Their starters come from
the pre-debut entry roster, their region from the fixture's tracked
event region, else the starters' majority last-team region, else the
anchor fallback. The two key sets are asserted disjoint.

`drivers/export_predictions.py` gains `--cold-start-priors PATH`
(default `<output-dir>/<version>/cold_start_priors.json`) and loads it
softly: missing (INFO), malformed (WARNING), wrong `dataset_version`
or stale `dataset_max_date` (WARNING), non-model-form version
(WARNING) and no entries (INFO) all run flat. `load_cold_start_priors`
also rejects (ValueError) any finite prior outside the inclusive range
`[PRIOR_MIN, PRIOR_MAX]` = `[1000.0, 2000.0]` Elo, so a corrupt
out-of-range artifact makes the soft loader warn and run flat. The
mapping is passed as `cold_start_priors=` to `Predictor`; if Predictor
construction with priors raises `ValueError`/`TypeError`, the export
logs a WARNING and retries without priors. The summary line appends
`cold_start_priors=<n>` after `pre_debut_new`.

`train_model_form.py`, `train_bootstrap_replicates.py` and
`check_model_promotion.py` gain `--tier2-dir` (default
`<output-dir>/tier2`) and `--no-cold-start-prior`; the gate scores the
candidate and baseline with the same mapping (the feature regime
belongs to serving, not to a model) and records
`cold_start_priors: {applied, n_keys}` in `promotion_report.json`.
`drivers.evaluate` (on the model-form `ordinal_logit_temperature` arm)
and `drivers.evaluate_series` take the same two flags, score with the
same soft mapping, and record `cold_start_priors: {applied, n_keys}` in
their reports (§14.7). The other evaluation drivers stay flat;
`retrospective_forecasts` trains per day
in `<work-dir>/<day>/`, where no `tier2/` exists, so it stays flat
unless there are D2 keys and a tier-2 dir.

**Failure policy.** The pipeline step is optional (WARNING, continue);
the export's loader and Predictor-construction retry fall back to flat;
training, replicates and the gate catch every exception in a soft
wrapper (WARNING, flat) so their exit codes are unchanged.

### 14.2 Training

The `v1` commands train the development models; the live `world` models
are trained by `drivers.train_model_form` inside the all-region chain
(§14.7, §14.8b).

```bash
python -m drivers.train_ordinal_logit          --version v1
python -m drivers.train_multinomial_logit      --version v1
python -m drivers.train_binary_logit           --version v1
python -m drivers.train_temperature_scaling    --version v1   # must follow the base retrain
python -m drivers.train_conditional_logit_ban  --version v1
python -m drivers.train_conditional_logit_pick --version v1
python -m drivers.train_bootstrap_replicates   --version v1   # must follow every retrain

# world model-form replicate refresh (M52; run after train_model_form)
python -m drivers.train_bootstrap_replicates   --version world
# CI uses --only-if-present on the promoted daily branch: the tracked
# data/world/model_form_bootstrap_replicates.json file's existence is
# the opt-in switch, so a missing file is a no-op and never created.
```

Two ordering rules are enforced in code, not merely documented. The temperature
artifact and the bootstrap-replicate artifact each store a provenance copy of the
base model's thresholds and **raise** rather than silently pairing with a
retrained base model. In model-form mode the replicate file instead carries a
SHA-256 fingerprint of `ordinal_logit_model.json`,
`temperature_scaling_model.json` and `model_form.json`: a mismatch logs a
WARNING naming `train_bootstrap_replicates.py` and suppresses intervals
(never raises), and the artifact is written atomically. The model-form
replicates reproduce the served point model's temperature scaling by using
one shared base temperature per replicate (`temperature = "shared_base"`)
rather than raw uncalibrated probabilities or a per-replicate temperature.

### 14.3 Evaluation and diagnostics

```bash
python -m drivers.evaluate --version v1 --model four_way_baseline
python -m drivers.evaluate --version v1 --model ordinal_logit
python -m drivers.evaluate --version v1 --model ordinal_logit_temperature
python -m drivers.evaluate --version v1 --model multinomial_logit

python -m drivers.diagnose_proportional_odds       --version v1   # section 6.3
python -m drivers.ablate_granularity               --version v1   # section 6.4, the gate
python -m drivers.evaluate_temperature_calibration --version v1   # section 6.5

python -m drivers.evaluate_veto                    --version v1   # section 7.3
python -m drivers.evaluate_conditional_logit_ban   --version v1
python -m drivers.evaluate_conditional_logit_pick  --version v1

python -m drivers.evaluate_series                  --version v1   # section 8.2
python -m drivers.evaluate_stage_isolation         --version v1   # section 8.3
python -m drivers.evaluate_compounding_diagnostics --version v1   # section 8.4

python -m drivers.evaluate_bootstrap_intervals       --version v1  # section 9.1, epistemic
python -m drivers.evaluate_veto_conditional_variance --version v1  # section 9.1, structural
python -m drivers.evaluate_reliability_diagrams      --version v1  # sections 9.2-9.4

python -m drivers.evaluate_region_splits --version world2026 --lambda-diagnostic  # section 6.7, M49
python -m drivers.diagnose_rating_graph --version world2026  # section 6.8, M47.5/M48
python -m drivers.evaluate_region_splits --version world2026 --sd-grid 0,50 --m48 \
  --dump-predictions ~/.cache/vctpredictor/t112/preds \
  --report-path data/world2026/region_feature_evaluation_report.json  # section 6.8, M48
python -m drivers.evaluate_region_splits --version world2026 --sd-grid 0,50 --m48 \
  --m48-arms m48_sep_wide --m48b \
  --dump-predictions ~/.cache/vctpredictor/t113/preds \
  --report-path data/world2026/opponent_adjusted_evaluation_report.json  # section 6.9, M48b
python -m drivers.evaluate_region_splits --version world2026 --sd-grid 0,50 --m48c \
  --dump-predictions ~/.cache/vctpredictor/t115/preds \
  --report-path data/world2026/cross_scale_evaluation_report.json  # section 6.10, M48c
python -m drivers.evaluate_full_retrain \
  --dump-predictions data/world2026/full_retrain_dumps  # section 6.11, M50b
```

Every driver writes its report as JSON under the version directory it was given,
alongside the tables and fitted artifacts.

#### Scale-up experiments on `world2026` (§6.6-§6.11)

The commands above reproduce the reports of §6.7-§6.11. Implementation
notes for each step follow.

- **Cross-region path (§6.6).** `features.h2h_context.event_stage` returns
  `1.5` for a name without a `Stage N` token that matches
  `^(?:Valorant (?:Masters|Champions)|Champions Tour \d{4}: Masters)\b`
  (later extended to `LOCK//IN`) and raises `ValueError` otherwise (for
  example `Champions Tour 2024: Ascension`). `features.elo` holds
  `REGION_OFFSET_PRIOR_SD = 50.0`; team league regions come from completed
  non-`international` rows; `prior_sd = 0.0` disables the offset, and
  single-region tables take a fast path that returns the Elo column
  untouched. `features.elo.region_offsets_as_of` also reports region-graph
  connectivity and memoises single-row fits. `features.first_blood`
  counts skipped map groups (null `first_kills`/`first_deaths` or
  `sum(FK) != sum(FD)`) in `maps_skipped`.
- **Veto models (M47.1c).**
  `evaluation.veto_evaluation.derive_veto_tag_team_ids` derives each
  match's `{tag: team_id}` map from the veto and matches tables (failing
  loudly on an ambiguous match), and the replay uses
  `pool_source="observed"`. Both trainers expose the pair together as
  `--multi-region`; without the flag v1 keeps the closed table and the era
  pool, byte-identically.
- **Fit strictly before a date (`--train-before`).**
  `utils.splits.split_matches_before(df, cutoff)` labels matches dated
  strictly before the cutoff `train` and the rest `test`; `drivers.splits
  --train-before YYYY-MM-DD` selects it (mutually exclusive with an
  explicit `--test-frac`). The per-day recipe is in §14.5c.
- **Champions 2026 evaluation.** `python -m drivers.evaluate_cross_region`
  runs the Champions 2026 held-out evaluation (cutoff `2026-09-24`, event
  `Valorant Champions 2026`) plus the Masters London validation window and
  writes `data/world2026/cross_region_evaluation_report.json` (baseline,
  no-offset, offset and temperature arms; a pure-Elo diagnostic grid; a
  paired match-level bootstrap; connectivity; the offset trajectory; and
  runtime).
- **Region-split harness (§6.7, M49).** A configuration is a
  `ModelConfig` preset (a name plus a strictly as-of `feature_fn`); deltas
  are reported as `<name>_minus_sd50`. Windows are `[eval_start +
  k*refit_days, eval_start + (k+1)*refit_days)`. Splits are `all`,
  `within_region` (`event_kind == league`), `cross_region`
  (`pair_kind == cross`), `international`, `international_same`, and each
  international event's `all` and `cross` rows; a league row tagged
  `cross` raises. `python -m drivers.evaluate_region_splits --version
  world2026 --lambda-diagnostic` runs the 7-point SD grid at
  `l2_lambda = 1.0` plus six diagnostic SD x λ configurations and writes
  `data/world2026/region_split_evaluation_report.json` (no model
  artifacts). `--no-series`, `--max-windows`, `--sd-grid`, `--baseline-sd`
  and `--refit-days` serve smoke runs.
- **Region strength and connectivity (§6.8, M48/M47.5).**
  `region_strength_as_of` returns the offsets with prior and posterior
  SDs, shrinkage, effective map counts and the region graph;
  `batched_region_strength_diff` is its batched sibling. Gated regions are
  listed in `gated_regions`. `python -m drivers.diagnose_rating_graph
  --version world2026` writes `data/world2026/rating_graph_connectivity.json`
  (38 cutoffs, about 10 s). `models._shared.build_region_feature_matrix`
  takes a `RegionFeatureSpec` (`fold_prior_sd`, `tau_all`, `tau_season`,
  `include_cross_elo`) and appends `region_strength_diff` and optionally
  `cross_elo_differential`; the default builders and v1 artifacts are
  untouched. `--m48` adds the four arms, `--m48-arms` selects a subset and
  `--dump-predictions DIR` writes per-configuration map and series CSVs.
  The adoption run is `python -m drivers.evaluate_region_splits --version
  world2026 --sd-grid 0,50 --m48 --dump-predictions <dir> --report-path
  data/world2026/region_feature_evaluation_report.json` (6 configurations,
  22 windows, about 11.7 min).
- **Opponent-adjusted inputs (§6.9, M48b).** Expected win probabilities
  come from `features.elo.batched_expected_win_probability`.
  `features/opponent_adjusted.py` has no sibling feature imports;
  composition happens in `models._shared` (`M48B_FEATURE_SPECS`,
  `build_opponent_adjusted_matrix`). R5 lists skipped events in
  `r5_skipped_events`. Command: `python -m drivers.evaluate_region_splits
  --version world2026 --sd-grid 0,50 --m48 --m48-arms m48_sep_wide --m48b
  --dump-predictions <dir> --report-path
  data/world2026/opponent_adjusted_evaluation_report.json` (6
  configurations, 22 windows, about 11.4 min).
- **Cross-region scale correction (§6.10, M48c).** The `delta` grid is
  `np.arange(-600, 601) * 0.005` (restricted to `[0.05, 20.0]`);
  `temperature_scaling.select_temperature(is_cross, T_w, T_c)` routes
  rows. `m48c_rsw` uses the additive `penalty_weights` argument of
  `ordinal_logit.fit`. `models._shared.ModelFormSpec`, `MODEL_FORM_SPECS`,
  `ADOPTED_MODEL_FORM`, `model_form_penalty_vector` and
  `model_form_to_dict` record the model form that training and serving
  consume; temperatures are refitted at every retrain by the same
  out-of-fold procedure. Command: `python -m drivers.evaluate_region_splits
  --version world2026 --sd-grid 0,50 --m48c --dump-predictions <dir>
  --report-path data/world2026/cross_scale_evaluation_report.json` (7
  configurations, 22 windows, about 14.2 min).
- **Full retrain (§6.11, M50b).** `drivers/evaluate_full_retrain.py`
  scores the four arms through the additive
  `evaluation.region_splits.run_rolling_alternative_arm`. The report
  records `ADOPTED_MODEL_FORM = "m48_sep_wide"` and
  `final_model_form.changed == false`. Command: `python -m
  drivers.evaluate_full_retrain --dump-predictions
  data/world2026/full_retrain_dumps` (about 6.5 min; report
  `data/world2026/full_retrain_report.json`).

### 14.3a Temporal decay half-life selection (M43.5a)

*Purpose.* Walk-forward selection of an exponential-decay sample weight
on the EMEA-only `v2` corpus (the first half-life study; superseded by
§14.3b). Results: §10.2.

Each training map's weight is `w_i = 0.5 ** (age_i / half_life)`, where
`age_i` is days from the map's match date to the fold's latest training
date, rescaled to mean 1 (`models/_shared.py::decay_weights`); `half_life
= inf` is the unweighted baseline. The grid is `{60, 90, 120, 180, 270,
365, 545, 730, inf}` days. The best finite candidate by pooled validation
loss is selected only if it beats `inf` by more than one standard error of
the per-fold loss differences; otherwise `inf` is reported ("weighting not
supported by CV").

```bash
python -m drivers.select_half_life --version v2
```

Report: `data/v2/half_life_selection.json`. The driver excludes two maps
with a pre-existing first-blood gap (matches `459856` and `482510`,
recorded under `excluded_maps`) and scores 548 train maps in 5 folds (450
validation maps). The served model is unweighted.

### 14.3b Temporal policy CV (M43.5a re-tune + M43.5c Elo season policy)

*Purpose.* Re-tune the half-life with the live `m48_sep_wide` form, and
tune the Elo season policy (`features/elo.py::SeasonPolicy`: partial
regression to 1500 and/or a boosted K for a team's first N maps of a
season), on `world_multi`. Results: §10.2.

**Provisional run (task 147; superseded).** Scores 2025 only (1,272 maps
/ 498 matches) with the runtime guard active (`refit_days = 7` unless the
baseline wall time exceeds 8 minutes, then 14). It selects nothing on its
own:

```bash
python -m drivers.tune_temporal_policy --version world_multi --output-dir data
```

Report (gitignored): `data/world_multi/temporal_policy_selection.json`.

**Decisive 2023-2025 run (task 149).** 2023 is warm-up only, scoring
starts on 2024-01-01 (the module constant and CLI default `EVAL_START =
2025-01-01` are unchanged), and `--pin-refit-days` disables the guard so
`refit_days = 7` stays fixed:

```bash
python -m drivers.tune_temporal_policy --version world_multi --output-dir data \
  --eval-start 2024-01-01 --pin-refit-days --report-path \
  data/world_multi/temporal_policy_selection_2023_2025.json
```

Report (gitignored):
`data/world_multi/temporal_policy_selection_2023_2025.json` (56 windows; input
sha256 hashes recorded in the report and the checkpoint fingerprint). The
protocol shared by every decisive run in §14.3b-§14.3k is that of §4.5: tables
truncated before `TUNE_END = 2026-01-01`, V = 2,376 maps / 932 matches (1,104
in 2024 and 1,272 in 2025), temperature- arm four-way map log loss, a 10
000-draw paired match-cluster bootstrap with seed 2026 and one shared draw
matrix, and the one-SE rule with ties to BASE. Families are tuned
independently, and a combined configuration runs only when at least two
families are non-BASE.

### 14.3c Era-aware map win-rate shrinkage (M43.5b, task 150)

*Purpose.* Discount the per-map history behind `map_win_rate_diff` by an
era- or stint-scoped λ (definition in §10.3; `era` uses
`utils.config.load_config().era_as_of`). BASE (λ = 1) is the existing
`None` path, byte-identical in the single-row and batched builders. The
grid is `era_d00`, `era_d25`, `era_d50`, `era_d75`, `stint_d00`,
`stint_d25`, `stint_d50`, `stint_d75`; ties prefer BASE, then `stint`
before `era`, then the larger λ. Results: §10.3.

```bash
python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --families map_scope \
  --eval-start 2024-01-01 --pin-refit-days \
  --prior-report data/world_multi/temporal_policy_selection_2023_2025.json \
  --report-path data/world_multi/temporal_policy_selection_m43_5b_2023_2025.json
```

`--prior-report` supplies the half-life and Elo choices of §14.3b. The
BASE arrays equal the task-149 BASE bit for bit. With one non-BASE family,
the combined configuration is reported by reference (`combined` is null).
Serving wiring (`build_feature_vector`) is not implemented.

### 14.3d Cross-season temporal holdout (M45, task 151)

*Purpose.* The pre-registered one-shot 2026 season holdout of §10.4.
`utils/splits.py` is not extended: `splits.split_matches_before(matches,
"2026-01-01")` is already an exact whole-season holdout, and the driver
asserts that its frozen training match ids equal that function's train
ids. Results: §10.4.

Protocol: `world_multi` truncated before 2027-01-01; H26 is every played
2026 map (1,588 maps / 622 matches). Arms `base`, `era_d00` (BASE plus
`MapScopePolicy("era", 0.0)`) and `hl730` (BASE plus
`half_life_days=730.0`, reference only), all with flat priors. Modes:
walk-forward weekly refit 7 (decision mode, 33 windows, 2026-01-15 to
2026-10-15), frozen cross-season (one window trained on everything before
2026) and the within-season tail (one window from 2026-08-19, 256 maps /
98 matches).

```bash
python -m drivers.evaluate_season_holdout --version world_multi \
  --output-dir data \
  --report-path data/world_multi/season_holdout_2026.json
```

Report: `data/world_multi/season_holdout_2026.json` (checkpoints in
`...json.d/`, 9 files). Subsets: `all` 1588/622, `cross_region` 173/68,
`early_2026` 379/144, `first_n` 250/112, `international` 210/82,
`rest_2026` 1209/478, `tail` 256/98, `within_region` 1378/540
(maps/matches). Walk-forward training sizes run from 1,263 to 1,881
matches.

| Arm | Walk-forward LL | Frozen LL | Within-tail LL | Walk-forward RPS |
|---|---|---|---|---|
| `base` | 1.012841 | 1.016166 | 0.950191 | 0.723969 |
| `era_d00` | 1.012115 | 1.015605 | 0.950854 | 0.722974 |
| `hl730` | 1.012739 | 1.016218 | 0.950384 | 0.723749 |

The within-tail column scores only the 256 tail maps, so the columns are
not like-for-like; on the tail alone the walk-forward, frozen and
within-tail losses are 0.949724 / 0.952341 / 0.950191 (`base`), 0.950333 /
0.952531 / 0.950854 (`era_d00`) and 0.949590 / 0.952522 / 0.950384
(`hl730`). The report also holds every gap and weighting delta by mode
and subset.

### 14.3e Off-season roster churn (M46a, task 152)

*Purpose.* The `roster_churn` family of §10.5. A side's roster for a
match is the set of distinct non-null `player_id` values on its lowest
`map_index`, valid only with exactly five ids. `prev` is the identity's
latest roster from an earlier season, `opener` its season-opener roster
(`strict_opener=False`, the default, admits the own-match opener), and
`days = (t_ns - opener.date_ns) // 86_400_000_000_000`. Roster overrides
come from the `player_ids` entries of
`team_identity_overrides.world_multi.json` (one override: FURIA's stand-in
opener, match `427994` side 2). Candidates `churn_h014`, `churn_h030`,
`churn_h060`, `churn_h120`, `churn_hinf`; BASE is the dead
`roster_decay` column; ties prefer BASE, then the longer half-life.
Results: §10.5.

```bash
.venv/bin/python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --families roster_churn \
  --eval-start 2024-01-01 --pin-refit-days \
  --map-scope-report data/world_multi/temporal_policy_selection_m43_5b_2023_2025.json \
  --identity-overrides team_identity_overrides.world_multi.json \
  --report-path data/world_multi/temporal_policy_selection_m46_roster_churn_2023_2025.json
```

`--map-scope-report` supplies task 150's report, validated on protocol,
windows, V and inputs, for the follow-up configurations; both follow-ups
were `not_run` because the family chose BASE. Feature checks: 21 continued
identities with a pre-season roster in 2024 and 29 in 2025; under
`churn_hinf`, 1,656 of the 2,376 V rows have a side with churn > 0. The
batched column takes under 0.1 s, and single-row and batched builds agree
bit for bit on a 300-row sample.

### 14.3f era_d00 shadow test (2027, pre-registered)

*Purpose.* Operate the prospective comparison of §10.8. Following the
maintainer's decision of 2026-12-24 (M45) — **do not adopt era_d00; shadow-test
it in 2027** — the shadow was implemented in task 153. The shadow is never
displayed on the site (no contract, frontend or site-copy change) and never
affects live outputs; a shadow failure is only a pipeline WARNING.

**What runs where.** In `.github/workflows/refresh.yml` the workflow env
sets `SHADOW_ERA_D00: "1"`. `scripts/pipeline.sh` defaults the toggle to
`0`; only `0` and `1` are valid (any other value exits 64). With the
toggle on, `refresh --all-region --site-version S` appends
`drivers.shadow_era forecast` after `run_live_tail` (13 -> 14 steps), and
`daily --all-region --site-version S` appends `shadow_era train` then
`shadow_era forecast` after the live tail on all three daily paths
(retrained, up-to-date, rejected), making the totals 24/16/22 instead of
22/14/20. Each shadow step runs under `timeout -k 30 1200` (soft
`--max-seconds 600` inside `forecast`); a nonzero exit (including 124)
prints `pipeline: WARNING: shadow step [i/n] shadow_era <sub> failed
(exit N); live outputs unaffected` and continues. With
`SHADOW_ERA_D00=0` every step count, argv and message is unchanged. The
v1 chains (`--config-events`, non-all-region) and `report` never run
shadow steps. The counts above are for this lane alone: the workflow env
also sets `SHADOW_L0P1_LAST2: "1"`, which runs the second, descriptive
lane after the era_d00 steps, so the deployed totals are 15 (refresh)
and 26/18/24 (daily); that lane is described in §14.3m.

**Files.** The shadow directory defaults to `<output-dir>/shadow_era_d00`
and holds the three trained model artifacts
(`ordinal_logit_model.json`, `temperature_scaling_model.json`,
`model_form.json`), `shadow_provenance.json` and the append-only
`shadow_log.jsonl`. The workflow's tracked-file guard allowlist and
commit step include exactly these five files (`.gitignore` negates
`shadow_log.jsonl` and `shadow_provenance.json`; the model files are
already negated). A commit whose only change is in the shadow files still
lands, because the predictions-only no-op skip does not match it (rare:
the first shadow bootstrap, or a shadow retrain on a day with unchanged
live probabilities; it costs one extra Vercel deploy).

**Pairing rule (by construction).** `shadow_era train` reads the live
`training_set.json` sidecar and requires its match-id SHA-256 to equal
the current raw matches' hash: if the sidecar is missing or the hashes
differ it logs a WARNING and exits 0 writing nothing (so a rejected
promotion or unchanged live model keeps the shadow paired). An up-to-date
check skips work when `shadow_provenance.json` matches every live and
shadow file hash, `live_training_set_sha256` and `era_config_sha256`.
Otherwise it runs `drivers.splits.main` in-process when
`<version>/splits.parquet` is absent, then the **same**
`train_model_form --model-form adopted` CLI path with
`--map-scope era:0 --artifact-dir <tmp>`, validates the artifacts (policy
exactly era/0.0, converged, `n_train` and `feature_names` equal to live),
`os.replace`s the three JSONs into the shadow directory and writes
`shadow_provenance.json` atomically **last**. Validation failure removes
the temp dir, leaves the old shadow files untouched, and returns 1.
Before creating its temp dir, `train` removes stale
`shadow_era_d00_train.*` directories left in the shadow directory's
parent by an earlier killed run. They are untracked and never
committed.
`era_config_sha256` is the SHA-256 of canonical
`config.json["eras"]` (sorted keys, compact separators). `shadow_era
forecast` re-checks every provenance hash, including live training-set
and era-config hashes, against the current files; any mismatch or absent
provenance logs `shadow stale/absent`, appends nothing and exits 0.

**Forecast entries and guards.** `forecast` reads and contract-validates
the site `predictions.json`, takes `as_of = generated_at`, and for each
fixture (ascending `scheduled_at`, then `match_id`) resolves
`as_of_era = era_as_of(as_of)` and `scheduled_era = era_as_of(
scheduled_at)`. A `ConfigError` (A3: no configured era covers a date)
skips that fixture with a WARNING and counts it in the summary; the live
forecast is untouched. The scheduled era's `map_pool` is the pool, and
both arms (`live` = committed live model; `era_d00` = shadow model with
`MapScopePolicy("era", 0.0)`) are scored on **every** pool map from the
same run and as-of with the shared tables, key resolution, pending
placeholder and cold-start priors. Each fixture's live arm is checked
against the logged greedy per-map probabilities (`live_parity`
`checked`/`mismatched`, WARNING on a mismatch). Entries are
`log_schema: 1` with sorted keys, `logged_at == as_of`, eras, provenance
hashes, pool, both arms, parity and `content_hash` (canonical JSON over
every field except `as_of`, `logged_at`, `content_hash`, with
probabilities rounded to 12 decimals per M54). Append-only dedupe: an
entry is appended only if no entry exists for its `match_id` or the
latest one has a different `content_hash`; a no-change rerun leaves the
file and mtime untouched. The log is rewritten via temp file + fsync +
`os.replace` with an assertion that the old bytes are a prefix; a
malformed existing line raises naming its line number and is never
repaired. Per-fixture `ValueError`/`KeyError`/`ConfigError` skip only that
fixture. `--max-seconds` (default 600) stops scheduling new fixtures once
elapsed and logs the count left. If `GITHUB_STEP_SUMMARY` is set both
subcommands append one summary line (e.g. `shadow era_d00 forecast: 12
fixtures, 12 appended, 0 skipped, parity 36/36`); the driver never writes
`GITHUB_OUTPUT`. The forecast never computes losses.

**Pre-registered 2027 comparison (written 2026-12-24, before any 2027
data; the read itself is NOT part of task 153 and happens in later
tasks, one per look, each planned on or after its read date).** The
constants are also in `drivers.shadow_era.PREREGISTERED_READ`.

- **Arms.** `live`: the committed live `m48_sep_wide` at forecast time.
  `era_d00`: the shadow, retrained in lock-step with live. `Δ =
  mean(era_d00) - mean(live)`; negative means era_d00 is better.
- **Unit.** One completed 2027 map meeting all of: (a) it belongs to a
  match with at least one shadow-log entry whose `as_of` is strictly
  before both the entry's `scheduled_at` and the match's start time in the
  read-time `world` matches table, using the **latest** such entry (both
  arms from that one entry, same run and as-of); (b) it has a row in the
  read-time `world` labels table (forfeits and unlabeled maps excluded);
  (c) its map name is in the entry's `pool`; (d) the entry's
  `live_parity.mismatched == 0`; (e) A3 read-time era rule: the read-time
  `config.json` assigns the entry's `as_of` to the same era (name and
  start) as the logged `as_of_era`, excluding forecasts scoped under a
  config later corrected. **Orientation:** the outcome ordinal is
  relative to the entry's `team_a_id`; if the raw match's team1 page id
  equals the entry's `team_b_id`, reverse the four probabilities; if it
  equals neither, exclude the map and count it. Every exclusion is
  counted and reported by reason.
- **Metric (primary).** Per-map four-way log loss of the
  temperature-scaled served probabilities
  (`evaluation.region_splits.map_row_losses(...)["map_log_loss"]`), mean
  over units (the 147-151 primary temperature-arm metric applied to what
  was actually served). **Secondary:** `map_rps` from the same function.
  (The live forecast log stores only greedy-veto maps; the shadow log
  carries both arms for every pool map from the same run.)
- **Bootstrap.** `region_splits.make_cluster_draws(match_ids, 10000,
  seed=2027)` plus `paired_bootstrap_delta`: paired, match-cluster, 10 000
  draws, seed **2027**, percentile intervals, one draw matrix per look
  shared by the LL and RPS deltas.
- **Looks (two, Haybittle-Peto, no other peeking).** **Look 1, interim
  (Kickoff + Masters 1):** units with match start < 2027-04-01T00:00 UTC,
  read in a task started on or after 2027-04-08; requires >= 150 units
  otherwise the look is skipped; **EARLY PASS iff** Δ LL point < 0 and
  the 99.8th percentile of the bootstrap Δ LL draws is < 0 (one-sided
  alpha ~0.001) and Δ RPS point <= 0; otherwise continue with no adoption
  and no futility stop. **Look 2, final:** units with match start <
  2027-09-01T00:00 UTC (Kickoff through Stage 2, about 2-3 era starts),
  read in a task started on or after 2027-09-08; **PASS iff H1** Δ LL
  point < 0 and its bootstrap CI95 high < 0 (strict; M45/151's H1, the
  M48c R1 superiority standard) **and H2** Δ RPS point <= 0; otherwise
  **FAIL**, graded like 151: `fail_contradicted` if Δ LL >= 0, else
  `fail_inconclusive` if CI95 high >= 0, else `fail_guard`. Overall
  one-sided alpha ~0.026.
- **Validity gates at each look (report, no verdict, if hit).** If more
  than 10 % of otherwise-eligible maps are excluded by rule (e), or more
  than 1 % of entries have a parity mismatch, the look is **compromised**;
  report it to the user with no verdict. Coverage (units / completed
  tracked 2027 maps) is reported.
- **Reported only (no decision).** Kickoff subset (match start <
  2027-03-01); early-era subset (match start < its era start + 14 days);
  per region and within- vs cross-region; ordinal-free binary log loss.
- **Power (honest).** The 151 WF CI half-width gives SE ~0.000334 at
  1588 maps, so SE(N) ~0.000334*sqrt(1588/N). Look 2 at N ~1100 (expected
  coverage of the tracked events) gives SE ~0.0004: if the true Δ equals
  the 2026 holdout point (-0.000726), z ~1.8, P(pass) ~0.45; at the
  CV+holdout precision-weighted -0.00025, P ~0.09. Look 1 (N ~450, SE
  ~0.00063) needs Δ-hat < -0.0019, plausible only if the early-era
  concentration seen in 2026 (gain inside an era's first 14 days) is
  about 3x the season average. A2 (live `world` is 2026-only, transfer
  likely weaker) makes the lower numbers more likely. **A FAIL is the
  likely outcome; it means "not adopted", not "harmful".**
- **No peeking.** Until a look's read date nobody computes or prints any
  loss-based comparison of the arms on 2027 maps. Allowed before then:
  operational counts (entries, skips, parity, coverage). The shadow
  driver never computes losses.
- **Adoption.** Only after an EARLY PASS or a final PASS; adoption is a
  separate task (switch the live form, then the P31 gate on its first
  retrain, then a maintainer decision).

**First deployment (bootstrap).** After the shadow commits are pushed:

1. Dispatch the Refresh workflow with `retrain=true`, or let the
   `41 7 * * *` daily schedule run the same daily chain.
2. In the run log, the `shadow_era train` and `shadow_era forecast`
   step lines appear after the live tail, with no
   `pipeline: WARNING: shadow step`. The job summary shows
   `shadow era_d00 train: trained` and a forecast line with parity
   `k/k`.
3. The bot commit adds the four `data/shadow_era_d00/` files
   (`shadow_provenance.json` and the three model JSONs), plus
   `shadow_log.jsonl` once at least one fixture is listed; with no
   fixtures the forecast line reads `parity 0/0` and no log file is
   created.
4. The next refresh with unchanged live probabilities appends 0 shadow
   entries, and the shadow files are not re-committed.

**Operational note after an era edit.** Because the era-config hash is
part of the pairing, after any `config.json` era edit (for example the
Stage 1 pool rotation) dispatch Refresh with `retrain=true` so the shadow
retrains under the new config; until then `forecast` logs
`shadow stale/absent` and appends nothing (never failing the live
refresh). If the era edit lands while live promotion is
sticky-rejected (the live `training_set.json` sidecar does not match
the current matches), `shadow_era train` skips and `forecast` stays
paused on the era-config mismatch until a live model is promoted.
`retrain=true` alone does not unpause it; a `force_promote=true`
dispatch, or the next accepted promotion, does. The read of the 2027
data happens only in later tasks.

**State as of 2026-12-25.** Before the first 2027 match the live model and
the era_d00 shadow were retrained together twice, so both arms always share
the same features: first with the corrected `days_since_diff` rule (neutral
when either side is unseen, 30-day cap per side; task 158, §5.4), then with
the cold-side strength imputation (task 160, §5.4; the frozen `WORLD_SLOPES`
are unchanged by retrains). After each retrain the shadow's provenance
hashes matched the new live files before the next refresh. As of bot commit
`de186aa` (2026-12-25T16:44), `shadow_log.jsonl` held 28 entries; the count
grows with every cadence refresh that changes a fixture's entry. Of those
28, the 16 logged before the push (12 at 2026-12-24T20:34:16, 3 at
2026-12-25T07:46:25 and 1 at 2026-12-25T15:16:13, all with
`live_model_version 5d72ef3…`, the pre-158 live model) are history, and the
12 logged at 2026-12-25T16:41:50 with `live_model_version 64a4c48…` are the
entries the latest-entry rule reads, with both arms from that one entry
(later refreshes may append newer entries, which then become the latest).
The pre-registered constants, arms, looks and read rule are unchanged, and
no 2027 match had been played as of 2026-12-25.

### 14.3g Churn-scaled Elo season regression (M46b, task 154)

*Purpose.* The `churn_elo` family of §10.5. For each continued identity
and season, one event `(team_id, match_id, date_ns, churn)` applies `r <-
r - rho * churn * (r - 1500)` immediately before the identity's first map
of the opener match; new identities get no event, because their first map
already starts at the global mean (or their cold-start prior live). The
same adjusted replay feeds `elo_differential` and `region_strength_diff`.
`churn_regression` is mutually exclusive with a non-`None`
`season_policy` (`ValueError`). Candidates `churn_elo_r025`,
`churn_elo_r050`, `churn_elo_r100`; BASE is `no_churn_regression`; ties
prefer BASE, then the smaller ρ. Results: §10.5.

```bash
.venv/bin/python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --families churn_elo \
  --eval-start 2024-01-01 --pin-refit-days \
  --map-scope-report data/world_multi/temporal_policy_selection_m43_5b_2023_2025.json \
  --roster-churn-report data/world_multi/temporal_policy_selection_m46_roster_churn_2023_2025.json \
  --identity-overrides team_identity_overrides.world_multi.json \
  --report-path data/world_multi/temporal_policy_selection_m46b_churn_elo_2023_2025.json
```

Feature checks: 21 events in 2024 and 29 in 2025 (41 non-zero), each
matching the single-row churn of §14.3e bit for bit; no 2026 date enters
any event; the column pair takes about 3 s on all played rows, and
single-row and batched builds agree bit for bit on 380 rows.

### 14.3h Player-continuity form (M46.5, task 155)

*Purpose.* The `player_continuity` family of §10.5
(`features/player_form.py`). `PlayerContinuityPolicy(scope,
roster_source)`, with `scope` in `("young", "all")` and `roster_source`
in `("own_match", "previous_match")`, replaces `acs_form_diff` and
`rating_form_diff` with the mean over lineup players of each player's
recency-weighted form over their last `N = DEFAULT_FORM_WINDOW` (10) maps
with decay `DEFAULT_DECAY_RATE` (0.9, both untuned), on any team, region or
event. Identity overrides are not applied, because form describes who
played. `scope="young"` uses the team-level value when that side's
team window is full (at least 10 maps). Candidates `pc_young` and `pc_all`
(both `own_match`); BASE is `team_form`; ties prefer BASE, then
`pc_young`. Results: §10.5.

```bash
.venv/bin/python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --families player_continuity \
  --eval-start 2024-01-01 --pin-refit-days \
  --map-scope-report data/world_multi/temporal_policy_selection_m43_5b_2023_2025.json \
  --report-path data/world_multi/temporal_policy_selection_m46_5_player_continuity_2023_2025.json
```

Feature checks: player-map coverage is complete (3,206 maps, each with
ten `player_map_stats` rows; every V side-match has a five-player
lineup); `pc_all` changes the ACS column by more than 1 on 1,128 V maps;
single-row and batched builds agree bit for bit on 693 rows. In 2024 the
`rating` statistic is null on about 26% of rows.

### 14.3i Post-158 re-run of the research CV (task 159)

*Purpose.* Re-run every research family of §14.3b-§14.3e, §14.3g and
§14.3h at a fixed head (`ff207cd`) with the corrected `days_since_diff`
(§10.6) and no code change, using each family's pre-registered command
with only the report path changed. Every earlier report and `.d/`
checkpoint stays byte-identical. By design every downstream run reads
the **pre-fix** upstream reports, so its fixed settings are exactly the
pre-registered ones; each new report records the upstream path and
sha256. Results: §10.6 and the post-fix columns of §10.2-§10.5.

```bash
.venv/bin/python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --eval-start 2024-01-01 --pin-refit-days \
  --report-path data/world_multi/temporal_policy_selection_2023_2025_post158.json
.venv/bin/python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --families map_scope --eval-start 2024-01-01 \
  --pin-refit-days \
  --prior-report data/world_multi/temporal_policy_selection_2023_2025.json \
  --report-path data/world_multi/temporal_policy_selection_m43_5b_2023_2025_post158.json
.venv/bin/python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --families roster_churn --eval-start 2024-01-01 \
  --pin-refit-days \
  --map-scope-report data/world_multi/temporal_policy_selection_m43_5b_2023_2025.json \
  --identity-overrides team_identity_overrides.world_multi.json \
  --report-path data/world_multi/temporal_policy_selection_m46_roster_churn_2023_2025_post158.json
.venv/bin/python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --families churn_elo --eval-start 2024-01-01 \
  --pin-refit-days \
  --map-scope-report data/world_multi/temporal_policy_selection_m43_5b_2023_2025.json \
  --roster-churn-report data/world_multi/temporal_policy_selection_m46_roster_churn_2023_2025.json \
  --identity-overrides team_identity_overrides.world_multi.json \
  --report-path data/world_multi/temporal_policy_selection_m46b_churn_elo_2023_2025_post158.json
.venv/bin/python -m drivers.tune_temporal_policy --version world_multi \
  --output-dir data --families player_continuity --eval-start 2024-01-01 \
  --pin-refit-days \
  --map-scope-report data/world_multi/temporal_policy_selection_m43_5b_2023_2025.json \
  --report-path data/world_multi/temporal_policy_selection_m46_5_player_continuity_2023_2025_post158.json
.venv/bin/python -m drivers.evaluate_season_holdout --version world_multi \
  --output-dir data \
  --report-path data/world_multi/season_holdout_2026_post158.json
```

The feature-only check found 430 of 3,206 truncated rows changed, all in
column 9 (`days_since_diff`). The `base.json` checkpoints of the
downstream runs are bit-identical to the new F1 `base.json`. No
sensitivity run triggered.

### 14.3j Cold-side strength imputation (task 160)

*Purpose.* The backtest of §10.7 for the cold-side imputation
(`features/cold_impute.py`; rule and frozen `WORLD_SLOPES` in §5.4).
Results: §10.7.

The driver `drivers/evaluate_cold_impute.py` runs the production rolling
evaluation (`m48_sep_wide`, temperature arm; paired match-clustered
percentile bootstrap, 10 000 draws, seed 2026 plus a subset offset, pooled
seed 2026 + 10):

```bash
python -m drivers.evaluate_cold_impute --version world --output-dir data \
  --prior-from 2026-07-01 --eval-start 2026-04-13 \
  --report-path data/world/cold_impute_evaluation_report.json
python -m drivers.evaluate_cold_impute --version world_multi --output-dir data \
  --tune-end 2026-01-01 --prior-from 2024-01-01 --eval-start 2024-01-01 \
  --pool-with data/world/cold_impute_evaluation_report.json \
  --report-path data/world_multi/cold_impute_evaluation_report.json
```

Both reports are gitignored. The `world` run has 22 weekly windows; the
`world_multi` run (56 windows, priors league-only in effect) fits its own
slopes (Elo SD 103.95) and pools its cold rows with the `world` run. R4
is `check_model_promotion` without `--force`. Re-running
`evaluate_cold_start_prior` now includes the imputation, because its prior
arm uses the live defaults; existing local reports are not regenerated.
The `data/world/metrics_summary.json` summary describes the live retrain
(`model_version 64a4c48…`) scored with the in-corpus priors (task 167;
see §14.7).

### 14.3k Model-scale / flatness study (M56, task 162)

*Purpose.* The L2-strength family (R1) and the training-corpus study
(R2) of §11. The decisive BASE is the post-fix protocol of §14.3i; the R1
`base.json` equals the post-fix `base.json` bit for bit. Results: §11.

```bash
$PY -m drivers.tune_temporal_policy --version world_multi --output-dir data \
  --families l2_lambda --eval-start 2024-01-01 --pin-refit-days \
  --report-path data/world_multi/temporal_policy_selection_m56_l2_lambda_2023_2025.json

$PY -m drivers.evaluate_model_scale arms --output-dir data \
  --report-path data/world_multi/model_scale_study_m56.json

$PY -m drivers.evaluate_model_scale report --output-dir data \
  --report-path data/world_multi/model_scale_study_m56.json \
  --cv-report data/world_multi/temporal_policy_selection_m56_l2_lambda_2023_2025.json \
  --cv-base-reference data/world_multi/temporal_policy_selection_2023_2025_post158.json.d/base.json \
  --f6-checkpoint-dir data/world_multi/season_holdout_2026_post158.json.d
```

`$PY` is the project interpreter (`.venv/bin/python`). The `report`
subcommand rebuilds R2 from the `arms` checkpoints without refitting;
the `cv_base_reconstructed` check matches the new p_A within 5.6e-17. No
window temperature sits at the 0.05 or 20.0 grid bounds.

**Kickoff 2027 λ table (prospective record).** Replicas of the live
model at each λ, built from the launch commit as of 2026-12-25T16:41:50
(BASE replica gate: maximum |Δ| 2.22e-16 against the committed model on
all 12 fixtures). No fixture is above 0.75 or below 0.25 at any λ.

| λ | T | Σ\|β\| | Slate min / max / mean \|P − 0.5\| | LEVIATÁN v MIBR | Favourite flips vs live |
|---|---|---|---|---|---|
| 1.0 (live) | 0.6638 | 0.249 | 0.006 / 0.086 / 0.039 | 0.5720 | none |
| 0.03 | 4.8906 | 0.753 | 0.003 / 0.053 / 0.018 | 0.5055 | 801906, 801941 |
| 0.1 | 2.8892 | 0.593 | 0.003 / 0.059 / 0.021 | 0.5174 | 801941 |
| 0.3 | 1.4542 | 0.404 | 0.005 / 0.063 / 0.029 | 0.5411 | none |
| 3 | 0.3014 | 0.125 | 0.005 / 0.109 / 0.045 | 0.5884 | 801940 |
| 10 | 0.1072 | 0.047 | 0.006 / 0.120 / 0.049 | 0.5967 | 801940 |

The full 12-fixture table is a local task-162 artifact (sha256
`6209f753…`), saved for the Kickoff 2027 week-one read from 2027-01-11.

### 14.3l Calibration-procedure follow-up (M56b, task 164)

*Purpose.* The temperature-procedure family (R3) and the study report
(R4) of §11.8: the CV family through the tune driver, then the world
targets, live-path temperatures, gates and verdict through
`drivers.evaluate_calibration_procedure`. The decisive BASE is the
post-fix protocol of §14.3i, and R3's `base.json` equals the post-fix
`base.json` bit for bit. Results: §11.8.

```bash
$PY -m drivers.tune_temporal_policy --version world_multi --output-dir data \
  --families temperature_procedure --eval-start 2024-01-01 --pin-refit-days \
  --report-path data/world_multi/temporal_policy_selection_m56b_temperature_procedure_2023_2025.json

$PY -m drivers.evaluate_calibration_procedure arms --output-dir data \
  --report-path data/world_multi/calibration_procedure_study_m56b.json

$PY -m drivers.evaluate_calibration_procedure report --output-dir data \
  --report-path data/world_multi/calibration_procedure_study_m56b.json \
  --r1-report data/world_multi/temporal_policy_selection_m56_l2_lambda_2023_2025.json \
  --r2-report data/world_multi/model_scale_study_m56.json \
  --r3-report data/world_multi/temporal_policy_selection_m56b_temperature_procedure_2023_2025.json \
  --kickoff-table "$KICKOFF_TABLE"
```

`$PY` is the project interpreter (`.venv/bin/python`). The
`temperature_procedure` family registers the six selectable cells with
the constants `latest_folds` 2 and `shrunk_prior_sd` 0.5. `arms` scores
all 12 cells on the four W targets and computes the live-path
temperatures; `arms --gate-only` runs only the pre-launch BASE and
live-path gates. `report` rebuilds R4 from the R1, R2 and R3 reports,
the `arms` checkpoints and the Kickoff record without refitting.
`$KICKOFF_TABLE` is the frozen Kickoff 2027 record of §11.8, a local
task-164 artifact built by a local task-164 script; the driver's default
path points at it. That script clones the launch commit, copies
`data/world`, `data/v1` and the gitignored `data/tier2` tables into a
replica, rebuilds the cold-start priors and exports as of the committed
`data/v1/predictions.json` `generated_at`, and requires the BASE replica
to reproduce all 12 committed series probabilities within 1e-12. It then
trains `m48c_lam03` and `m56_l2_0p1` replicas with `train_model_form`,
rewrites only the `temperature` of each non-`oof_all` cell, exports
every cell and captures the serving vectors.

The report verifies, among other checks:

- **BASE invariance.** R3's BASE checkpoint equals the post-fix BASE on
  match ids, map and window indices and all losses (maximum |Δ| 0.0).
- **Fits unchanged by procedure.** For every R3 configuration the
  ordinal probabilities, window coefficients and all-rows window
  temperatures equal the R1 checkpoint of the same λ bit for bit.
- **Live path.** A fresh `t26_live` W BASE reproduces `data/world`: T
  0.6637520512605343 and served log loss 0.9247838291380269 on 197 maps.
  The live-path temperatures of all 12 cells equal the prototype of
  §11.8 exactly.
- **Basis.** 51 observed-block values reproduce the earlier task-162
  values (maximum |Δ| 5.42e-20), every earlier failing gate fails again,
  and R4 reproduces R3's choice, Δ and SE exactly.

Lane A (R3) took 6,067 s; lane B (the `arms` subcommand and the Kickoff
record) took 4,834 s, in parallel.

**Provenance.** R3 and the R4 arms ran on the launch commit `df6c2e8`
(R4's `git_head`); the R4 `report` step ran with the report-side
verification code at `a80f19b` (commits `ebfba98`, `7adf23a`, `a80f19b`;
§11.8). A `report` re-run at `a80f19b` reproduces R4 JSON-identically
apart from the Kickoff path string. sha256: R3 `dd7cffb7…`, R4
`dd0588ab…`, Kickoff record `96a689e2…` (captured vectors `9fb5aeb1…`).

### 14.3m l0p1_last2 shadow lane (Kickoff 2027, descriptive; M56c, task 165)

*Purpose.* Operate the descriptive `l0p1_last2` shadow of §11.8.
Following the maintainer's decision of 2026-12-26, the M56b candidate
`c*` runs as a second lane of the era_d00 shadow machinery of §14.3f
through Kickoff 2027. Everything in §14.3f applies unless stated here.
The lane is never displayed on the site, never affects live outputs, and
a lane failure is only a pipeline WARNING.

**Training path.** `drivers.train_model_form` has an opt-in
`--temperature-procedure {off,oof_last2,oof_shrunk}` flag that forwards
the procedure of §11.8 to `evaluation.region_splits.fit_window`. It
requires `--artifact-dir` (otherwise a usage error, exit 2), and the
trainer's existing check refuses an artifact directory that resolves to
`data/<version>`, so a procedure temperature cannot land in the live
model directory. With the flag set, the run also writes a fourth
artifact, `temperature_procedure.json` (procedure, `temperature`,
`temperature_oof_all`, `folds_used`, `n_rows_used`, `n_calibration`, the
two calibration NLLs and the grid bounds), and the temperature JSON's
`n_calibration` and NLLs describe the rows actually used. With the flag
absent the trainer's three artifacts are byte-identical to before. The
lane trains with

```bash
$PY -m drivers.train_model_form --version world --output-dir data \
  --model-form m56_l2_0p1 --temperature-procedure oof_last2 \
  --artifact-dir <temporary directory>
```

called in-process by `drivers.shadow_era train --lane l0p1_last2`, with
no `--map-scope`, so the artifact carries the live map-scope policy.

**Lane registry.** Both `shadow_era` subcommands take
`--lane {era_d00,l0p1_last2}`; the default `era_d00` keeps every argv,
file and message of §14.3f byte-identical. The `l0p1_last2` entry of
`drivers.shadow_era.LANES` fixes the shadow directory
`<output-dir>/shadow_l0p1_last2`, the temporary prefix
`shadow_l0p1_last2_train.`, the log kind `shadow_l0p1_last2`, the form
`m56_l2_0p1` with required `l2_lambda` 0.1, no map-scope argument, and
the procedure `oof_last2`. Pairing, the up-to-date check, the atomic
writes and the stale-temp-directory sweep follow §14.3f; the up-to-date
check also requires the provenance `arm`, `model_form` and
`temperature_procedure` to match the lane.

**Validation against live.** Before replacing any file, `train` requires
form `m56_l2_0p1` with `l2_lambda` 0.1, a map-scope policy equal to the
live `model_form.json` policy, a converged fit, `n_train` and
`feature_names` equal to live, and a procedure sidecar whose procedure is
`oof_last2`, whose `temperature` is finite, positive and exactly equal to
the temperature JSON's, and whose `n_calibration` equals `n_rows_used`.
A temperature at a grid bound is served and flagged
(`temperature_at_bound`) with a WARNING, never rejected. The sidecar
stays in the temporary directory and is removed with it. A validation
failure leaves the old shadow files untouched and returns 1.

**Files.** The five tracked files are `shadow_log.jsonl`,
`shadow_provenance.json`, `ordinal_logit_model.json`,
`temperature_scaling_model.json` and `model_form.json` under
`data/shadow_l0p1_last2/`. The workflow's tracked-file guard allowlist
and commit step list exactly these five; the sidecar and the temporary
directory stay gitignored. A commit whose only change is in either
lane's shadow files still lands (§14.3f).

**Pipeline.** `scripts/pipeline.sh` reads `SHADOW_L0P1_LAST2`,
independent of `SHADOW_ERA_D00`. It defaults to `0`, and only `0` and
`1` are valid: any other value exits 64 before any step runs, which
fails the live refresh or daily run, not just the lane, so the workflow
value must only ever be edited to `"0"` or `"1"`. With the flag on,
`refresh --all-region --site-version S` appends
`shadow_era forecast --lane l0p1_last2` after the live tail and after
any era_d00 step, and `daily --all-region --site-version S` appends
`train` then `forecast` for the lane after the era_d00 pair on all three
daily paths. With e and m the two flags (0 or 1), the totals are
13 + e + m for refresh and 22/14/20 + 2(e + m) for daily (retrained,
up to date, rejected). The workflow env sets both flags to `"1"`, so the
deployed totals are **15** and **26/18/24**. Each lane step runs under
the same `timeout -k 30 1200` wrapper (soft `--max-seconds 600` inside
`forecast`) and turns any nonzero exit into the
`pipeline: WARNING: shadow step …` line of §14.3f. The v1 chains and
`report` never run shadow steps.

**Forecast entries.** Entries have `log_schema` 1 and
`kind: "shadow_l0p1_last2"`, every era_d00 entry field with
`arms = {"live": …, "l0p1_last2": …}`, and one `shadow_model` block
copied from the provenance: `model_form`, `l2_lambda`,
`temperature_procedure`, `temperature`, `temperature_oof_all`,
`folds_used`, `n_folds_used`, `n_rows_used`, `n_calibration`,
`temperature_at_bound`, `n_train`, `trained_at`, the three shadow file
sha256s and `live_training_set_sha256`. `content_hash` covers
`shadow_model`, so a retrain appends a fresh entry for every fixture even
when the probabilities are unchanged, and T is logged at every retrain.
Every forecast summary line ends with the temperature, for example
`shadow l0p1_last2 forecast: 12 fixtures, 12 appended, 0 skipped, parity
36/36 T=1.117738`. Series probabilities are not logged (the scorer is
per map), and bootstrap replicates do not apply to either lane: the
shadow scorer is point-only and never reads or writes
`model_form_bootstrap_replicates.json`. The driver never computes
losses.

**Pre-registered descriptive read** (written 2026-12-26, before any 2027
data; constants in `drivers.shadow_era.PREREGISTERED_READ_L0P1_LAST2`,
pinned by a test; the read happens in a later task). `status`
`"descriptive"`, `confirmation_claim` false.

- **Arms and window.** `live`, `l0p1_last2` and `era_d00`; fixtures
  whose event name contains "Kickoff", scheduled in 2027; read after
  every Kickoff 2027 match is played.
- **Forecast rule.** For each match, each log contributes its last entry
  with `as_of < scheduled_at` (an absent append means unchanged
  content). `l0p1_last2` against `live` is paired within one entry, and
  live parity proves the live arm equals the served forecast;
  `l0p1_last2` against `era_d00` joins the two logs on `match_id`, whose
  chosen entries share `as_of` because both lanes run in the same
  pipeline invocation. Map probabilities are looked up by the played
  map's name in `pool`.
- **Metrics.** Primary: Δ = mean(`l0p1_last2`) − mean(`live`) of
  `map_log_loss`. Secondary: mean(`l0p1_last2`) − mean(`era_d00`),
  `map_rps`, calibration slope, sharpness and the temperature trajectory.
- **Bootstrap.** Paired, match-cluster, 10 000 draws, seed 2048,
  percentile intervals at 95%.
- **Role.** It feeds at most the PC-2 secondary line (`c*` against live
  as served); the frozen task-164 record stays the primary endpoint
  (§11.8).

**On the current corpus.** On the `world` corpus of 2026-12-25 the lane
trains on the same 1,071 maps as live and fits T = 1.1177376358858375
(all-rows T 2.8892256167887904) on folds [4, 5], 351 out-of-fold rows.
Its ordinal and model-form files (sha256 `ff3493ed…`, `ab2b3998…`) and
its T equal the frozen `l0p1_last2` record, and its forecasts on the 84
captured vectors equal the frozen record's for both arms (maximum |Δ|
0.0). Later retrains will move T, so the record and the lane diverge.

**First deployment (bootstrap).** Refresh never trains, so the lane
bootstraps on the first daily run after its commits reach the remote
(the `41 7 * * *` schedule, or a dispatch with `retrain=true`): any of
the three daily paths runs `train` then `forecast`. A `force_promote`
dispatch also takes the daily-retrain path, but it overrides a
metric-only rejection of the live model as well, so bootstrap with
`retrain=true` and without `force_promote`. The job summary then shows
`shadow l0p1_last2 train: trained` and a forecast line ending in `T=…`,
and the bot commit adds the lane's files (a shadow-only commit still
lands; one extra Vercel deploy). Until then each refresh logs
`shadow l0p1_last2 forecast: shadow stale/absent; nothing appended`.
The lane's files appear in the repository only after that first daily
run.

**Latency and staleness.** Lane steps run inside the pipeline step,
before the guard and commit. Measured locally, the lane adds about 74 s
per refresh and about 135 s per daily run that trains it (77 s when it
is up to date); lane training took 54.66 s and a forecast 73.66 s. A
hung lane step costs up to 1,230 s (the 1,200 s timeout plus the 30 s
kill grace), so about 20 minutes on a refresh and 41 on a daily run;
cadence ticks then queue in the `refresh-predictions` concurrency group.
A failed daily train leaves the lane stale until the next daily run,
because refresh never trains. During Kickoff 2027, the step summary's
`shadow l0p1_last2 train: …` and `forecast: … T=` lines show the lane's
state.

### 14.4 The no-skill reference floors of section 4.4

These are not produced by any driver. After running the pipeline of section
14.1, join the labelled outcomes to the split assignment on `match_id`, take the
four category shares over the training rows as a constant prediction, and score
that constant against every test row with the scoring primitives:

```python
import numpy as np
from utils.scoring import rps, log_loss

base = np.array([(train.outcome_ordinal == i).mean() for i in range(4)])
np.mean([rps(base, int(o)) for o in test.outcome_ordinal])
np.mean([log_loss(base, int(o)) for o in test.outcome_ordinal])
```

| Quantity | Value |
|---|---|
| Train base rate | `[0.4115, 0.0718, 0.0526, 0.4641]` |
| Constant-base-rate RPS on the test split | 0.7403 |
| Constant-base-rate log loss on the test split | 0.9935 |
| Uniform-prediction RPS | 0.8321 |
| Uniform-prediction log loss | 1.3863 |

### 14.6 Tests

```bash
pytest -m "not slow"     # fast suite, excludes end-to-end real-data driver runs
pytest                   # full suite, including the slow real-data tests
cd web && npm test       # Vitest suite
```

As of 2026-12-27 the fast suite collects 3,755 tests and the slow marker
41 more (3,796 in all); its last full run passed 3,754 with one known
pre-existing failure (`test_replicate_matrix_intervals_six_category_case`).
The web suite is 569 tests across 65 files, all passing.

