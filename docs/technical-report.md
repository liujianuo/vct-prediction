# Technical report: the long-form model record

> Archived verbatim from `README.md` at commit `22e242f`
> (2027-01-01). Sections keep their original numbers; the
> [section map](README.md#section-map) locates every old
> section.
> The [README](../README.md) is the current summary of
> the model and takes precedence where the two differ.


**A three-stage, veto-aware model for VALORANT Champions Tour match
outcomes, with four-way per-map granularity, all-region training and a
decomposed uncertainty budget.**

---

## Abstract

Conventional esports match predictors emit a single binary probability,
`P(Team A wins)`. That discards two things a VALORANT series actually
contains: *which maps get played*, which is the outcome of an adversarial
ban/pick veto in which teams deliberately remove their weak maps, and *how
decisively* each map is won. This project models both. Stage 1 predicts
the veto as a sequence of conditional-logit choices over a shrinking
candidate set. Stage 2 predicts, per map, an **ordered four-way**
distribution over A-regulation, A-overtime, B-overtime and B-regulation
with a proportional-odds logit and a one-parameter temperature. Stage 3
aggregates the per-map binaries into an exact series-scoreline
distribution by recursion, then marginalises over the Stage-1 veto
distribution.

The architecture was developed on a deliberately narrow corpus (VCT 2026
EMEA Stage 1 and Stage 2, 98 matches), on which a dedicated ablation
established that the four-way output costs nothing relative to a model
trained directly on the binary target. The live system is trained on the
2026 Stage 1 and Stage 2 events of all four VCT leagues plus both Masters
events and Champions (502 matches, 1,268 maps). Its map model,
`m48_sep_wide`, adds a hierarchical region-strength differential to the
thirteen development features; gives new or rebuilt teams a player-based
cold-start rating whose offset also moves their other team-strength
features; and is retrained daily behind a noise-aware promotion gate. On
the chronological held-out split (75 matches, 197 maps) the live map model
improves on a shrunk-win-rate baseline in log loss (0.9248 against
0.9317) and ranked probability score (0.7318 against 0.7428). The
veto-marginalised series predictor improves on a flat scoreline classifier
over 66 best-of-three series (log loss 1.3478 against 1.3783; match
accuracy 0.667 against 0.530, standard error 0.058). The learned ban and
pick models improve on a frequency baseline. The held-out sets are small,
so differences of this size are directional rather than established.

A research programme on a local multi-year corpus (2023-2026, 1,885
matches) tested temporal decay, season-boundary Elo policies, era-aware
map shrinkage, off-season roster churn, churn-scaled Elo and player-level
form under pre-registered selection rules with paired match-cluster
bootstrap inference. Only era-aware map shrinkage was selected by
cross-validation, by a margin of under two standard errors. Its 2026
season-holdout pass became inconclusive once a feature bug was fixed, and
it is now being tested prospectively in a pre-registered 2027 shadow
comparison. A study of the model's visibly compressed probabilities
("flatness") found the multi-year analogue of the live model
significantly too flat on cross-validation (calibration slope 1.65, 95%
CI [1.23, 2.07], where 1 is calibrated). The live-like data are too few
to distinguish calibration from that degree of flatness (slope 1.30,
[0.28, 2.43]). The pre-registered verdict is mixed. A pre-registered
follow-up then fitted the temperature on the two latest walk-forward
folds only: on cross-validation this removes the flatness (slope 1.01)
and lowers the loss, but not by enough to clear the strict adoption bar,
and on the closest analogue of a season opener it is significantly
worse. The live model is unchanged; the candidate runs as a descriptive
shadow through Kickoff 2027.

Three kinds of uncertainty are reported separately rather than collapsed
into a single error bar: irreducible match variance, parameter uncertainty
from a block bootstrap, and the structural spread across veto sequences.
Negative results are reported alongside the positive ones, and Section 12
states what this data scale can and cannot support.

**Provenance.** Numbers in this document come from two classes of source.
Committed artifacts are versioned in this repository: the fitted models
and sidecars under `data/world/` and `data/v1/`
(`*_model.json`, `model_form.json`, `model_provenance.json`,
`training_set.json`, the bootstrap replicates), the curated
`data/world/metrics_summary.json`, the shadow-test files under
`data/shadow_era_d00/` and `data/shadow_l0p1_last2/` (the latter written
by the scheduled workflow from the lane's first daily run, §14.3m) and
the compact tier-2 artifact under `data/tier2/`. Local reports (every
evaluation and research JSON under `data/<version>/`, including all of
`data/world_multi/` and `data/world2026/`) are gitignored; they are
regenerated by the command cited beside each number, which needs the
local scrape cache. Task and milestone numbers in parentheses, such as
"(M48, task 112)", identify the local workflow record of the run; those
records are not part of the public repository. Section 14 gives the
commands.

**Status (as of 2026-12-27).**

| Item | Value |
|---|---|
| Live dataset | `world`: 11 events of 2026, 502 matches, 1,268 maps |
| Live map model | `m48_sep_wide`: ordinal logit, 14 features, L2 λ = 1.0, temperature T = 0.6638 |
| Live `model_version` | `64a4c48…` (`data/world/model_provenance.json`) |
| Held-out summary | `data/world/metrics_summary.json`, summarised 2026-12-27T21:18:42, in-corpus priors |
| Prospective test | era_d00 shadow comparison on 2027 maps (§10.8, §14.3f) |
| Calibration follow-up | frozen Kickoff 2027 record with PC-1/PC-2 reads; `l0p1_last2` shadow, descriptive (§11.8, §14.3m) |
| Site | <https://vctpredictor.vercel.app> |

---

## Contents

1. [Problem formulation](#1-problem-formulation)
2. [System architecture](architecture.md#2-system-architecture)
3. [Data](#3-data)
4. [Evaluation protocol](#4-evaluation-protocol)
5. [Feature layer](#5-feature-layer)
6. [Stage 2, per-map outcome](#6-stage-2-per-map-outcome)
7. [Stage 1, veto prediction](#7-stage-1-veto-prediction)
8. [Stage 3, series aggregation](#8-stage-3-series-aggregation)
9. [Uncertainty and calibration](#9-uncertainty-and-calibration)
10. [Research programme on the live model form](#10-research-programme-on-the-live-model-form)
11. [Model flatness](#11-model-flatness)
12. [Limitations and negative results](#12-limitations-and-negative-results)
13. [Delivery surface](delivery.md#13-delivery-surface)
14. [Reproducing the results](reproducing.md#14-reproducing-the-results)
15. [Repository layout and engineering process](architecture.md#15-repository-layout-and-engineering-process)

---

## 1. Problem formulation

Given an upcoming match, defined by two teams, a series length of Bo1, Bo3 or
Bo5, a map pool, and an as-of date, produce the following.

**Per map, a four-way ordered distribution.**

| Category | Meaning |
|---|---|
| `A-regulation` | A reaches 13 with B at 11 or fewer |
| `A-OT` | map reaches 12-12, A wins overtime |
| `B-OT` | map reaches 12-12, B wins overtime |
| `B-regulation` | B reaches 13 with A at 11 or fewer |

The four sum to 1. The ordering is not arbitrary. The categories run from
"decisive A" through "narrow A" and "narrow B" to "decisive B", which is a
genuine ordinal scale. That is what motivates the proportional-odds model of
section 6 and the choice of the Ranked Probability Score as the headline metric,
since RPS penalises a miss into an *adjacent* category less than a miss into a
distant one, which a plain log loss does not.

**Per series, a scoreline distribution.** Bo3 over `(2-0, 2-1, 1-2, 0-2)`, Bo5
over `(3-0, 3-1, 3-2, 2-3, 1-3, 0-3)`. Marginalising recovers the plain binary
match-win probability, so nothing is lost relative to a conventional predictor.

**The veto, explicitly.** Map selection is adversarial, not random: teams ban
maps they are weak on and pick maps they are strong on. Modelling it captures a
real causal mechanism and yields the project's most distinctive output, a
statement of the form *"A is favoured overall, but conditional on this particular
veto, B becomes the favourite."* That is only expressible because Stage 1
produces a distribution over sequences and each sequence carries its own
conditional Stage-3 result.

---

## 3. Data

Source: [vlr.gg](https://www.vlr.gg), server-rendered HTML, parsed with
`requests` and BeautifulSoup through a rate-limited, robots-respecting scrape
driver backed by a SQLite page and match cache. The architecture was first
developed on a deliberately narrow corpus, covering one region, one map-pool
era and two events, because the viability gate of section 6.4 had to
establish whether the four-way output specification holds up *at small
scale* before widening. The data were then widened in three directions:
across regions (the live corpus), across seasons (research only, §10) and
into tier-2 competition (input to the cold-start prior only, §3.7-§3.8).

### 3.1 Corpora

Each corpus is a dataset version materialised into `data/<version>/` by
`drivers.materialize` (§14.1). Counts are completed matches and played maps
from each version's `report.json` (for `tier2`, from
`data/tier2/tier2_manifest.json`), except for `v1`, whose counts are those of
the development snapshot of §3.1.1.

| Version | Role | Coverage | Matches / maps | Storage |
|---|---|---|---|---|
| `v1` | development corpus; v1 artifacts; site directory | VCT 2026 EMEA Stage 1 and Stage 2 | 98 / 244 (development snapshot, §3.1.1; the scope now materialises 102 / 255) | artifacts committed, tables local |
| `v2` | multi-season EMEA check | EMEA Stage 1 and Stage 2, 2024-2026 | 258 / 648 | local |
| `world2026` | static all-region scope for the scale-up experiments (§6.6-§6.11) | the 11 events below | 502 / 1,268 | local |
| `world` | **live corpus**, rolling | 2026 Stage 1 and 2 of the four leagues, Masters Santiago and London, Champions (11 events) | 502 / 1,268 | models and summary committed; tables rebuilt by CI |
| `world_multi` | research corpus (§10, §11) | 55 events, 2023-2026, Kickoffs included | 1,885 / 4,794 | local |
| `tier2` | cold-start prior input (§3.7) | 73 Challengers, Ascension and qualifier events | 3,399 / 7,519 | compact artifact committed |
| `shadow_era_d00` | 2027 shadow comparison (§10.8) | trained on `world` | n/a | models, provenance and log committed |
| `shadow_l0p1_last2` | Kickoff 2027 descriptive shadow (§11.8) | trained on `world` | n/a | models, provenance and log committed by the workflow from its first daily run (§14.3m) |

The live `world` scope materialises from 658 cached match pages; its
overtime rate is 0.1033 (131 of 1,268 maps), against 0.1097 on
`world_multi`. `world2026` covers the same 11 events as `world` in an
isolated cache, so the scale-up experiments of §6.6-§6.11 are not moved by
later scrapes. `world_multi` holds 331, 434, 498 and 622 matches in 2023,
2024, 2025 and 2026, and 392, 391, 391, 392 and 319 in the Americas, China,
EMEA, Pacific and international events respectively.

#### 3.1.1 Development corpus (`v1`)

The tables below describe the v1 snapshot on which the development
artifacts of Sections 5-9 were fitted. The snapshot predates the last four
EMEA Stage 2 matches: the v1 scope now materialises 102 matches and 255
maps (Stage 2 has 60 matches, ending 2026-08-30). The committed `data/v1/`
artifacts were later refitted on that grown corpus by the retired v1 CI
chain (commit `e3254ec`, 217 training maps), and the refitted temperature
sits at the 20.0 grid bound; v1 artifacts are no longer served. The
development values quoted in this document are those of the fit committed
at `2b6d401`.

| Table | Rows |
|---|---|
| `matches` | 98 |
| `maps` | 244 |
| `veto_actions` | 672 |
| `player_map_stats` | 2,420 |

| Property | Value |
|---|---|
| Events | VCT 2026 EMEA Stage 1 (42 matches), Stage 2 (56 matches) |
| Date range | 2026-04-01 to 2026-08-23 |
| Distinct teams | 16 |
| Format mix | 96 Bo3, 2 Bo5 |
| Overtime rate | 29 of 244 maps, or **0.1189** |
| Matches skipped as invalid or incomplete | 0 and 0 |
| Maps with null half-split columns | 2, excluded explicitly and never imputed |
| Matches with no parseable veto log | 2, so 96 of 98 carry a full 7-step log |

Map frequency is strongly non-uniform, which is itself a Stage-1 signal: Lotus
48, Split 43, Haven 34, Ascent 33, Breeze 17, Sunset 16, Summit 15, Pearl 14,
Fracture 10, Bind 9, Abyss 5. The pool rotates mid-corpus. Seventeen map-pool
eras are configured in `config.json` (§14.1), and every era-scoped query
resolves its pool from the as-of date.

#### 3.1.2 Season, region and stage columns

The `matches` table carries two trailing M44 columns. `season` is an
integer year derived per match: the single `20xx` token in `event_name`
(VCT names its season in the event title), falling back to the match
date's year, and finally null when neither is available. `region` is the
league region of the match's *event* (`emea`, `americas`, `pacific`,
`china` or `international`) for every scoped version (`world`,
`world2026`, `world_multi`, `tier2`), assigned from the scope's event list
at materialisation; the unscoped versions `v1` and `v2` carry the
configured constant `config.region` (`"emea"`). `labels.parquet` and
`splits.parquet` carry the same two columns as their own trailing
columns, attached by `match_id`, so downstream code can filter and group
by season and region without re-parsing event names. `matches` also
carries a trailing `series_stage` column (M47.1d): the
whitespace-normalised stage label parsed from the match header's
`.match-header-event-series` element (e.g. `Playoffs: Grand Final`), or
`null` when absent. Existing caches backfill it offline via
`python -m drivers.reparse_cache` (no network access); the scraped
upcoming-fixture records carry the same optional key.

### 3.2 Label distribution

On the development corpus:

| Category | Count | Share |
|---|---|---|
| `A-regulation` | 100 | 0.4098 |
| `A-OT` | 16 | 0.0656 |
| `B-OT` | 13 | 0.0533 |
| `B-regulation` | 115 | 0.4713 |

The two overtime categories hold **29 of 244 rows, or 11.9%** (10.3% on
the live corpus). This sparsity is the single most consequential property
of the dataset. It is why the OT-specific features are heavily shrunk
(section 5), why a hurdle model was scoped as a fallback (section 12.2),
and why class reweighting and SMOTE are *explicitly rejected* rather than
merely deferred: they improve accuracy metrics by distorting the base
rate, and calibration is the actual goal here.

Signed round margin is also materialised for a possible continuous formulation.
It is bimodal around plus and minus 2, with 33 maps at -2 and 31 at +2, those
being the overtime maps, and a mean absolute margin of **5.03 rounds**.

### 3.3 Veto structure

On the development corpus, the 672 recorded actions decompose as 380 bans,
196 picks and 96 deciders. The
Bo3 grammar is `ban ban pick pick ban ban decider`, giving 4 bans, 2 picks and 1
decider; Bo5 is `ban ban pick pick pick pick decider`. The counts reconcile
exactly: 94 Bo3 matches at 4 bans plus 2 Bo5 matches at 2 bans gives 380, and 94
at 2 picks plus 2 at 4 picks gives 196, with 96 deciders. Parsers fail loudly on
unrecognised phrasing rather than skipping an action, and are covered by
real-HTML fixture suites for Bo1, Bo3 and Bo5 formats and for phrasing variants.

Actor order is not always strict alternation. A Bo5 played as a playoff Grand
Final uses the upper-bracket advantage order `A A A B A B` plus the decider,
with team1 (`team_a`) as A; every other format and stage keeps strict
alternation (`A B A B A B` plus the decider). The corpus contains 11 Bo5 Grand
Finals and 11 Bo5 Lower Finals in `world2026` (and every Bo5 is one or the
other); all 11 Grand Finals act `A A A B A B` with team1 = A, while every
Lower Final alternates.

### 3.4 Score-parser hardening

Because a 13-11 and a 16-14 are *different training labels*, the score parser is
load-bearing rather than incidental. It validates on parse: the winner must reach
13, both teams reaching 12 implies overtime, and the margin in overtime must be
at least 2. The fixture suite covers a regulation blowout at 13-2, a close
regulation game at 13-11, single overtime at 15-13, and multi-overtime at 16-14
and 19-17.

One data fact discovered during the round-level feature work (section 5.3) is
worth recording, because a naive check hides it. The `team*_atk_rounds` and
`team*_def_rounds` columns are **regulation-only**. On the 29 overtime maps both
side counts sum to exactly 12 and the overtime rounds are attributed to no side.
The obvious reconciliation assertion `atk + def == score` passes on 218 of 242
maps purely by coincidence, because an overtime map's *losing* side often
finishes on exactly 12. The real assertion is case-split: `atk + def == score`
for regulation maps, `atk == def == 12` for overtime maps, plus the opposing-side
pairing check that `t1_atk + t2_def` and `t1_def + t2_atk` each partition the
regulation rounds. A scrape that mislabels sides then fails at derivation rather
than silently producing a plausible but wrong feature.

Invalid map data are rejected by default: on the live scrape path a data
typo or a vlr.gg layout change stops the refresh rather than being cached as
a partial match. Only the offline tier-2 backfill (M55b2, task 156) opts
into a tolerant mode that drops invalid map blocks from finished pages and
keeps the remainder, so that a page whose only valid datum is the series
score becomes a series-only result. The tolerance conditions and the
handling of drawn Bo2 pages are specified in §14.1.

### 3.5 Team identity resolution

Every match side gets a stable `team_identity_id` under the standing
three-player rule (M43b): a side's roster is its five distinct non-null
`player_id`s on that match's **first finished map**, and it continues an
identity when at least three of those ids overlap that identity's last
roster — regardless of team id, name, organisation or vlr.gg page. Zero
candidates founds a new identity (`<team_id>@<match_id>`); two or more
candidates continues the one seen most recently (the candidate whose
last appearance is latest, by match order), and a tie on recency makes
the side unresolved, as does an incomplete roster or both sides of one
match claiming the same identity. The resolver writes identities only
when every side resolves, and a checked-in overrides file lets a human
force a roster, a deliberate split or a deliberate merge, each with a
stated reason.

**Stand-ins.** A lone one-match stand-in (one player replacing another for
a single match) keeps four of the prior five and never splits an identity.
A split arises when a temporary substitution coincides with a roster change
of two or more players: the substituted side then retains two or fewer of
the prior five and founds a new identity, and every later regular match
overlaps both the original and the substituted side. The resolver cannot
tell a stand-in from a rebuild, so it resolves such cases by recency to a
split and logs the decision; a `continue` override re-links the split.
Worked example (the checked-in override): Team Liquid's 2026 Stage 2 opener
(match `712804`) differed from the last Stage 1 match by three players —
LohaN (`2881`) standing in for nAts (`457`) alongside permanent changes
Kicks (`11134`) for MiniBoo and trexx (`2168`) for wayne — so it retained
only kamo/purp0. The override points `("712804", 1)` at `("660388", 1)`,
the last Stage 1 match, and the regular Stage 2 roster from `712810`
(kamo/purp0/nAts retained) then continues the single identity
`474@644710`.

Every team-level feature is keyed on the identity, not the vlr.gg page id,
and a missing or stale identity table makes the feature loader fail rather
than mis-key. The resolver's outputs, exit codes, the post-refresh check
and the local remedy for an unresolved roster are in §14.1.

### 3.6 Pre-debut identity continuity

The three-player identity rule also runs **before** a team plays its
first match of the new season (M55a). The pre-debut resolver compares the
starters on each listed team's current vlr.gg roster page with every
identity's last complete roster, so a forecast made before a team's first
Kickoff match uses the same identity the resolver will assign afterwards.
A page whose starters continue an identity carries it over; a rebuilt page
is split into a fresh identity, which then receives the player-based
cold-start prior of §3.8. The live workflow enables these splits, while
manual runs default to carry-over only. Fetching is polite (robots check,
at least one second between requests, a 48-hour page cache and a fetch
cap). The decision codes, artifact, overrides file and flags are in §14.1.

### 3.7 Tier-2 results and rosters

The tier-2 scope (`config.event_scopes["tier2"]`, M55b) is the separate event
list for Challengers, Ascension and open qualifiers that feeds the
cold-start prior of §3.8. It has its own cache and its own materialised
output directory `data/tier2/`; its data never enters the `world`,
`world2026` or `v1` datasets, and CI never scrapes it. The scope holds
**73 verified events** from vlr.gg's `tier=61` listing (ids and slugs come
from the checked-in `tests/fixtures/tier2_events_tier61_p*.html` discovery
pages): every tier=61 event dated **2025-10-01 to 2026-12-22**,
excluding five third-party events (Project Blender 2026, Elevate Play:
Avalanche, THE POKAL 2026 and two Fortress (touch)Grassroots Esports
2026 events). Each event is tagged with one of the four league regions
(emea 29, pacific 22, americas 15, china 7).

The scrape is a manual, local and resumable job, polite to vlr.gg
(robots.txt checked up front and per URL, at least 1.5 s between requests,
a per-run fetch cap). Its tables are materialised locally and condensed
into a small committed artifact of four files: completed series with both
team ids, their map scores, first-map rosters, and a manifest with per-file
hashes and row counts that the reader validates on load. The runbook, exit
codes and file schemas are in §14.1.

Caveats for consumers: `tier2_matches` includes 160 series with no map
rows (31 are 0-0 withdrawn/unplayed placeholders; the other 129 are
forfeits and results without map detail, 49 of them China National
Tournament 2025 Split Alpha), so map-based ratings should use
`tier2_maps` and series-only rows should be treated with care. 36
series have map wins that do not add up to the series score (a
forfeited, stats-less or dropped-invalid map block), so do not
recompute the series score from `tier2_maps`. `best_of` is populated on
every row: the 28 Spain Rising Stage 1 Bo2 rows (15 drawn 1-1 and 13
decisive 2-0/0-2) carry `"Bo2"` from the "2 Maps" note (M55b2). The
parser follow-ups (M55b2, task 156) recovered the 80 completed
final-page results whose map blocks contained an unplayed placeholder
or invalid data (27 with at least one played map, 53 series-score-only;
two recovered rows are still dropped by the compact builder for a
missing team id) and the 15 drawn 1-1 Bo2s through the offline tolerant
backfill of §3.4; the 84 forfeit pages stay dropped, and the default
parser path stays strict. China roster coverage is partial (81.9% of
China sides with maps vs 100% elsewhere; the 41 missing sides are China
National Tournament 2026 Split Alpha, and the July 2026 China Pro
Qualifier has no maps or rosters).

### 3.8 Cold-start prior

The player-based cold-start prior (M55c1, task 143; live wiring M55c2,
task 144) gives a new or rebuilt league team a starting Elo instead of
the flat 1500. It is live for Kickoff 2027: rebuilt rosters are split
before their first match (§3.6), the live tail builds the priors, and the
export passes them to the Predictor. A prior is an optional input to the
Elo replay: with no priors every feature is bit-identical to the default
path.

**As-of rule.** A feature key gets a prior iff its first completed side
is dated on or after `2026-07-01`. The prior for key `k` is computed
as-of `t_k` (the date of `k`'s first completed side) using only data
dated strictly before `t_k`: flat league Elo `E_L(j, t)` and flat
tier-2 Elo `E_2(T, t)` (computed without priors, which avoids
recursion), league and tier-2 map dates, each player's last appearance,
and the tier-2 team's latest-match region before `t_k`. The region `R_k`
is the team's static league membership. Starters are the first-map
roster of `k`'s first world match (lineup information, not a result).

**Estimator and constants** (`DEFAULT_PARAMS`, pre-registered with the
M55c2 amendments):

- `μ_R(t)` = mean flat league Elo of the region's active keys, else
  `1500`. Each region's 120-day activity window ends at that region's
  last league map date `end_R` on or before the cutoff, and a key is
  active when it has a league map in `[end_R − 120 days, end_R]`
  (inclusive both sides). The task-143 pre-registered rule (window
  `[t − 120 days, t)`) is kept as `D4_PARAMS`. The amendment removes
  the off-season inflation of the anchor (for example +35 to +86 Elo
  at 2026-12-23) when a region has been idle for months.
- `Δ(t)` = mean of `μ_R(t) − E_L(c, t)` over qualifying 2025-Ascension
  cohort keys (page id in compact events 2534, 2519, 2535, 2648;
  first world side `< 2026-07-01`; not a debut key; `≥ 10` league maps
  before `t`). If fewer than 2 keys qualify, `Δ(t) = 0`.
- Anchor `T_R(t) = μ_R(t) − Δ(t)`.
- Tier-2 reference `M_r(t)` = mean `E_2` of the top 4 teams of region
  `r` with `≥ 15` tier-2 maps in `[t − 365 days, t)` (fewer when
  fewer qualify; undefined when none qualify).
- Starter value: last team is league key `L` → `x_i = E_L(L, t)`; last
  team is tier-2 team `T` of region `r` →
  `x_i = T_r(t) + 0.5 · (E_2(T, t) − M_r(t))` (or `T_r(t)` when
  `M_r(t)` is undefined or `T` is unrated); no appearance → unvalued.
  A team with no complete roster (or no pre-debut entry) gets the
  anchor (`n_v = 0`), not 1500.
- Team prior: `n_v` valued starters, `x̄` their mean,
  `w = n_v / (n_v + 5)`, and
  `prior = clip(T_R + w·(x̄ − T_R), T_R − 200, T_R + 200)`; with
  `n_v = 0`, `prior = T_R`.

**Evaluation.** The pre-registered non-inferiority test and its result
(adopt) are reported in §10.7; the backtest command and the full rule are
in §14.1.

**Live use.** The live tail computes priors for the corpus's in-corpus
debut keys and for fixture teams with no completed match, and the export
passes them to the Predictor. Training, the bootstrap replicates and the
promotion gate apply the same in-corpus priors, so the served model is
trained and gated under the feature regime it is served with. The per-map
and series metrics drivers that produce the held-out summary apply them
too (§6.12, §14.7); the research harnesses stay flat (§12.1). A prior
problem never fails a refresh, export, trainer, gate or metrics driver:
every consumer falls back to flat priors with a warning.

**Cold-side strength imputation (task 160).** The prior also shifts a cold
side's six other strength features along their league-wide relation to
Elo; the rule is defined in §5.4 and evaluated in §10.7.

**Residual early-season limitation.** The amendment does not change
the first days of a Kickoff: a region's last map is then a recent
Kickoff map, so the 120-day window reaches back only to about
mid-September and covers the Champions teams plus the Kickoff teams
that have already played. That smaller, stronger-skewed active set
pushes the anchor up until more teams have played; the original D4
anchor has the same behaviour at those dates. This hits fixture-cold
teams that have not played yet and later Kickoff debut in-corpus
priors; re-evaluate after Kickoff as the real test (a separately
pre-registered later amendment, such as the all-key region mean, is
possible). The committed tier-2 artifact is rebuilt only by the manual
runbook of §14.1 (CI never scrapes tier-2), so the tier-2 reference
ratings do not refresh between manual rebuilds; CI regenerates the live
priors on every run. The live model was retrained with the in-corpus
priors and the cold-side strength imputation (tasks 158 and 160), so its
coefficients already reflect both; further retrains happen automatically
on new results and pass through the promotion gate.

---

## 4. Evaluation protocol

The evaluation substrate was built **before any model**, because the split
protocol is a correctness requirement rather than a convention. Four
protocols are used: the chronological held-out split that scores every
served model (§4.1), and three research protocols on larger corpora
(§4.5). §4.6 fixes the inference conventions shared by all of them.

### 4.1 Splitting

- **Chronological two-way split.** The most recent 15% of *matches* are held out,
  with a floor of 20 training matches. Splitting on matches rather than maps
  prevents maps from the same series straddling the boundary.
- **Live realisation (`world`):** 427 train and 75 test matches, giving
  **1,071 train and 197 test maps**; the test matches are dated 2026-08-22
  to 2026-10-18. All live held-out numbers (§6.12, §7.3, §8.2) and the
  promotion gate use this split.
- **v1 realisation:** 83 train and 15 test matches, giving **209 train and 35
  test maps**.
- **Walk-forward CV inside the training window**, using expanding-window folds
  with 5 folds and a minimum block of 8 matches, for every hyperparameter choice.
- **Calibration data is collected out-of-fold**, not carved out as a third static
  slice. The temperature model of section 6.5 sees neither training nor
  final-evaluation data. On v1 its 165 calibration rows come from 65 of the 83
  training matches, with 18 warm-up matches excluded because the expanding
  window has no prior fold from which to predict them; those 18 match ids are
  recorded in the fitted temperature artifact. The live temperature is fitted
  on 897 out-of-fold rows.

### 4.2 Leakage contract

Every feature is computed through a strict as-of API in `utils/asof.py`. No row
dated at or after the match date can enter any feature, and this is enforced by a
test that proves it rather than by convention. Date parsing goes exclusively
through the cached `parse_date_column` and `parse_query_date` helpers, since a
direct `pd.to_datetime` on a materialised table both bypasses the cache and risks
the boundary.

**Standardisation is a second, separate leakage boundary.** The per-feature mean
and standard deviation used for z-scoring are fit *only* on the assembled
training design matrix and then applied to test rows. Fitting them on the full
data would leak the test distribution. A zero-variance training column
standardises to `0.0` rather than raising, which matters for `roster_decay_diff`
in section 5.5.

### 4.3 Scoring rules

All live in `utils/scoring.py` as pure functions with unit tests, including a
property test that RPS penalises adjacent-category misses less than distant ones.

- **RPS** over the ordered categories, the headline metric.
- **Multi-class log loss**, the strictly-proper reference.
- **Brier score**.
- **Marginal binary accuracy**, the collapsed "who won" check, for comparability
  with conventional predictors.
- **Per-category calibration**, including predicted versus observed overtime
  rate, that being the category most likely to be miscalibrated.

### 4.4 Reference floors

A model is only meaningful against a floor. Three are used throughout; the
values below are for the v1 test split.

| Floor | Per-map RPS | Per-map log loss |
|---|---|---|
| Uniform over 4 categories | 0.8321 | 1.3863 |
| Constant train base rate `[0.4115, 0.0718, 0.0526, 0.4641]` | 0.7403 | 0.9935 |
| Four-way baseline (shrunk win rates split by global OT rate) | 0.7317 | 0.9896 |

The middle row is the honest no-skill reference and is not produced by any
driver. It is computed directly from the labelled and split tables the pipeline
writes; section 14.4 gives the six-line derivation. The gap between that row and
the fitted model is the actual skill claim. On the live 197-map test split
the four-way baseline scores RPS 0.7428 and log loss 0.9317 (§6.12).

### 4.5 Research protocols

Three larger protocols serve model-form research. None of them changes the
served model by itself; an adoption is always a separate step (§4.6).

**Decisive multi-year cross-validation (CV).** The `world_multi` tables are
truncated to matches dated before `TUNE_END = 2026-01-01` (1,263 matches,
3,206 maps), so the 2026 season stays untouched. The 2023 season is
warm-up only. Weekly expanding windows begin at `2024-01-01`; each window
refits on every labelled map of matches dated strictly before its start,
with the refit cadence pinned at 7 days. This yields 56 non-empty windows
and a validation set **V = 2,376 maps / 932 matches** (1,104 maps in 2024
and 1,272 in 2025). Each window fits the live form (`m48_sep_wide`
features, ordinal logit and a walk-forward out-of-fold temperature) with
flat cold-start priors. The primary metric is the temperature arm's
four-way map log loss, averaged over V; RPS, binary log loss, the
pre-temperature ("ordinal") arm and the subsets `early_season`,
`rest_season`, `first_n`, `season_2024` and `season_2025` are secondary. A
provisional version (scoring 2025 only: 1,272 maps / 498 matches) was
superseded by this protocol before any selection was acted on.

**2026 season holdout (M45).** The `world_multi` tables are truncated
before 2027-01-01. The holdout H26 is every played 2026 map (1,588 maps /
622 matches), scored in three modes: walk-forward with weekly refits (33
windows, 2026-01-15 to 2026-10-15), frozen (one model trained on
everything before 2026) and within-season tail (one window from the
pre-registered 2026-08-19; 256 maps / 98 matches). The protocol was
pre-registered before any 2026 result existed. 2026 is therefore *spent*:
every later analysis on 2026 data is descriptive.

**Weekly region-split harness (M49).** On `world2026`, weekly as-of
windows begin at 2026-04-13 (22 windows, 1,080 evaluation maps / 424
matches) and report within-region, cross-region and international splits.
It served the 2026 scale-up decisions of §6.7-§6.11, which are therefore
selected on 2026 data.

### 4.6 Inference conventions and terms

- **Paired match-cluster bootstrap.** Every comparison resamples *matches*
  with replacement (all maps of a match move together), applies the same
  draw matrix to both arms, and reports Δ = candidate − reference with a
  95% percentile interval. Draws are 10 000 with seed 2026, plus a fixed
  offset per subset where subsets are reported. The standard error is
  derived from the interval, SE = (ci95_high − ci95_low) / (2 · 1.959964).
  Negative Δ in a loss means the candidate is better.
- **One-SE rule.** Within a pre-registered candidate family, the chosen
  configuration is the raw argmin only if it is not BASE and −Δ > SE;
  otherwise BASE is kept ("not supported by CV"). Ties within 1e-12
  resolve to BASE and then by a stated per-family order. The rule is
  deliberately lenient: it screens candidates for further testing and does
  not by itself establish superiority.
- **Superiority rules.** Holdout and shadow decisions require the
  bootstrap CI's upper bound below zero (strict superiority) together with
  agreement of a secondary metric.
- **Pre-registration and launch discipline.** Grids, metrics, rules, tie
  breaks and follow-up triggers are fixed in a task plan before the run.
  Runs launch on a committed head that the report records as `git_head`;
  checkpoints under `<report>.json.d/` carry input fingerprints, so an
  interrupted run resumes only on identical inputs. Any change made after
  launch is disclosed with the result.
- **SELECTABLE and DESCRIPTIVE targets.** A selectable target may decide
  an adoption under its rule. A descriptive target (any 2026 data after the
  M45 holdout, and any analysis chosen after seeing results) is reported
  but never selects. Post hoc analyses are labelled as such.
- **BASE.** The current live form under the protocol in question; every
  family's BASE reproduces the reference run bit-for-bit before candidates
  are scored.
- **Calibration slope b.** The slope of a no-intercept logistic
  recalibration of the binary map outcome on z = logit(p_A), where p_A is
  the predicted probability that side A wins the map, fitted on data
  doubled by side swap ((z, y) and (−z, 1 − y)). b > 1 means predictions
  are too flat (they should be stretched away from 0.5), b < 1 means
  over-sharp, b = 1 is calibrated.
- **Sharpness.** Mean |p_A − 0.5| of the predicted map-win probability.
- **ECE.** Expected calibration error; its binning is stated where used.

## 5. Feature layer

Fourteen features in the live model, all expressed as **A-minus-B opponent
differentials**, so that a single coefficient vector applies regardless of
which side is "A" in a given row. The first thirteen are the development
(v1) set, in the canonical order of `FEATURE_NAMES` in `models/_shared.py`;
the live `m48_sep_wide` form appends `region_strength_diff` (§6.8), and the
live order is recorded in `data/world/model_form.json`.

### 5.1 The fourteen features

| # | Feature | Estimator |
|---|---|---|
| 1 | `map_win_rate_diff` | Beta-posterior shrunk per-map win rate |
| 2 | `elo_differential` | sequential map-by-map Elo, `K = 32` |
| 3 | `ot_rate_diff` | heavily shrunk per-team overtime rate, `k = 1000` |
| 4 | `map_round_margin_variance` | historical per-map round-margin variance |
| 5 | `acs_form_diff` | recency-weighted rolling ACS, window 10, decay 0.9 |
| 6 | `rating_form_diff` | same window applied to player rating |
| 7 | `h2h_win_rate_centered` | shrunk head-to-head, `k = 20`, prior 0.5 |
| 8 | `event_stage` | which stage of the event the match sits in |
| 9 | `days_since_diff` | rest days since each side's last match (capped 30 days per side; 0 if either unseen) |
| 10 | `roster_decay_diff` | roster-change flag at Jaccard below 0.6, with a 14-day half-life decay |
| 11 | `attack_side_win_rate_diff` | two-level shrunk attack-side *round* win rate |
| 12 | `signed_margin_diff` | shrunk mean signed round margin |
| 13 | `first_blood_diff` | shrunk `FK / (FK + FD)` rate |
| 14 | `region_strength_diff` | hierarchical as-of region-strength offset difference, `theta[r1] - theta[r2]` (live only; 0 on same-region rows) |

### 5.2 Shrinkage, and how `k` was chosen

Every rate estimator is a partial-pooling Beta posterior of the form
`(wins + k*prior) / (games + k)`, exposing the full posterior as alpha, beta,
mean and variance rather than only a point estimate. Shrinkage strength is either
cross-validated by walk-forward CV or fixed as a named, justified constant, never
a magic number buried in a loop.

**Map win rate**, cross-validated over the grid `{1, 2, 5, 10, 20, 50, 100}` and
scored by binary log loss with a per-instance as-of cutoff:

| k | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| CV log loss | 0.9003 | 0.8523 | 0.8172 | 0.8050 | 0.7993 | 0.7963 | **0.7954** |

The curve is monotone to the grid edge. At 5 or 6 games per team-map cell, the
data supports almost no map-specific deviation from a team's overall rate. Note
that the feature vector ships the documented ad-hoc default of `k = 10.0` rather
than the grid-edge argmin. The curve is flat to within 0.01 log loss across 10 to
100, so this costs little, but it is a genuine divergence between the CV result
and the deployed constant and is named here rather than left implicit.

**Side-specific round win rates** use a genuine two-level hierarchy. The map-side
rate shrinks toward the team's overall same-side rate, whose strength is
cross-validated, and that in turn shrinks toward the league-wide pooled side
rate, whose strength is a fixed `prior_k = 50.0`. Scoring is *round*-level, using
binomial log loss weighted by rounds played rather than by map-side instances,
because round-level resolution is the entire point of the feature.

| Phase | CV curve | Chosen `k` |
|---|---|---|
| Attack | 0.7315 at k=1 falling to 0.6932 at k=1000, flat in the heavy-k asymptote | 1000.0 |
| Defence | 0.7331 at k=1 falling to 0.6950 at k=500, a genuine interior optimum that turns back up by k of 1000 or more | 500.0 |

**First blood** uses a cross-validated `k = 1000.0`, again the grid top edge, with
an overall-level `k = 50.0`.

Three constants are fixed and justified by scale rather than tuned. The overtime
shrinkage of `1000.0` is heavy because overtime is a genuinely rare event even
pooled. The head-to-head shrinkage of `20.0` is heavy because pairs meet rarely.
The side-rate inner prior of `50.0` is roughly 16% of the mean per-team-phase
sample of about 317 rounds, chosen so the prior holds under 30% of the posterior
weight at the v1 minimum of 121 rounds, and so that the genuine between-team
dispersion, with 16 team attack rates spanning 0.408 to 0.592, is not compressed
away.

### 5.3 The round-level substrate

A later phase added three features that read data the scraper *already collected
and no model ever read*. The motivation is visible directly in the fitted
coefficients: before these features the largest terms were `elo_differential`,
`acs_form_diff` and `rating_form_diff`, meaning the model was a *team-strength*
model, with `map_win_rate_diff` only seventh and `roster_decay_diff` exactly
zero. Side-split round rates and signed round margin replace a one-bit "who won
the map" summary with roughly 24 round-level observations per map, raising
**resolution** rather than sample size.

The substrate itself lives in `features/round_detail.py` as an explicitly shared
feature-support module rather than a sibling import, because it is the definition
two downstream features train against. A silent error there would corrupt both at
once and would be invisible in either one's own tests. Its derivation covers 484
team-map records, being 242 non-null maps times 2 seats, with a pooled attack
rate of 2583 of 5075 rounds, about 0.509, and defence 2492 of 5075, about 0.491.

Similarly, `first_blood_diff` rests on an asserted invariant. Across the 2,420
player rows there are **no nulls** in `first_kills` or `first_deaths`, and the sum
of first kills across both teams equals the sum of first deaths on **242 of 242**
maps.

### 5.4 Missing-value policy

Each estimator that can return `None` is converted to a neutral value
**per side, before** the A-minus-B subtraction, never as a partial difference
against the other side's real value. Form features become `0.0` when a side has
zero qualifying maps, `roster_decay` becomes `1.0` meaning no penalty, and
`map_round_margin_variance` becomes `0.0` when the sample is one map or fewer.
The three round-level estimators need no fallback at all, since each degrades
to exactly its non-`None` prior at zero history.

`days_since_diff` is `0.0` when **either** side has no strictly-prior match
(neutral, not a partial diff), and otherwise caps each side's gap at 30 days
before subtracting (`features.h2h_context.DAYS_SINCE_CAP_DAYS`). The cap keeps
off-season gaps (about 120 days, well outside the live training range: side-gap
p95 = 30, max = 86) from extrapolating and puts any two teams idle at least 30
days at `0.0`; it leaves 95% of in-season side gaps untouched. Pre-debut
predecessor dates are deliberately not used: at Kickoff any 2026 predecessor
date is at least 100 days old and would be capped to the same `0.0` as the
`None` rule.

**Cold-side strength imputation (task 160).** A cold side (a feature key
with no completed match strictly before the query date) receives the M55
cold-start prior in the Elo column, while its other strength statistics
take the neutral league-average value a 1500-rated team has. The live
model fills that gap: each of the six team-strength features
(`map_win_rate_diff`, `acs_form_diff`, `rating_form_diff`,
`attack_side_win_rate_diff`, `signed_margin_diff`, `first_blood_diff`) is
shifted by `s_j * delta`, where `delta = off_A - off_B` is the cold-side
prior offset difference (`prior - 1500` for a cold side, `0` otherwise)
and `s_j` is a label-free OLS slope of feature `j` on `elo_differential`
through the origin over the rows where both sides have a prior completed
match. The rule (`features/cold_impute.py`) is applied last in both the
batched and single-row builders (after the cached base vector and any
map-scope substitution), so live and train/serve use the same code. The
live slopes are frozen constants (`WORLD_SLOPES`, the `world` corpus fit
over 1268 played rows / 1159 both-history rows, Elo SD 73.05, not
refitted by daily retrains): per Elo `map_win_rate_diff` 0.0020424,
`acs_form_diff` 0.0901457, `rating_form_diff` 0.0007389,
`attack_side_win_rate_diff` 0.0004078, `signed_margin_diff` 0.0170642,
`first_blood_diff` 0.0002613. With flat priors (`initial_ratings` empty
or absent) every offset is zero and the rule is a no-op, so the flat-prior
research harnesses under `data/world_multi/` are unaffected.

**Research CV scope.** The local research CV reports under `data/world_multi/`
and `data/world2026/` were computed with the earlier `days_since_diff` rule and
are left byte-identical. Across `world_multi`'s 1885 labelled matches,
56 have exactly one side `None`, 220 have a side gap above 30 days, 122 have an
old `|diff|` above 30 (34 of them one-`None`), and 269 rows change under the
shipped rule (56 one-`None` plus 213 both-present cap-only). Both arms of every
research comparison used the same feature, so those comparisons stay internally
fair, but their absolute losses are not comparable to post-158 numbers. The
pre-registered 2027 shadow comparison is unaffected. The post-fix re-run of
every research family is reported in §10.6, and the model-scale / flatness
study in §11.

### 5.5 Fitted coefficients

**Live model.** Read from the committed `data/world/ordinal_logit_model.json`
(`model_version 64a4c48…`): standardised features, L2 λ = 1.0, 1,071
training maps, converged in 78 iterations at a final loss of 1.0334
(mean negative log-likelihood plus penalty).

| Rank | Feature | Coefficient | Direction |
|---|---|---|---|
| 1 | `first_blood_diff` | **+0.0500** | favours A |
| 2 | `acs_form_diff` | +0.0401 | favours A |
| 3 | `rating_form_diff` | +0.0388 | favours A |
| 4 | `attack_side_win_rate_diff` | +0.0226 | favours A |
| 5 | `signed_margin_diff` | +0.0225 | favours A |
| 6 | `elo_differential` | +0.0210 | favours A |
| 7 | `region_strength_diff` | +0.0155 | favours A |
| 8 | `map_win_rate_diff` | +0.0128 | favours A |
| 9 | `ot_rate_diff` | +0.0065 | favours A |
| 10 | `event_stage` | -0.0065 | favours B |
| 11 | `days_since_diff` | +0.0051 | favours A |
| 12 | `map_round_margin_variance` | +0.0046 | favours A |
| 13 | `h2h_win_rate_centered` | +0.0026 | favours A |
| 14 | `roster_decay_diff` | **0.0000** | favours neither |

Thresholds: `[-0.2427, -0.0450, +0.2095]`. The served temperature is
T = 0.6638 (`data/world/temperature_scaling_model.json`), which divides the
latent score, so served predictions are the fitted ordinal model sharpened
by a factor of about 1.51.

**Development model (v1).** Read from `data/v1/ordinal_logit_model.json` as
committed at `2b6d401` (§3.1.1): standardised features, L2 λ = 1.0, 209
training rows, converged in 94 iterations at a final loss of 1.0525.

| Rank | Feature | Coefficient | Direction |
|---|---|---|---|
| 1 | `first_blood_diff` | **+0.0606** | favours A |
| 2 | `event_stage` | -0.0561 | favours B |
| 3 | `days_since_diff` | +0.0472 | favours A |
| 4 | `attack_side_win_rate_diff` | **+0.0440** | favours A |
| 5 | `elo_differential` | +0.0333 | favours A |
| 6 | `acs_form_diff` | +0.0326 | favours A |
| 7 | `map_round_margin_variance` | -0.0308 | favours B |
| 8 | `rating_form_diff` | +0.0218 | favours A |
| 9 | `h2h_win_rate_centered` | +0.0198 | favours A |
| 10 | `map_win_rate_diff` | +0.0183 | favours A |
| 11 | `signed_margin_diff` | +0.0168 | favours A |
| 12 | `ot_rate_diff` | +0.0074 | favours A |
| 13 | `roster_decay_diff` | **0.0000** | favours neither |

Thresholds: `[-0.3642, -0.0673, +0.1479]`.

Three readings are worth stating plainly. First, the round-level features
earned their place at both scales: `first_blood_diff` is the **largest**
term in both fits, and `attack_side_win_rate_diff` and
`signed_margin_diff` rank fourth and fifth in the live model, ahead of
Elo. Second, the development model's large `event_stage` and
`days_since_diff` terms did not survive the move to the all-region
corpus; the live `days_since_diff` coefficient is small after the rest-gap
rule was corrected (§10.6). Third, `roster_decay_diff` is **exactly zero**
in both fits, because the roster-change flag has no variance within a
single season. It is named as dead rather than retained for completeness;
the multi-season churn features that would revive it were tested and not
selected (§10.5).

---

## 6. Stage 2, per-map outcome

### 6.1 Model

An ordinal logistic regression in the proportional-odds, shared-coefficient form:
one coefficient vector over the feature vector (13 features in v1, 14 in the
live model) plus three ordered thresholds, giving
cumulative logits `P(Y <= j) = sigmoid(theta_j + eta)`. It is fitted by
L2-regularised gradient descent with an Armijo line search, using a
sufficient-decrease parameter of 1e-4 and at most 50 step halvings, implemented
in-repo rather than pulled from a library, so that the same numerical spine is
shared by all five fitted model families: ordinal, multinomial, binary, and the
conditional-logit ban and pick models.

### 6.2 Held-out results on the development corpus, 35 maps

| Arm | RPS (lower is better) | Log loss (lower is better) | Marginal accuracy |
|---|---|---|---|
| Uniform | 0.8321 | 1.3863 | n/a |
| Constant train base rate | 0.7403 | 0.9935 | 0.514 |
| **Four-way baseline** | 0.7317 | 0.9896 | 0.514 |
| **Multinomial, 4-class** | 0.7211 | 0.9792 | 0.543 |
| **Ordinal plus temperature** | 0.7181 | 0.9771 | 0.543 |
| **Ordinal logit** | **0.7172** | **0.9763** | **0.543** |

The ordinal model improves RPS by 0.0145 over the baseline and by 0.0231 over a
constant base rate, a **3.1% relative** RPS reduction against the no-skill floor.
The multinomial arm, carrying 42 free parameters against the ordinal's 16, does
*worse* on both proper scores.

Regenerate with `python -m drivers.evaluate --model <arm>`. These are the
development (v1) results; the live model's held-out results are in §6.12.

### 6.3 Is the proportional-odds restriction justified?

The diagnostic refits per-cutpoint binary logits and compares information
criteria at the 209 v1 training rows.

| | Ordinal | Multinomial |
|---|---|---|
| Free parameters | 16 | 42 |
| Log-likelihood | -218.34 | -218.03 |
| AIC | **468.67** | 520.06 |
| BIC | **522.15** | 660.44 |

The multinomial buys **0.31 nats of log-likelihood for 26 extra parameters**.
Sign-instability count across cutpoints is **0 of 13**, and the verdict is
`holds`. Every feature's per-cutpoint coefficient keeps a consistent sign, with a
maximum absolute spread of 0.033 on `map_round_margin_variance`, so the
shared-coefficient restriction is not costing anything measurable.

Regenerate with `python -m drivers.diagnose_proportional_odds`.

### 6.4 The granularity gate

This is the project's designated go/no-go test, run on the development
corpus. Marginalise the ordinal model's
four categories back to a binary winner and compare against a logistic model
trained *directly* on the binary target.

| Arm | Binary log loss | Binary accuracy |
|---|---|---|
| Ordinal, marginalised | **0.6727** | 0.543 |
| Binary logit, trained directly | 0.6764 | 0.571 |

The accuracy gap is 0.0286 and the log-loss gap is -0.0036, giving the verdict
**`viable`**, against a rule that trips at an accuracy gap of 0.10 or a log-loss
gap of 0.05. The four-way ordinal model, once marginalised, is *better calibrated
on the binary target than the model trained for it*, and the accuracy gap is
exactly one map out of 35, which is the noise floor at this sample size.
**Four-way granularity is free.** This is the result the whole output
specification rested on.

Regenerate with `python -m drivers.ablate_granularity`.

**M50a scale gate.** Re-runs the M21 proportional-odds diagnostic and the M22
granularity ablation at scale on `world2026` (1,268 played maps; M22 uses the
22 M49 expanding weekly windows pooled) for the adopted `m48_sep_wide` feature
set and the 13-column v1 set, plus v1 reference parity blocks. The gate verdict
follows `m48_sep_wide`. Regenerate with
`python -m drivers.diagnose_scale_gate`; the report is written to
`data/world2026/scale_gate_report.json` (the driver refuses paths inside
`data/v1/`).

### 6.5 Temperature calibration

A one-parameter Platt-style rescaling of the latent score before the thresholds
are applied, fit on the out-of-fold calibration set of section 4.1 over a grid
from 0.05 to 20.0. Values below are read from
`data/v1/temperature_scaling_model.json` as committed at `2b6d401` (§3.1.1)
and from the calibration evaluation.

| | Value |
|---|---|
| Fitted temperature | **1.0501** |
| Calibration NLL at temperature 1 | 185.3167 |
| Calibration NLL at the fitted temperature | 185.3096 |
| Held-out change in RPS | +0.00091, slightly worse |
| Held-out change in log loss | +0.00073, slightly worse |
| Argmax-category agreement | **1.000** |
| Binary-side agreement | **1.000** |
| Decisions invariant | `true` |

The honest reading is that the raw ordinal model is already essentially
calibrated at this scale. A temperature of about 1.05 buys 0.007 nats on the
calibration set and costs about 0.001 on the held-out set, which is nothing in
either direction. It ships as the production layer anyway, for two reasons: the
*mechanism* is what matters for scale-up, and it is decision-invariant, never
changing which category or which side the model picks. It also carries a
staleness guard, storing a provenance copy of the base model's thresholds and
refusing to pair with a retrained base model whose thresholds differ.

At the all-region scale the same procedure gives a temperature well below
1 (live T = 0.6638, fitted on 897 out-of-fold rows; calibration NLL 930.35
at T = 1 against 929.60 at the fitted value), so there the layer
materially sharpens the ordinal model. Section 11 examines whether it
sharpens enough.

### 6.6 Cross-region model path

A Champions map between teams from different leagues needs a model fitted
on all regions. The scale-up (M47.1b) therefore began on `world2026` with a
small set of additive changes that keep the 13-feature v1 vector working.
None of them alters a v1 artifact or the default code path.

- **International stage value.** `event_stage` still parses `Stage N`
  first, so every v1/v2 name is unchanged. Masters and Champions names
  (later also the 2023 `LOCK//IN` name) take the neutral value 1.5, the
  midpoint of the 1/2 league grid, so they make no listing-asymmetry
  claim; Kickoff names later received the earliest-stage value 1 (§12.1).
  Any other name raises.
- **As-of region offset.** A ridge Bradley-Terry region offset, in Elo
  points, is fitted from cross-region maps dated strictly before the row
  date and shrunk toward 0 with a Gaussian prior SD of 50. Team league
  regions are static franchise metadata. The offset difference is **added
  into the existing `elo_differential` column**, so it rides the
  already-learned Elo coefficient; single-region tables are unchanged bit
  for bit.
- **Missing first-blood data.** First-blood features skip, and count, maps
  with null first-kill data or non-conserving kill totals instead of
  raising; `world2026` has 27 null maps and one non-conserving map.
- **Veto models on multi-region scopes (M47.1c).** Each match's team tags
  are derived from its own veto and match rows, replacing the closed
  16-entry EMEA tag table, and the teacher-forced replay uses the observed
  veto pool, because regional pool switch dates leave **55 of 498**
  `world2026` veto matches off the date-keyed era pool (prediction-time era
  pools are unchanged; all 34 Champions matches agree with the era pool).

The first cross-region evaluation held out Champions 2026 (cutoff
2026-09-24) with Masters London as a validation window; the systematic
comparison is the region-split harness of §6.7. Function names, flags, the
fit-before-a-date split and the evaluation command are in §14.3, and the
per-day fitting recipe in §14.5c.

### 6.7 Region-split evaluation harness

The harness of §4.5 (M49) scores named model configurations in an
expanding weekly as-of evaluation across 2026 on `world2026` and reports
their effect by split, with paired match-level bootstrap deltas against the
SD-50 baseline.

*Design.* Windows of `refit_days` start from 2026-04-13. Each window fits
the production map recipe (unweighted ordinal logit plus the walk-forward
out-of-fold temperature) on every labelled map of matches dated strictly
before the window start, and both the `ordinal` and `temperature` arms are
reported. Features are as of each row's own date, so each configuration
builds one feature matrix reused by every window and fold. Known-veto
series use the observed picks then the decider; this reduced series form
is deliberately optimistic, because the real maps are known. Splits are all
rows, within-region (league events), cross-region, international,
international same-region, and each international event's all and
cross-region rows. The first run compared a 7-point grid of region-offset
prior SDs, `{0, 12.5, 25, 50, 100, 200, 400}`, at λ = 1.0, plus six
diagnostic SD × λ configurations (command in §14.3).

*Result.* Over 22 windows, 1,080 evaluation maps / 424 matches (within
929 / 366, cross 119 / 46, international 151 / 58, international same 32 /
12; London 65 / 24, Champions 86 / 34) and 412 known-veto series, the
pre-registered rule **kept `REGION_OFFSET_PRIOR_SD = 50.0`**. The best
observed SD was 200 (cross-region log loss 0.923937 against 0.926640 at SD
50), but its cross-region bootstrap CI crossed 0 (`ci95_high` +0.000262)
and its London cross-region point delta was positive (+0.001149). The
offset itself helps: `sd50 - sd0` on cross-region map log loss is
−0.003868 [−0.007326, −0.000614], and on map RPS −0.004975 [−0.009607,
−0.000611]. The λ diagnostic (`l2_lambda` 0.3 and 0.1) was reported only:
every cross-region Δ against `sd50` was positive (+0.0034 to +0.0155), so
λ stayed 1.0. No Kickoff event is in the corpus, and once a setting is
selected on 2026 no untouched 2026 holdout remains; 2027 events are the
true out-of-sample test.

### 6.8 Region-strength prior and rating-graph connectivity

M48 replaced the folded offset with a separate, hierarchical, as-of
region-strength feature, the step that produced the live model form.

- **Estimator.** A ridge Bradley-Terry fit on the cross-region map table
  (maps dated strictly before the cutoff, conditioned on the as-of Elo
  differential) with an all-time region offset `a_r ~ N(0, tau_all^2)`
  plus a region-season deviation `b_{r,y} ~ N(0, tau_season^2)`; the
  query-season offset is `theta_r = a_r + b_{r,y*}`, with `b = 0` when the
  query season has no cross maps yet. Season is the calendar year.
- **Selection effect (named assumption).** Cross-region pairs exist only
  between teams qualified for international events, so `theta` estimates
  the gap between *qualified* teams. The new column's coefficient is
  learned, so a mis-scaled `theta` is rescaled by data; no extra
  conservative multiplier is applied. Applying `theta` to a non-qualified
  team would be an extrapolation, which cannot arise in this corpus
  because league maps are same-region and `theta` cancels.
- **Connectivity gate (M47.5).** Region-graph nodes are league regions and
  edges are region pairs with at least one cross map before the cutoff;
  regions outside the main component are gated to `theta = 0`. Over 38
  cutoffs the graph is connected from 2026-03-02 onward (54 cross maps at
  2026-04-13; 100 maps / 39 matches at 2026-09-24).
- **Arms.** The new column `region_strength_diff` (`theta[r1] - theta[r2]`)
  is appended after the 13 default columns, optionally with a
  cross-region Elo column. Four arms were compared against baseline
  `sd50`: `m48_sep` (raw Elo plus the new column, tau 40/30), `m48_both`
  (folded SD 50 plus the column), `m48_sep_wide` (raw Elo plus the column,
  tau 160/120) and `m48_sep_x` (adds cross Elo).
- **Adoption rule (pre-registered).** R1 cross-region bootstrap log-loss
  CI high < 0; R2 cross RPS Δ <= 0; R3 international log-loss Δ <= 0; R4
  within-region log-loss Δ <= +0.001; R5 every international event's cross
  log-loss Δ <= +0.002; R6 cross ECE <= baseline. The adopted arm is the
  passing candidate with the lowest cross log loss.
- **Result.** **`m48_sep_wide` was adopted**: cross log loss 0.9207
  against 0.926640 at `sd50`, bootstrap Δ CI [−0.0109, −0.0013], event
  cross deltas London −0.0004 and Champions −0.0094, within-region Δ
  +0.000082, cross ECE 0.1129 against 0.1325. `m48_sep` and `m48_both`
  had lower cross log loss (0.9130 and 0.9105) but failed R5 on London
  (+0.0027, +0.0023); `m48_sep_x` failed R1 (CI high +0.0019) and R5
  (+0.0050). The China side's cross-region residual gap stayed negative
  (−0.231 at `sd50`, −0.211 adopted), and the cross-region calibration
  slope moved only from 3.337 to 3.226 (task 112 report).

### 6.9 Opponent-adjusted inputs

M48b asked whether replacing raw outcome-based strength inputs with as-of
expectation residuals helps on top of `m48_sep_wide`.

- **Residuals.** For each finished past map the expected side-A win
  probability `E_j` comes from as-of Elo plus region strength. The win
  residual is `won_A - E_j`; the margin residual is `m_j - gamma_j *
  logit(E_j)`, with `gamma_j` the league as-of through-origin slope over
  strictly earlier maps. Residual sums are shrunk like the raw estimators
  (`map_win_rate_resid_diff` k = 10; `signed_margin_resid_diff` k = 5,
  overall 10), and `resid_form_diff` is a recency-weighted mean of the last
  10 win residuals.
- **Arms and rule.** `m48b_resid` replaces raw `map_win_rate_diff` and
  `signed_margin_diff` in place, `m48b_resid_form` appends
  `resid_form_diff`, and `m48b_resid_both` keeps the raw columns and
  appends both residual columns. The pre-registered rule reuses R1-R6
  against `m48_sep_wide` with a dedicated bootstrap block (R5 skips events
  without baseline cross rows).
- **Result.** Parity with §6.7-§6.8 held to six decimals (`m48_sep_wide`
  cross 0.920688, within 1.033417, international 0.906314, cross ECE
  0.112853). **No M48b arm passed** (`adopted = None`,
  `no_candidate_passed`): all three failed R1, R2, R3, R5 on London and R6,
  and passed only R4. The closest, `m48b_resid`, had cross log loss
  0.921844 (+0.001156 against baseline, CI [−0.000860, +0.004031]). The
  China and Americas residual gaps did not close (China −0.211 to
  −0.214/−0.222/−0.220), and the cross-region slope stayed compressed
  (3.226 to 3.395/3.641/3.545). `acs_form_diff`, `rating_form_diff`,
  `attack_side_win_rate_diff` and `first_blood_diff` stayed raw, since
  residualising them needs per-statistic expected-value models (task 113
  report).

### 6.10 Cross-region scale correction

M48c targeted the compressed cross-region scale of `m48_sep_wide`: its
cross-region calibration slope was 3.226 (predictions compressed toward
50%) while the within-region slope was 0.575 (over-confident). On
cross-region maps the China side was predicted 0.442 and won 0.231 (39
maps); the Americas side was predicted 0.527 and won 0.653 (75 maps).

- **Arms.** `m48c_xtemp` fits a separate shrunk out-of-fold cross-region
  temperature `T_c = T_w * exp(delta)` by MAP with a pre-registered
  `N(0, 0.5^2)` prior on `delta`, leaving same-region predictions
  bit-identical. `m48c_rsw` applies a weaker L2 weight (0.1) on
  `region_strength_diff` only; `m48c_rsw_xtemp` combines both; `m48c_lam03`
  uses global λ 0.3.
- **Rule.** R1-R6 of §6.8 with a dedicated bootstrap block.
- **Result.** **No M48c arm passed** (`adopted = None`), so the adopted
  form stayed `m48_sep_wide`. `m48c_xtemp` failed only R1
  (cross log loss 0.913815, Δ −0.006872, CI [−0.021019, +0.008754]),
  while improving the cross slope from 3.226 to 1.866 and cross ECE from
  0.1129 to 0.0902 with within-region loss unchanged. `m48c_rsw` (cross
  0.906270, slope 1.700) and `m48c_rsw_xtemp` (0.903508, slope 1.050)
  failed R1 (CI high +0.004269, +0.020681) and R5 on London (+0.011629,
  +0.013543); `m48c_lam03` failed R1-R5 (cross 0.925541, +0.004854). The
  cross-region compression is therefore real but, on 119 cross-region maps
  and with London as a binding guard, no correction cleared the
  pre-registered bar (task 115 report).

### 6.11 Full retrain and scope ablation

M50b confirmed the model form and asked which training scope helps. Four
arms were scored in the rolling evaluation: `temperature` (the adopted
ordinal logit with one out-of-fold T), `ordinal` (without T),
`multinomial`, and `binary` (a direct logit on `y <= 1`).

- **Part A (`world2026`, 22 windows, 1,080 maps / 424 matches).**
  Temperature arm: log loss 1.0156, RPS 0.7372, binary log loss 0.6880,
  ECE 0.0264, slope 0.7572; within 1.0334, cross 0.9207 (ECE 0.1129, slope
  3.2260), international 0.9063. Dropping T gave log loss 1.0149 (Δ
  −0.0007, CI [−0.0049, +0.0035]); the multinomial gave 1.0151 (Δ
  −0.0005, CI [−0.0055, +0.0044]) and was worse on cross-region (+0.0186);
  the direct binary logit gave binary log loss 0.6869 (Δ −0.0001 against
  the marginalised ordinal). **No pre-registered flag fired.**
- **Part B (scope ablation on a common EMEA held-out set: 194 maps / 78
  matches / 76 known-veto series, from 2026-04-27).** Temperature-arm map
  log loss was 1.1020 (v1 scope), 1.0756 (v2) and 1.0673 (`world2026`);
  RPS 0.7473, 0.7362, 0.7159; series log loss 1.4127, 1.3945, 1.3619.
  `world2026_minus_v1` **helps** (Δ −0.0347, CI [−0.0659, −0.0061]);
  `v2_minus_v1` (Δ −0.0264, CI [−0.0561, +0.0030]) and
  `world2026_minus_v2` (Δ −0.0082, CI [−0.0285, +0.0131]) were
  inconclusive. All-region training therefore does not hurt, and on this
  low-power set helps, EMEA predictions.
- **Full-fit record.** `m48_sep_wide` fitted on all 1,268 maps converged
  (91 iterations, T* 0.528545). That report's exact-zero `days_since_diff`
  and `roster_decay_diff` coefficients came from a pandas-3
  `datetime64[us]` unit bug in the batched feature builders, fixed later
  (task 123; CI on Python 3.10 / pandas 2 was never affected).
- **Final form.** `m48_sep_wide`: an ordinal logit at λ 1.0 with uniform
  penalty, one out-of-fold temperature refitted at every retrain, no cross
  temperature, 14 features; the model form was not changed.

### 6.12 The live model

The served map model is the `m48_sep_wide` form of §6.8-§6.11, trained on
the live `world` train split (1,071 maps) with the in-corpus cold-start
priors (15 keys) and the cold-side strength imputation; its coefficients
are in §5.5 and its temperature is T = 0.6638. The scheduled workflow
retrains it daily when new completed matches exist (§14.7-§14.8), and a
candidate is promoted only if, on the 197-map test split, neither its
paired per-map log loss nor its RPS difference against the served model
exceeds `max(floor, 2·SE)` (floors 0.01 and 0.005). The promotion of the
current model (local `data/world/promotion_report.json`) passed unforced:
log loss 0.924784 against 0.925353, paired Δ −0.000569 (SE 0.000561);
RPS paired Δ −0.000806 (SE 0.000737).

**Held-out results** (`data/world/metrics_summary.json`, `model_version
64a4c48…`; 197 test maps from 75 matches):

| Arm | RPS | Log loss | Marginal accuracy |
|---|---|---|---|
| Four-way baseline (shrunk win rates) | 0.7428 | 0.9317 | 0.543 |
| **`m48_sep_wide` plus temperature** | **0.7318** | **0.9248** | **0.604** |
| Difference, model minus baseline | −0.0110 | −0.0069 | +0.061 |

The accuracy difference is 12 of 197 maps. The summary carries no paired
interval for the baseline comparison, so these differences are reported
as point estimates. Live veto and series results are in §7.3 and §8.2;
the live model's calibration is analysed in §11.

**Scoring regime.** The summary scores the served coefficients with the
in-corpus cold-start priors that serving and the promotion gate apply
(§3.8), so the table reproduces the gate's figure for the live model
(log loss 0.924784, RPS 0.731791). Scoring the same coefficients with
flat priors raises log loss by 0.000125 and RPS by 0.000164 (0.924909
and 0.731955). Every row differs between the two regimes, because the
priors shift the Elo path of every team.

---

## 7. Stage 1, veto prediction

### 7.1 Models

- **Greedy simulator.** Ban the remaining map with the lowest shrunk win rate,
  pick the highest. Deterministic, untrained, and deliberately the hard-argmax
  limit of the conditional logit, which makes the later comparison principled
  rather than arbitrary.
- **Conditional logit.** A feature-based scoring function over the remaining maps
  with softmax normalisation across the *shrinking* candidate set, trained by
  cross-entropy against observed actions. Maps are scored by features, never by
  identity. Bans and picks get independent coefficient vectors, and the forced
  decider is excluded from the likelihood because it is not a choice.
- **Ancestral sampler.** Samples full sequences forward through the per-step
  distributions, each carrying its own sequence probability.

### 7.2 Fitted coefficients

Development models, read from `data/v1/conditional_logit_ban_model.json` and
`data/v1/conditional_logit_pick_model.json` as committed at `2b6d401`
(§3.1.1). The live ban and pick models (`data/world/`) are trained on all
regions with `--multi-region` (§6.6).

| Feature | Ban coefficient (n=320) | Pick coefficient (n=166) |
|---|---|---|
| `acting_map_specialization` | **-0.1035**, less bannable | **+0.1671**, more pickable |
| `map_round_margin_variance` | -0.0485 | -0.0199 |
| `opponent_map_win_rate` | +0.0232, more bannable | -0.0327 |
| `acting_map_win_rate` | -0.0220 | +0.0355 |
| `map_ot_rate` | +0.0008 | -0.0004 |

The models recover the expected behaviour without being told it. Specialisation
is by a wide margin the dominant term in both, with **opposite signs**: teams
protect the maps they specialise on and pick them when given the chance. The sign
on `opponent_map_win_rate` in the ban model is the adversarial term, since a map
the *opponent* is strong on is more bannable.

### 7.3 Held-out step-level results

Scored per veto step against a "most frequently played map" frequency baseline.

**Live models** (`data/world/metrics_summary.json`; the 75 held-out
matches of §4.1):

| Steps | Arm | Cross-entropy | Top-1 | Top-3 |
|---|---|---|---|---|
| Ban, 282 steps | Frequency baseline | 1.5383 | 0.277 | 0.730 |
| | **Conditional logit** | **1.3254** | **0.411** | **0.862** |
| Pick, 168 steps | Frequency baseline | 1.5771 | 0.280 | 0.756 |
| | **Conditional logit** | **1.3290** | **0.411** | **0.845** |

At scale the learned pick model beats the baseline on every metric,
including top-1 accuracy, which it did not on the development corpus
below.

**Development models** (v1), over the 15 held-out matches, giving 90 steps.

**Ban steps**, 60 steps:

| Arm | Cross-entropy | Top-1 | Top-3 |
|---|---|---|---|
| Frequency baseline | 1.6871 | 0.133 | 0.683 |
| Greedy | 1.3670 | 0.350 | 0.783 |
| **Conditional logit** | **1.3407** | **0.417** | 0.783 |

**Pick steps**, 30 steps:

| Arm | Cross-entropy | Top-1 | Top-3 |
|---|---|---|---|
| Frequency baseline | 2.6314 | 0.400 | 0.667 |
| Greedy | 1.4829 | 0.333 | **0.800** |
| **Conditional logit** | **1.4428** | 0.367 | 0.733 |

Across all 90 steps, greedy against the baseline gives a mean cross-entropy of
1.4056 versus 2.0019, a change of **-0.596**, with top-1 accuracy of 0.344
versus 0.222, a gain of **+0.122**, and top-3 of 0.789 versus 0.678, a gain of
**+0.111**.

Two candid observations. First, the learned ban model is a clear win over both
the frequency baseline, by 0.35 nats and 28 percentage points of top-1 accuracy,
and over the greedy rule. Second, **the pick model beats the baseline on
cross-entropy but not on top-1 accuracy**, at 0.367 against 0.400. It is better
*distributed* but not better at naming the single most likely pick, on 30
held-out steps where one step is worth 3.3 percentage points. Picks are the
harder half: there are only 196 in the whole corpus and 166 in training.

Difficulty falls monotonically with step index, as it must, because the candidate
set shrinks. The conditional logit's cross-entropy by step runs 1.88 at step 0
with 7 candidates, then 1.78, down to 0.63 at step 5 with 2 candidates, and top-3
accuracy reaches 1.0 by step 4.

Regenerate with `python -m drivers.evaluate_veto`,
`python -m drivers.evaluate_conditional_logit_ban` and
`python -m drivers.evaluate_conditional_logit_pick`.

---

## 8. Stage 3, series aggregation

### 8.1 Exact enumeration

`utils/series_paths.py` computes scoreline probabilities from ordered per-map
binary win probabilities by recursion over `(a_wins, b_wins, map_index)`, so Bo3,
Bo5 and Bo7 share one implementation. The four-way per-map detail is *retained
for reporting* but collapsed to a binary, combining regulation and overtime per
side, before entering the recursion. The ordinal detail informs the display, not
the aggregation.

### 8.2 The headline two-arm comparison

The decisive question the two-stage architecture has to answer is whether the
veto-aware pipeline beats a flat classifier that predicts the scoreline directly
and ignores maps entirely.

**Live model** (`data/world/metrics_summary.json`; 66 held-out Bo3 series
from the 75 test matches, 10 ancestral samples, seed 2026):

| Arm | RPS | Log loss | Match-win accuracy |
|---|---|---|---|
| **Flat scoreline baseline** | 0.6645 | 1.3783 | 0.530 |
| **Veto-marginalised two-stage** | **0.6373** | **1.3478** | **0.667** |
| Difference, two-stage minus flat | **-0.0272** | **-0.0304** | **+0.136** |

The match-accuracy difference is 9 of 66 series, and the summary's
standard error of the two-stage match accuracy is 0.058. No paired
interval is computed for the comparison, so it remains directional
(§12.1).

**Development model** (v1), over 15 held-out Bo3 series at 10 ancestral
samples, seed 2026:

| Arm | RPS | Log loss | Match-win accuracy |
|---|---|---|---|
| Constant train base rate | 0.6982 | 1.3639 | n/a |
| **Flat scoreline baseline** | 0.6900 | 1.3660 | 0.467 |
| **Veto-marginalised two-stage** | **0.6704** | **1.3429** | **0.600** |
| Difference, two-stage minus flat | **-0.0196** | **-0.0231** | **+0.1333** |

The two-stage pipeline wins on all three metrics at both scales. Section
12.1 states how much weight that can carry.

Regenerate with `python -m drivers.evaluate_series`. On the live model
the driver applies the in-corpus cold-start priors by default
(`--no-cold-start-prior` scores flat; §14.7).

### 8.3 Stage isolation: what does Stage-1 error cost?

Evaluate Stage 2 on the *actually played* maps versus the maps the sampler
*predicted*, over the 35 v1 test maps.

| Evaluated on | RPS | Log loss | Accuracy |
|---|---|---|---|
| Actual played maps | 0.7238 | 0.9815 | 0.543 |
| Predicted maps | 0.7224 | 0.9808 | 0.571 |
| **Gap** | **-0.0014** | **-0.0007** | **+0.029** |

The compounding cost of Stage-1 error is **approximately zero, and marginally
negative**. That is not a triumph; it is a diagnosis. Getting the veto wrong
costs nothing precisely *because* the Stage-2 model barely distinguishes maps.
`map_win_rate_diff` is only the tenth-largest coefficient, so swapping one map
for another moves the prediction very little. The veto machinery is
better-motivated than the current Stage-2 model can exploit, and the round-level
features of section 5.3 were the first attempt to close that gap.

Regenerate with `python -m drivers.evaluate_stage_isolation`.

### 8.4 Compounding diagnostics

Two cheap checks on the assumptions Stage 3 rests on.

**Sweep-rate calibration.** A 2-0 probability is a product of two same-direction
terms, so it exposes Stage-2 overconfidence first. Over the 15 v1 Bo3 series:

| | Predicted | Observed | Gap |
|---|---|---|---|
| A sweeps, 2-0 | 0.2122 | 0.2667 | -0.0545 |
| B sweeps, 0-2 | 0.2920 | 0.4000 | -0.1080 |
| Either sweep | 0.5041 | 0.6667 | **-0.1625** |

The model is **under**-confident about sweeps, not over-confident, which is the
opposite of the failure mode this diagnostic was built to catch. Real series are
more decisive than a model of this sharpness can express (sections 11
and 12.1).

**Does map 1's outcome predict map 2's beyond features?** A permutation test with
10,000 permutations at seed 2026, over 15 eligible matches, gives an observed
difference of 0.335 at `p = 0.279`. There is no evidence of residual momentum, so
the conditional-independence assumption underlying the recursion survives. On 15
matches the test has very little power, though, and the point estimate is not
small.

Regenerate with `python -m drivers.evaluate_compounding_diagnostics`.

---

## 9. Uncertainty and calibration

### 9.1 Uncertainty decomposition

The project reports three *kinds* of uncertainty separately and never collapses
them into one error bar, because they resolve at different times and respond to
different interventions. The measured spreads below are from the development
corpus; the live model ships the epistemic bands described after the table.

| Component | What it is | Measured spread | Shrinks with |
|---|---|---|---|
| **Aleatoric** | irreducible match variance | mean top-category probability **0.487**, with binary `P(A)` spanning only 0.410 to 0.520 | sharper features only |
| **Epistemic** | parameter uncertainty, from a block bootstrap | mean per-category 90% band width **0.0814**, median 0.0678, p75 0.0937, max 0.2102, over 35 test maps | more data |
| **Structural** | spread across veto sequences | mean per-series band width **0.0074**, median 0.0076, range 0.0031 to 0.0107, over 15 test series | resolves the moment the veto happens |

The epistemic figures come from a run at 12 map replicates, all 12 of which
converged, at seed 2026 and a confidence level of 0.90, with the veto random
number generator *held fixed and identically reconstructed per replicate* so that
the epistemic component is isolated from the structural one. The structural
figures are the deliberate mirror image: the models are held fixed with no
bootstrapping, and one generator is consumed sequentially so the veto draw varies
naturally, at 30 samples. Both bands are **marginal, independent per-category
percentile bands, not joint simplex credible regions**, a caveat written into the
generated reports themselves. Series-level epistemic bands at the same
configuration have a mean per-category width of 0.0859, median 0.0840 and maximum
0.1948 over the 15 Bo3 series.

Reproduce with `python -m drivers.evaluate_bootstrap_intervals
--n-bootstrap-map 12` and `python -m drivers.evaluate_veto_conditional_variance
--n-samples 30`. Both drivers accept smaller replicate and sample counts, which
run far faster but do not reproduce the widths above.

**World model (model-form) intervals.** The live world model ships per-map
epistemic bands from the persisted `data/world/model_form_bootstrap_replicates.json`
(K=12 match-block-bootstrap refits at seed 2026, one shared base temperature per
replicate from `temperature_scaling_model.json`; the headline probability is the
temperature-scaled model fitted on all training matches). `drivers.predict`
auto-loads the file when present (absent logs INFO and gives no bands; a stale
base fingerprint logs a WARNING naming `train_bootstrap_replicates.py` and
suppresses bands without raising). `python -m
drivers.train_bootstrap_replicates --version world` produces or refreshes it;
CI runs that step only on the promoted daily branch with `--only-if-present`
(the tracked file's existence is the opt-in switch). Coverage is measured with
`python -m drivers.evaluate_bootstrap_intervals --version world --output-dir data
--n-sim <S>` (default 50, simulation seed 135); the driver writes
`bootstrap_intervals_report.json` with the C1 simulation-coverage, C2
real-held-out point-in-band and C3 finite-replicate gates and an overall
`passed` flag. The coverage numbers stay out of `metrics_summary.json` and the
site artifact (`ci_level` remains 0.90).

The decomposition is the most consequential finding in the project. Epistemic
spread, at roughly 0.04 either side at 90%, is real but second-order. Structural
spread, at roughly 0.004, is an order of magnitude smaller still. The dominant
term is **aleatoric**, and more data cannot touch it. Only sharper features can.
That conclusion is what motivated the round-level feature work and what frames
any multi-year expansion (section 12.1) as a *precision* project rather than an
*accuracy* project. The research programme of §10 bore this out: no
multi-season feature family improved the cross-validated loss by more than
about 0.0002 nats, and §11 shows that the live model's compressed
probabilities are typical of its form rather than an artefact of a
particular slate.

### 9.2 Map arm, expected calibration error

Reliability on the development corpus is assessed **per outcome category**
rather than on one collapsed binary probability, for both the map and the
series arm, using 5 equal-count bins of 7 maps each. This per-category
analysis has not been repeated for the live model; the live model's binary
calibration is analysed in §11.

| Category | ECE |
|---|---|
| `A-regulation` | 0.1274 |
| `A-OT` | 0.0714 |
| `B-OT` | 0.0677 |
| `B-regulation` | **0.2374** |

### 9.3 Mean-probability calibration

| Category | Predicted mean | Observed frequency | Gap |
|---|---|---|---|
| `A-regulation` | 0.3879 | 0.4000 | 0.0121 |
| `A-OT` | 0.0721 | 0.0286 | 0.0435 |
| `B-OT` | 0.0535 | 0.0571 | 0.0036 |
| `B-regulation` | 0.4865 | 0.5143 | 0.0278 |
| **Overtime rate, aggregate** | **0.1256** | **0.0857** | **0.0399** |

In aggregate the model is well calibrated. Every marginal gap is under 4.4
percentage points, and the overtime rate is over-predicted by 4 points, at 12.6%
against 8.6% observed on the test split, versus an 11.9% corpus base rate. The
test split simply had fewer overtime maps than usual, at 3 of 35.

The binned picture is worse, and the two must not be conflated. A `B-regulation`
ECE of 0.237 is the project's known open calibration issue. Its diagnosis is
recorded honestly as **non-robust rather than substantive**: at 35 maps and 7 per
bin, one map flipping moves a bin by 0.14, so the statistic is dominated by
sampling noise. It is carried forward as an explicit open item to re-check at
larger scale, not declared fixed.

### 9.4 Series arm, Bo3, 3 bins of 5

| Scoreline | ECE |
|---|---|
| 2-0 | 0.1745 |
| 2-1 | 0.0945 |
| 1-2 | 0.1561 |
| 0-2 | 0.1464 |

At five series per bin these are reported for completeness, not for inference.

Regenerate with `python -m drivers.evaluate_reliability_diagrams`.

---

## 10. Research programme on the live model form

After the live form was fixed on 2026 data (§6.6-§6.12), a research
programme asked whether multi-season information improves it. The
model-form families (§10.2, §10.3, §10.5) and the post-fix re-run (§10.6)
were run on the decisive multi-year CV of §4.5, with the inference
conventions of §4.6 and the live form as BASE; their losses are
temperature-arm four-way map log loss in nats on V (2,376 maps / 932
matches). The 2026 season holdout (§10.4), the cold-start evaluations
(§10.7) and the prospective shadow comparison (§10.8) use the protocols
stated in each subsection. Throughout, Δ is candidate minus BASE (negative
is better). None of the families changed the served model by itself.
Reproduction commands are in §14.3a-§14.3m.

### 10.1 The multi-year corpus

`world_multi` (tasks 145, 146 and 148) holds 55 verified events: the ten
events of vlr.gg's VCT 2023 overview page, the four leagues' Kickoff,
Stage 1 and Stage 2 of 2024-2026, each year's Masters and Champions, and
the rolling `world` events. Kickoffs are included and showmatches are
excluded (10 dropped). Materialisation gave 1,885 matches and 4,794 maps
with no failed pages. The 2023 China Champions Qualifier is included
because China was not partnered in 2023 and that event was its only path to
Champions, which keeps the 2023 warm-up symmetric across the four regions.
Seventeen evidence-backed map-pool eras (§14.1) cover 2023 to 2027, and the
three-player identity rule resolves 138 identities with two overrides. The
corpus is local and offline; neither CI nor the site uses it.

### 10.2 Temporal decay and season-boundary Elo policy

*Question.* Should older maps be down-weighted, or should Elo regress
toward the mean (or move faster) at a season boundary?

*Candidates.* Exponential sample-weight decay `w_i = 0.5 ** (age_i /
half_life)` with half-lives of 60, 90, 120, 180, 270, 365, 545 and 730
days against the unweighted BASE (`inf`); and Elo season policies that
regress each rating toward 1500 by 10, 25 or 50% at the season boundary
(`elo_r10`, `elo_r25`, `elo_r50`) or multiply K by 1.5 or 2.0 for each
team's first 6 or 12 maps of a season (`elo_b15n6`, `elo_b20n6`,
`elo_b15n12`, `elo_b20n12`), against fixed K (`elo_fixed`). The two
families were tuned independently (tasks 147 and 149).

*Result.* Every candidate was worse than BASE in point loss, before and
after the rest-gap fix of §10.6, so both families chose BASE ("not
supported by CV"). The losses rise monotonically as the half-life
shortens.

| Family | Best non-BASE candidate | Δ ± SE (original run) | Δ ± SE (post-fix run) | Chosen |
|---|---|---|---|---|
| Half-life | 730 days | +0.000353 ± 0.000128 | +0.000414 ± 0.000134 | `inf` (BASE) |
| Elo season policy | `elo_r10` | +0.000116 ± 0.000036 | +0.000118 ± 0.000039 | `elo_fixed` (BASE) |

The provisional 2024-2025 run, which scored 2025 only (1,272 maps / 498
matches), reached the same conclusion (best half-life 730 days, +0.000151; best
Elo policy `elo_b15n12`, +0.000101) and selected nothing on its own. An earlier
walk-forward selection on the EMEA-only `v2` corpus had also reported `inf`
(best finite 730 days, 0.00015 worse in pooled loss against a per-fold SE of
0.00132).

### 10.3 Era-aware map win-rate shrinkage

*Question.* Is a team's per-map win rate from an earlier map-pool era
still informative?

*Estimator.* Only the per-map history behind `map_win_rate_diff` is
discounted: a strictly-prior event in the query's scope has weight 1 and
any other has weight λ, so the posterior mean is `(sum(w*won) + k*p0) /
(sum(w) + k)` with `k = 10` and `p0` the team's unweighted all-map,
all-era as-of win rate. Scope `era` means the event's map-pool era equals
the query date's era; scope `stint` means the map was in the pool of every
era from the event's through the query's. BASE is λ = 1. The grid is
`era` and `stint` at λ ∈ {0, 0.25, 0.5, 0.75} (task 150).

*Result.* Every candidate improved on BASE in point loss, the discount
helped more the stronger it was, and the one-SE rule selected `era_d00`
(full discount of earlier eras) in both runs:

| Configuration | Δ ± SE (original run) | Δ ± SE (post-fix run) | Post-fix 95% CI |
|---|---|---|---|
| `era_d00` | −0.000195 ± 0.000111 | −0.000201 ± 0.000139 | [−0.000475, +0.000069] |
| `era_d25` | −0.000135 ± 0.000067 | −0.000159 ± 0.000083 | [−0.000322, +0.000002] |
| `era_d50` | −0.000082 ± 0.000039 | −0.000074 ± 0.000045 | [−0.000163, +0.000015] |
| `era_d75` | −0.000046 ± 0.000018 | −0.000038 ± 0.000020 | [−0.000077, +0.000001] |
| `stint_d00` | −0.000026 ± 0.000058 | −0.000053 ± 0.000076 | [−0.000205, +0.000094] |

The effect is small: 0.0002 nats is about 0.02% of the loss, −Δ/SE is
1.76 in the original run and 1.45 after the fix, and the post-fix 95% CI
includes zero. Because only one family was non-BASE, no combined
configuration was run. The selection made `era_d00` a candidate for the
season holdout of §10.4; it did not change the served model.

### 10.4 The 2026 season holdout

*Design.* A one-shot holdout on the 2026 season (task 151), pre-registered
before any 2026 result existed (§4.5). Arms: BASE, `era_d00`, and `hl730`
(730-day half-life, reference only). `era_d00` passes iff H1, the
walk-forward Δ in log loss, has point < 0 and 95% CI high < 0; H2, the
walk-forward RPS Δ, is <= 0; and H3, the frozen-mode log-loss Δ, is
<= 0. Δ is `era_d00` minus BASE on the 1,588 H26 maps.

| Run | H1: walk-forward Δ ± SE [95% CI] | H2: RPS Δ | H3: frozen Δ ± SE | Verdict |
|---|---|---|---|---|
| Original | −0.000726 ± 0.000334 [−0.001385, −0.000076] | −0.000995 | −0.000561 ± 0.000183 | **pass** |
| Post-fix (§10.6) | −0.000629 ± 0.000349 [−0.001318, +0.000048] | −0.000868 | −0.000705 ± 0.000273 | **fail_inconclusive** |

The `hl730` reference was null in both runs (walk-forward −0.000102 ±
0.000298, then +0.000071 ± 0.000302). Training on the season helps the
base model less once the feature is fixed: the frozen-minus-walk-forward
gap (`gap_walk`) for BASE fell from +0.003325 to +0.000402.

*Decision.* After the original pass, the maintainer decided (2026-12-24)
not to adopt `era_d00` on this evidence but to test it prospectively in 2027
(§10.8). The post-fix rerun, which is descriptive because 2026 was already
spent, leaves both point estimates favouring `era_d00` while H1 no longer
clears zero; the case for the prospective test is therefore mixed but the
test remains valid as pre-registered.

### 10.5 Roster churn, churn-scaled Elo and player continuity

Three families asked whether off-season roster changes carry information
the team-level history misses (tasks 152, 154 and 155).

- **Roster churn (`roster_churn`).** For a continued identity, churn is
  `1 − |prev ∩ opener| / |prev ∪ opener|` between the last roster of the
  previous season and the season-opener roster, so churn ∈ {0, 1/3, 4/7};
  the column is the A−B difference of `churn · 0.5 ** (days / h)` for
  half-lives h of 14, 30, 60, 120 days and `inf`. It replaces the dead
  `roster_decay_diff`.
- **Churn-scaled Elo (`churn_elo`).** At a continued identity's first map
  of a season, `r <- r − ρ · churn · (r − 1500)` for ρ ∈ {0.25, 0.5, 1.0},
  feeding both `elo_differential` and `region_strength_diff`.
- **Player continuity (`player_continuity`).** The form columns
  `acs_form_diff` and `rating_form_diff` are rebuilt from each lineup
  player's own recent maps on any team, region or event, for all sides
  (`pc_all`) or only sides whose team-level window is not yet full
  (`pc_young`).

| Family | Raw argmin | Its Δ ± SE (original run) | Its Δ ± SE (post-fix run) | Chosen |
|---|---|---|---|---|
| Roster churn | `churn_h060` | −0.000077 ± 0.000169 | −0.000038 ± 0.000198 | BASE |
| Churn-scaled Elo | BASE (best `churn_elo_r025`) | +0.000103 ± 0.000038 | +0.000115 ± 0.000041 | BASE |
| Player continuity | BASE (best `pc_all`) | +0.000303 ± 0.000268 | +0.000212 ± 0.000289 | BASE |

All three chose BASE in both runs, so no follow-up configuration ran.
Churn-scaled Elo was monotonically worse with ρ, consistent with the
uniform season regression of §10.2. In the CV, 2023 rows carry no churn
(there is no prior season), so early-2024 windows have little churn
training signal; the CV also uses flat cold-start priors, so the
interaction of player continuity with the live priors is unmeasured.

### 10.6 The rest-gap fix and the post-fix re-run

*The defect.* Until task 158, `days_since_diff` treated a side with no
prior match as zero days of rest for that side only, while the other side
kept its real gap. In the off-season every team with history had about
116-127 days of rest, so against a cold side the feature took values far
outside the training range (|z| of 11.5-11.9 on Kickoff 2027 fixtures).
The corrected rule is `0.0` when either side is unseen, and otherwise
each side's gap capped at 30 days before subtracting (§5.4).

*Live effect.* Retraining with the fixed feature changed the
`days_since_diff` coefficient from +0.0335 to +0.0050 (its standard
deviation from 10.73 to 5.16) and the temperature from 0.5504 to 0.6970.
The candidate passed the promotion gate unforced, with a paired log-loss
difference of +0.00165 (SE 0.00201) against the old model, inside the
gate's tolerance; the era_d00 shadow was retrained in lock-step.

*CV effect.* Every research family was re-run at a fixed head with the
fixed feature and otherwise unchanged commands (task 159). On V the fix
changed 350 rows (153 in 2024, 197 in 2025), all in the `days_since_diff`
column. The new BASE scores 1.023576 against 1.024248 (Δ −0.000672 ±
0.000561, 95% CI [−0.001780, +0.000417]); the gain sits in the
unaffected rows (−0.000816 ± 0.000593), not the affected ones (+0.000162
± 0.001493), which indicates a less distorted fit rather than better
predictions on the rows that changed. **No family changed its chosen
configuration or support verdict** (tables in §10.2-§10.5). The 2026
holdout moved from pass to `fail_inconclusive` (§10.4).

### 10.7 Cold-start prior and cold-side imputation

*Cold-start prior (tasks 143 and 144).* The player-based starting Elo of
§3.8 was evaluated with a non-inferiority rule: reject iff the 95% CI of
Δ = loss(prior) − loss(flat) has a lower bound above zero on the primary
set P (maps where exactly one side is among the 14 promoted Stage 2 debut
keys) or on all evaluation maps O. Both passed: P Δ −0.001905, 95% CI
[−0.004137, +0.000223] (107 maps); O Δ −0.000214, 95% CI [−0.000488,
+0.000043] (1,080 maps). The verdict was **adopt**, confirmed under the
amended anchor, and the prior is live.

*Cold-side strength imputation (task 160).* Before this change the prior
moved only the Elo column, while a cold side's other strength features
stayed at the league-average value of a 1500-rated team. The imputation
shifts six strength features by `s_j · (off_A − off_B)` (§5.4). The
pre-registered rule required a negative pooled Δ on cold rows (R1), no
CI lower bound above zero on any of four sets (R2), overall Δs within +1
SE (R3), an unforced promotion (R4) and no new common-sense flags (R5).

| Set | Rows / matches | Δ | 95% CI | SE |
|---|---|---|---|---|
| `world` 2026, cold rows | 39 / 15 | **−0.018644** | [−0.033319, −0.007080] | 0.006694 |
| `world` 2026, all rows | 1,080 / 424 | −0.0007465 | [−0.0014117, −0.0001897] | 0.0003117 |
| `world_multi` CV, cold rows | 94 / 39 | −0.0021594 | [−0.0057132, +0.0010404] | 0.0017229 |
| `world_multi` CV, all rows | 2,376 / 932 | −0.0001283 | [−0.0002792, +0.0000038] | 0.0000722 |
| Pooled cold rows | 133 / 54 | **−0.006993** | [−0.012216, −0.002476] | 0.002485 |

R1-R5 passed and the imputation was **adopted**. The live retrain passed
the promotion gate unforced (paired log loss −0.000569 ± 0.000561 on the
197-map split), and the temperature moved from 0.6970 to 0.6638. The cold
sets are small (54 matches pooled), so only large effects are detectable.

### 10.8 The 2027 era_d00 shadow comparison

Following §10.4, `era_d00` runs as a shadow model in the live pipeline:
it is retrained in lock-step with the live model, both arms are scored on
every pool map of every listed fixture from the same run and as-of time,
and the shadow never reaches the site. The comparison was pre-registered
on 2026-12-24, before any 2027 data existed (constants in
`drivers.shadow_era.PREREGISTERED_READ`; operations in §14.3f).

- **Unit and metric.** Completed 2027 maps with a valid pre-match shadow
  entry; Δ = mean log loss of `era_d00` minus live on the served
  temperature-scaled probabilities; RPS secondary; paired match-cluster
  bootstrap, 10 000 draws, seed 2027.
- **Looks.** An interim look on maps before 2027-04-01 (read on or after
  2027-04-08, at least 150 units) passes early only if Δ < 0, the 99.8th
  percentile of the bootstrap Δ is below zero and the RPS Δ is <= 0. The
  final look on maps before 2027-09-01 (read on or after 2027-09-08)
  passes iff Δ < 0 with 95% CI high < 0 and RPS Δ <= 0; overall one-sided
  α is about 0.026.
- **Power.** At an expected ~1,100 final-look units the SE is about
  0.0004. If the true Δ equals the original holdout point (−0.000726),
  P(pass) ≈ 0.45; at the precision-weighted CV-plus-holdout estimate
  (−0.00025), P ≈ 0.09. A failure therefore means "not adopted", not
  "harmful".
- **No peeking.** No loss-based comparison of the arms on 2027 maps is
  computed before a look's read date.

A second, descriptive shadow, `l0p1_last2` (§11.8, §14.3m), runs beside
this one through Kickoff 2027. It does not change this comparison's
arms, constants, looks or read.

### 10.9 Summary

| Family (§) | Question | Rule | Verdict | Key Δ (± SE or [95% CI]; post-fix where re-run) | Live status |
|---|---|---|---|---|---|
| Half-life (10.2) | decay old maps? | one-SE | BASE | 730 d +0.000414 ± 0.000134 | unchanged |
| Elo season policy (10.2) | regress or boost at season start? | one-SE | BASE | `elo_r10` +0.000118 ± 0.000039 | unchanged |
| Era-aware map shrinkage (10.3) | discount earlier eras? | one-SE | `era_d00` selected | −0.000201 ± 0.000139 | shadow test (10.8) |
| 2026 season holdout (10.4) | does `era_d00` transfer to 2026? | superiority | pass, then `fail_inconclusive` | WF −0.000629 ± 0.000349 | not adopted; shadow |
| Roster churn (10.5) | off-season roster change? | one-SE | BASE | `churn_h060` −0.000038 ± 0.000198 | unchanged |
| Churn-scaled Elo (10.5) | regress Elo by churn? | one-SE | BASE | `r025` +0.000115 ± 0.000041 | unchanged |
| Player continuity (10.5) | player-level form? | one-SE | BASE | `pc_all` +0.000212 ± 0.000289 | unchanged |
| Rest-gap fix (10.6) | defect correction | promotion gate | fixed | CV BASE −0.000672 ± 0.000561 | live |
| Cold-start prior (10.7) | player-based start Elo? | non-inferiority | adopt | O −0.000214 [−0.000488, +0.000043] | live |
| Cold-side imputation (10.7) | propagate the prior? | R1-R5 | adopt | pooled cold −0.006993 ± 0.002485 | live |
| L2 strength (11.4) | different λ? | one-SE + calibration | BASE | λ 10 −0.000194 ± 0.000278 | unchanged |
| Training corpus (11.4) | multi-year training? | B1-B4 | BASE | MA−W +0.001730 ± 0.005555 | unchanged |
| Calibration procedure (11.8) | less-flattening temperature? | one-SE + strict gates | BASE | `l0p1_last2` −0.002677 ± 0.001940 | unchanged; descriptive shadow |

The programme's main empirical finding is negative: given the live form,
none of the multi-season signals tested moves the cross-validated loss by
more than about 0.0002 nats, and the only selected candidate is being
confirmed prospectively.

---

## 11. Model flatness

This section examines one property of the live model in depth: its
predicted probabilities are compressed toward 50%. The question is whether
that compression is miscalibration (the model is *too flat*, and outcomes
are more predictable than it says) or honest uncertainty given the data.
The main study is the pre-registered model-scale study (M56, task 162);
two earlier corrections bear on the same question, and a pre-registered
follow-up on the temperature procedure (M56b, task 164; §11.8) tests the
mechanism that the main study left open.

### 11.1 Definition and observation

*Flatness* here means that predicted win probabilities sit close to 0.5.
It is measured by **sharpness**, the mean |p_A − 0.5| of the predicted
map-win probability, and judged against outcomes by the **calibration
slope** b of §4.6 (b > 1: too flat; b < 1: over-sharp).

*Observation.* On the 12 listed Kickoff 2027 fixtures, as of
2026-12-25T16:41:50, the live model's series win probabilities for the
listed team A range from 0.414 (Shopify Rebellion Black v Sentinels) to
0.572 (LEVIATÁN v MIBR). The distance |P − 0.5| has minimum 0.006, maximum
0.086 and mean 0.039, so the strongest favourite on the slate (Sentinels)
is at 0.586, and no fixture is above 0.75 or below 0.25. The development
model showed the same property, although at map rather than series level:
its held-out binary map-win P(A) spanned only 0.410 to 0.520 (§9.1). For
the live form at λ = 1 (its `world_multi` analogue on the decisive CV and
the `W` arm on both late-season live-like targets), map-level
mean |p_A − 0.5| lies between 0.039 and 0.045 (first table of §11.3).
Across the other settings tabulated in §11.3 it ranges from 0.029 to
0.053, and across every source recorded in the study report (served
temperature arm; every corpus arm, λ value and target; §14.3k) from
0.014 to 0.064, the flattest being single-season fits at the lowest λ.

### 11.2 Hypotheses and causes investigated

Three explanations were examined in order.

**(a) A feature defect (task 158).** The `days_since_diff` defect of §10.6
pushed six Kickoff 2027 fixtures, each between a cold side and a side with
history, by about 0.7 logit toward the side with history. It therefore
*added* spurious confidence on those fixtures rather than causing
compression. Fixing it
raised the live temperature from 0.5504 to 0.6970 (slightly less
sharpening) and changed the CV BASE loss by −0.000672 ± 0.000561.

**(b) Missing cold-side propagation (task 160).** Before task 160 a cold
side's cold-start prior moved only its Elo, while its other strength
features stayed at the league-average value of a 1500-rated team. That
under-expressed the prior and compressed fixtures involving new or
rebuilt teams. The imputation of §10.7 was adopted (pooled cold-row Δ
−0.006993, 95% CI [−0.012216, −0.002476]); on the live slate it moved
fixtures in the prior's direction (for example Mix My Miks v Gentle Mates
0.475 to 0.423), and the temperature fell from 0.6970 to 0.6638. The slate
remained compressed afterwards, so this explains part of the effect on
cold fixtures but not the general property.

**(c) Model scale (task 162).** If the model is too flat, a weaker L2
penalty or a larger training corpus could sharpen it. The study tested:

- an L2 strength family: λ ∈ {0.03, 0.1, 0.3, 3, 10} against the live
  λ = 1.0, on the decisive CV;
- a training-corpus family on four season-end and season-start targets:
  `W`, the live-like single-season `world`-style corpus (on `t26_live`,
  the exact live path with priors); `W0`, the same with flat priors;
  `MR`, `world_multi` features trained on `W`'s matches; `MA`,
  `world_multi` features trained on all earlier `world_multi` rows; and
  `MA-WF`, the 2026 walk-forward checkpoint of §10.4 restricted to the 197
  live test keys (descriptive);
- calibration diagnostics for each source: the doubled-data slope b,
  favourite-oriented ECE over 10 equal-count bins of max(p_A, 1 − p_A),
  and sharpness, each with 10 000 match-cluster bootstrap draws.

**H-T.** The out-of-fold temperature is fitted on early folds, whose
features are immature, so it may leave the final model too flat. If so,
the live-like calibration slope should exceed 1.

The targets were `t25_late` (2025-08-21 to 2025-10-06; 168 maps / 62
matches; SELECTABLE primary), `t25_kickoff` (2025-01-11 to 2025-02-10;
235 / 88; SELECTABLE secondary, biased toward `MA` by flat priors),
`t26_live` (the live test split; 197 / 75; DESCRIPTIVE) and `t26_kickoff`
(2026-01-15 to 2026-02-16; 320 / 120; DESCRIPTIVE).
`live_like_pooled` is the union of `t26_live` W and `t25_late` W (2026
plus 2025; 365 maps / 137 matches).

### 11.3 Evidence

**Calibration diagnostics** (temperature arm, λ = 1; slope b with 95%
bootstrap CI; point ECE; diagnosis by the pre-registered rule: `too_flat`
if the CI's lower bound exceeds 1, `over_sharp` if its upper bound is
below 1, otherwise `consistent_with_calibrated`):

| Source | Maps / matches | Four-way LL | Slope b [95% CI] | CI width | ECE | Sharpness | Diagnosis |
|---|---|---|---|---|---|---|---|
| `cv_base` (decisive CV) | 2,376 / 932 | 1.023576 | 1.649 [1.230, 2.072] | 0.84 | 0.0324 | 0.0393 | **too_flat** |
| `t26_live` W (live split) | 197 / 75 | 0.924784 | 1.981 [0.577, 3.721] | 3.14 | 0.0851 | 0.0393 | consistent_with_calibrated |
| `t25_late` W (2025 analogue) | 168 / 62 | 1.077630 | 0.709 [−0.717, 2.246] | 2.96 | 0.1059 | 0.0447 | consistent_with_calibrated |
| `live_like_pooled` | 365 / 137 | 0.995135 | 1.296 [0.277, 2.430] | 2.15 | 0.0736 | 0.0418 | consistent_with_calibrated |

**L2 strength on the decisive CV** (Δ = temperature-arm loss minus BASE,
paired bootstrap SE; window T is the range of the out-of-fold
temperatures across the 56 windows):

| λ | Δ ± SE | Slope b [95% CI] | Sharpness | Window T range |
|---|---|---|---|---|
| **1.0 (BASE)** | 0 | 1.649 [1.230, 2.072] | 0.0393 | 0.578-1.754 |
| 0.03 | +0.002956 ± 0.000989 | 2.005 [1.445, 2.592] | 0.0288 | 1.474-10.861 |
| 0.1 | +0.001880 ± 0.000719 | 1.935 [1.423, 2.470] | 0.0314 | 1.190-6.682 |
| 0.3 | +0.000772 ± 0.000359 | 1.799 [1.339, 2.274] | 0.0351 | 0.914-3.810 |
| 3 | −0.000173 ± 0.000191 | 1.586 [1.186, 1.990] | 0.0411 | 0.301-0.752 |
| 10 | −0.000194 ± 0.000278 | 1.566 [1.170, 1.965] | 0.0417 | 0.113-0.260 |

Weaker penalties made the served model *flatter*, not sharper: the
out-of-fold temperature grew to absorb the overfitting. Stronger penalties
were marginally better and marginally sharper, and every λ remained
`too_flat` on CV. The raw argmin (λ = 10) failed the one-SE rule.

**Training corpus** (λ = 1; Δ against `W`, paired bootstrap):

| Target | Arm | LL | Δ vs W ± SE | Slope b [95% CI] | Sharpness | T |
|---|---|---|---|---|---|---|
| `t25_late` (selectable) | W | 1.077630 | 0 | 0.709 [−0.717, 2.246] | 0.0447 | 0.742 |
| | MR | 1.083948 | +0.006318 ± 0.004305 | 0.406 [−0.761, 1.537] | 0.0533 | 0.629 |
| | MA | 1.079360 | +0.001730 ± 0.005555 | 0.684 [−0.685, 1.950] | 0.0451 | 0.629 |
| `t26_live` (descriptive) | W (live path) | 0.924784 | 0 | 1.981 [0.577, 3.721] | 0.0393 | 0.664 |
| | W0 (flat priors) | 0.925638 | +0.000854 ± 0.000791 | 2.194 [0.637, 4.132] | 0.0356 | 0.706 |
| | MR | 0.925721 | +0.000937 ± 0.003140 | 1.822 [0.414, 3.623] | 0.0386 | 0.779 |
| | MA | 0.926742 | +0.001958 ± 0.005049 | 1.227 [0.237, 2.399] | 0.0525 | 0.490 |
| | MA-WF | 0.926420 | +0.001636 ± 0.005046 | 1.232 [0.235, 2.378] | 0.0526 | n/a |

On the secondary 2025 Kickoff target `MA` was better by point (Δ
−0.007811 ± 0.004558), and pooled over both 2025 targets `MA − W` was
−0.003834 ± 0.003504; neither interval excludes zero, and the Kickoff
target is biased toward `MA`: at a season opener the cold-start priors
that live uses matter most, and the `W` arm there runs without them.
Every arm at every λ is recorded in R2 (§14.3k).

**Prototype disclosure.** Before the λ grid was fixed, the live `world`
train split was refitted at several λ on its own 897 out-of-fold rows
(spent 2026 data, not the decisive CV); λ = 1.0 reproduced the live
temperature exactly. The grid was chosen after seeing this:

| λ | Out-of-fold T | NLL at T (897 rows) | Σ\|β\| | Σ\|β\| / T |
|---|---|---|---|---|
| 0.01 | 6.416 | 935.92 | 0.830 | 0.129 |
| 0.1 | 2.889 | 934.43 | 0.593 | 0.205 |
| 0.3 | 1.454 | 932.39 | 0.404 | 0.278 |
| **1.0 (live)** | **0.664** | **929.60** | 0.249 | 0.374 |
| 3.0 | 0.301 | 928.04 | 0.125 | 0.416 |

It showed the same pattern as the CV curve: the effective scale is set by
the temperature, so on single-season data λ is unlikely to be a flatness
lever. That is why the grid extends upward to λ = 10 and why the corpus
family exists.

### 11.4 Pre-registered verdict

- **λ family: BASE.** A1, a non-BASE choice, is false (the one-SE choice is λ =
  1.0); A2, a chosen slope CI containing 1, is false (CI low 1.23); A3, a
  sharper choice, is false; A4, transfer to the live-like targets, is vacuously
  true. The family has no non-BASE candidate.
- **Corpus family: BASE.** B1, −Δ(MA − W) > SE on `t25_late`, is false (MA
  worse by +0.001730, SE 0.005555); B2, MA's slope CI containing 1, is true;
  B3, MA sharper than W, is true (0.0451 against 0.0447); B4, `t26_live` MA − W
  <= 0, is false (+0.001958).
- **Overall recommendation: BASE (no change).** The live model is unchanged.
- **Diagnosis: mixed** (pre-registered headline `mixed:
  live_like_pooled=consistent_with_calibrated, cv_base=too_flat`). The
  world_multi analogue of the live form is significantly too flat on the
  decisive CV (b 1.649 [1.230, 2.072]). The live-like pooled data are
  underpowered (b 1.296 [0.277, 2.430]); that interval contains both 1 and the
  CV point 1.65, so the data are consistent with calibration and with CV-level
  flatness alike. The rule's alternative headline, which would have read the
  compression as honest uncertainty, required both sources to be consistent
  with calibration, and it does not apply. **H-T is neither established nor
  excluded** for the live world-only model.
- **Follow-up trigger.** The pre-registered follow-up (a fix to the out-of-fold
  temperature procedure if `too_flat` is established) **fired on CV**; it did
  not fire on the live-like analogue. The follow-up is §11.8.

### 11.5 Post hoc evidence on H-T

> **Post hoc and descriptive; not a selection.** The pre-temperature
> ("ordinal") arm at low λ was inspected after the study ran (task 162
> review). Nothing here entered the pre-registered rules.

On the decisive CV (the same 2,376 rows and bootstrap draws), the
pre-temperature ordinal arm at low λ is calibrated, sharper and better
than the served temperature BASE; the out-of-fold temperature step then
flattens it.

| Configuration | Ordinal LL | Ordinal − temperature BASE, Δ ± SE [95% CI] | Ordinal slope [95% CI] | Ordinal sharpness | Temperature-arm slope | Window T range |
|---|---|---|---|---|---|---|
| λ 0.1 | 1.020099 | −0.003477 ± 0.001960 [−0.007344, +0.000340] | 1.021 [0.788, 1.269] | 0.0681 | 1.94 | 1.19-6.68 |
| λ 0.3 | 1.020938 | −0.002639 ± 0.001083 [−0.004797, −0.000551] | 1.287 [0.988, 1.599] | 0.0542 | 1.80 | 0.91-3.81 |
| λ 1 (BASE) | 1.024120 | +0.000543 | 1.911 [1.451, 2.385] | 0.0357 | 1.65 | 0.58-1.75 |

- At λ = 1 the ordinal fit is itself too flat (slope 1.91), and the out-of-fold
  temperature (0.58-1.75 across windows) only partly corrects it.
- The flatness is not confined to season openers: the temperature-arm
  `rest_season` slope is 1.69 (`too_flat`; 1,865 maps) and the `early_season`
  slope 1.34 (wide CI; 511 maps).
- By year (descriptive, 2,000 draws): the temperature-arm slope in 2025 is 1.63
  [1.12, 2.13]; in 2024 it is 1.69 with a lower bound of about 1.03, which is
  borderline, since other bootstrap seeds put it between 0.97 and 1.02. Most
  2024 windows have T > 1 and the 2025 windows T of about 0.58-0.87, yet the CV
  flatness appears in both years.
- **Counter-evidence from single-season corpora.** On the `W` corpora, dropping
  the temperature at low λ makes predictions worse and over-sharp: ordinal λ
  0.1 against temperature λ 1 gives 1.0872 against 1.0776 on `t25_late`, 1.0345
  against 1.0262 on `t25_kickoff`, and 1.0362 against 1.0309 on `t26_kickoff`.
  There the temperature is needed, because single-season fits overfit.
- **Winner's curse.** Six ordinal configurations were inspected after the fact.
  The λ 0.1 and λ 0.3 configurations are about 1.8 and 2.4 SE better than the
  temperature BASE, and λ 0.3 is the only one whose CI excludes zero; the size
  of the improvement is therefore optimistic.

*Conclusion.* The mechanism behind H-T, an out-of-fold temperature that
over-flattens, is shown descriptively for the `world_multi` model on CV,
where the follow-up trigger fired. On this evidence it does not transfer
to the world-only live model. §11.8 tests the mechanism with a
pre-registered family of temperature procedures.

### 11.6 Interpretation

- The compression seen on the Kickoff 2027 slate is typical of this model
  form, not a slate anomaly: for the live form, map-level sharpness is
  about 0.04 on the decisive CV and on every live-like target.
- The multi-year analogue is too flat. Recalibrating it to its fitted
  slope would reduce binary log loss by roughly 0.002 in-sample (task 162
  review); that figure is an optimistic upper bound, because the slope is
  estimated on the same rows.
- Whether the *live* model is too flat is unresolved at its sample size.
  The live-like slope estimates disagree (0.71 on `t25_late`, 1.98 on
  `t26_live`), and the pooled slope has a standard error of about 0.55.

### 11.7 Limitations of the study

- **Power.** The live-like slope CIs are 2.15-3.14 wide. A live-like corpus
  comparison has an SE of about 0.005 in log loss against effects of about
  0.003, so any check on the live corpus can only be a non-contradiction
  gate.
- **Priors.** The 2024 and 2025 `W` arms use flat cold-start priors where
  live uses in-corpus priors. On the 197-map live split, scoring the live
  model with flat priors raises its log loss by 0.000125 (§6.12), and
  retraining with flat priors (`W0`) by +0.000854 ± 0.000791 (§11.3).
  Late in a season the effect is small, which is why `t25_late` is the
  primary target.
- **Spent data.** 2026 is spent, so `t26_live`, `t26_kickoff` and `MA-WF`
  are descriptive.
- **Scope.** All diagnostics are map-level and binary; series-level
  calibration was not studied.
- **Multiplicity.** Six λ values, five arms and four targets were
  examined; any apparent winner is subject to winner's curse.
- **Transfer.** λ was selected only for the `world_multi` model; a
  `world_multi` training corpus for the live model would also need a
  serving and CI path that does not exist.
- **ECE intervals.** The bootstrap percentile intervals of the
  quantile-binned ECE are biased upward under cluster duplication and can
  exclude their own point; this section therefore reports point ECEs
  only.

**Provenance and disclosure (task 162).** Task 162 launched both lanes on
commit `9e0242f`. R1
(`data/world_multi/temporal_policy_selection_m56_l2_lambda_2023_2025.json`,
sha256 `299608da…`) and R2 (`data/world_multi/model_scale_study_m56.json`) are
local reports. After both lanes had exited, commit `ddbf31f` changed only the
descriptive `MA-WF` reconstruction, so that it selects the 197 `t26_live` keys
from the 1,588-key walk-forward checkpoint; no selectable source, comparison or
decision passes through that function. After review, commit `331153b` corrected
the implementation of the pre-registered headline rule, and R2 was regenerated
from unchanged checkpoints by the `report` subcommand alone (sha256
`6386033b…`): only the headline and run metadata changed. The Kickoff 2027 λ
table is a local task-162 artifact (sha256 `6209f753…`); its summary is in
§14.3k.

### 11.8 Calibration-procedure follow-up (M56b)

> **Pre-registered, with a post hoc origin (task 164).** The family was
> designed after the look of §11.5. Its cells, selection and adoption
> rules, targets, seeds and prospective reads were fixed before any of
> its six new cells was scored.

*Question.* The follow-up trigger of §11.4 fired on CV, and §11.5 showed
descriptively that the out-of-fold temperature flattens an ordinal arm
that is already calibrated at low λ. A plausible mechanism is the
walk-forward fold models themselves: they train on one sixth to five
sixths of a window's matches, overfit more than the final model, and so
inflate the temperature fitted on their out-of-fold rows. The study asks
whether a temperature procedure that flattens less improves the served
loss and calibration slope on the decisive CV, and whether the
improvement survives on the live corpus and on the Kickoff 2027 slate.

*Family.* A cell is a pair (λ, procedure), with λ ∈ {1.0, 0.3, 0.1} (the
forms `m48_sep_wide`, `m48c_lam03` and `m56_l2_0p1`) and four
temperature procedures. Cell names encode both, so `l0p1_last2` is
λ = 0.1 with `oof_last2`.

| Procedure | Definition |
|---|---|
| `oof_all` | the live procedure: one T fitted on all out-of-fold rows (BASE at λ = 1) |
| `off` | T = 1 exactly; the served probabilities are the ordinal arm |
| `oof_last2` | T fitted only on the out-of-fold rows of the last two walk-forward folds, whose fold models saw the most data (4/6 and 5/6 of the window's matches when there are five folds) |
| `oof_shrunk` | the MAP estimate of log T over all out-of-fold rows under a normal prior centred on T = 1 with SD σ = 0.5 (the M48c cross-temperature machinery with base temperature 1) |

Every procedure searches the same grid, T ∈ [0.05, 20], and none changes
a fit: each cell's coefficients and ordinal probabilities equal those of
its λ in the task-162 L2 run (§11.3) bit for bit. Two folds are used
rather than one because a single fold of about 175 maps gives a very
noisy temperature (see the prototype below). σ = 0.5 is the middle
finite value of the project's cross-temperature prior ladder (0.25, 0.5,
1.0) and puts about 95% of the prior mass on T ∈ [0.37, 2.72].

The 12 cells form two blocks around BASE (`l1p0_oofall`). Five cells,
`l1p0_off`, `l0p3_off`, `l0p1_off`, `l0p3_oofall` and `l0p1_oofall`, had
been seen in the task-162 review (§11.3, §11.5), and each already failed
at least one gate on that evidence. They are scored with every gate but
are **ineligible** for selection. The six new cells, `l1p0_last2`,
`l0p3_last2`, `l0p1_last2`, `l1p0_shrunk`, `l0p3_shrunk` and
`l0p1_shrunk`, form the selectable block.

*Rule.* Selection applies the one-SE rule of §4.6 to the selectable
block only: `c_raw` is the selectable cell with the lowest served CV
loss, and `c*` = `c_raw` iff −Δ > SE, otherwise BASE. Adoption then
requires the following gates, checked in order:

| Gate | Rule |
|---|---|
| A1 | `c*` ≠ BASE (one-SE met) |
| A1s | strict: the paired 95% CI high of Δ(`c*`) is below 0 |
| A2 | the CV served calibration-slope CI of `c*` contains 1 |
| A3 | the CV served sharpness of `c*` exceeds BASE's (0.03929) |
| A4a | `t25_late` W (2025 analogue, 168 maps): served LL(`c*`) − LL(BASE) ≤ 0 on the point estimate |
| A4b | `t26_live` W (the exact live path, 197 maps): the same, ≤ 0 |
| A5 | the Kickoff 2027 common-sense table for `c*` raises no flag |

All gates passing gives `candidate_for_prospective_check`, which is not
an adoption. A1-A3 passing with A4a or A4b failing gives
`world_multi_only`; A1-A4 passing with A5 failing gives
`fails_common_sense`; anything else gives BASE. The plain one-SE
verdict, the same chain without A1s, is reported as screening only.

*Post hoc origin and disclosure.* The selectable cells are new
computations, but the idea behind them came from the post hoc look of
§11.5, so their CV results carry a winner's-curse caveat. Gate A1s, a
stricter bar than one-SE, is the protection against it. The
multiplicity is six selectable cells, five ineligible observed cells
and four targets. Before σ and the fold count were fixed, the live
`world` train split was refitted at each λ to compute temperatures
only, from its 897 out-of-fold rows; no test-split, CV or loss value was
computed, and the all-rows T reproduced the live temperature exactly:

| λ (form) | Σ\|β\| | T, all rows | Per-fold T (folds 1-5) | T, last two folds | T, shrunk σ = 0.5 | T, shrunk σ = 0.25 / 1.0 |
|---|---|---|---|---|---|---|
| 1.0 (`m48_sep_wide`) | 0.249 | 0.66375 | 0.49, 0.79, 1.27, 0.31, 1.43 | 0.50332 | 0.73712 | 0.865 / 0.684 |
| 0.3 (`m48c_lam03`) | 0.404 | 1.45422 | 1.55, 6.19, 2.46, 0.49, 2.52 | 0.81812 | 1.30343 | 1.168 / 1.405 |
| 0.1 (`m56_l2_0p1`) | 0.593 | 2.88923 | 4.35, 20.0 (grid bound), 4.15, 0.65, 4.06 | 1.11774 | 1.97388 | 1.530 / 2.435 |

Single folds are very noisy: at λ = 1 the last fold alone gives T 1.43
and the last two together 0.50, which is why no last-one-fold procedure
was registered. Shrinkage flattens the live model at λ = 1 (0.664 to
0.737) and sharpens it at low λ. σ = 0.5 was fixed on the a priori
grounds above; the other two σ columns are shown for transparency.

*Results on the decisive CV* (served arm; V = 2,376 maps / 932 matches;
paired match-cluster bootstrap, 10 000 draws, seed 2026; Δ = cell minus
BASE):

| Block | Cell | LL | Δ ± SE [95% CI] | Slope b [95% CI] | Sharpness |
|---|---|---|---|---|---|
| BASE | `l1p0_oofall` | 1.023576 | 0 | 1.649 [1.230, 2.072] | 0.03929 |
| selectable | **`l0p1_last2`** | **1.020899** | **−0.002677 ± 0.001940 [−0.006501, +0.001103]** | **1.013 [0.773, 1.266]** | **0.06498** |
| selectable | `l0p3_last2` | 1.021138 | −0.002438 ± 0.001761 [−0.005898, +0.001006] | 1.024 [0.783, 1.277] | 0.06441 |
| selectable | `l1p0_last2` | 1.021578 | −0.001998 ± 0.001640 [−0.005212, +0.001216] | 1.036 [0.791, 1.293] | 0.06296 |
| selectable | `l1p0_shrunk` | 1.023573 | −0.000003 ± 0.000076 [−0.000153, +0.000146] | 1.679 [1.255, 2.107] | 0.03903 |
| selectable | `l0p3_shrunk` | 1.023754 | +0.000177 ± 0.000295 [−0.000401, +0.000757] | 1.749 [1.310, 2.198] | 0.03729 |
| selectable | `l0p1_shrunk` | 1.024413 | +0.000837 ± 0.000621 [−0.000380, +0.002055] | 1.843 [1.376, 2.330] | 0.03460 |
| observed, ineligible | `l0p1_off` | 1.020099 | −0.003477 ± 0.001960 [−0.007344, +0.000340] | 1.021 [0.788, 1.269] | 0.06811 |
| observed, ineligible | `l0p3_off` | 1.020938 | −0.002639 ± 0.001083 [−0.004797, −0.000551] | 1.287 [0.988, 1.599] | 0.05420 |
| observed, ineligible | `l1p0_off` | 1.024120 | +0.000543 ± 0.000637 [−0.000721, +0.001777] | 1.911 [1.451, 2.385] | 0.03567 |
| observed, ineligible | `l0p3_oofall` | 1.024348 | +0.000772 ± 0.000359 [+0.000067, +0.001476] | 1.799 [1.339, 2.274] | 0.03514 |
| observed, ineligible | `l0p1_oofall` | 1.025457 | +0.001880 ± 0.000719 [+0.000474, +0.003292] | 1.935 [1.423, 2.470] | 0.03137 |

- **The CV supports H-T.** Every `oof_last2` cell meets the one-SE rule,
  moves the served slope from 1.649 to between 1.013 and 1.036 (each CI
  contains 1) and raises sharpness from 0.039 to about 0.065. The lowest
  loss, `l0p1_last2`, is `c_raw` and therefore `c*`. No selectable
  cell's CI excludes zero.
- **Shrinkage toward 1 does not help.** The prior is too weak at these
  sample sizes: the `oof_shrunk` slopes stay between 1.679 and 1.843,
  and no shrunk cell has a one-SE gain.
- **Observed block.** `l0p3_off` is the only cell in the study whose CI
  lies wholly below zero; it is ineligible and also fails A4a. Two
  observed cells are significantly worse than BASE: `l0p3_oofall`
  (+0.000772 [+0.000067, +0.001476]) and `l0p1_oofall` (+0.001880
  [+0.000474, +0.003292]).

The per-window temperatures of the selectable cells (56 windows; no
window at either grid bound) show how much less the latest folds
flatten: at the median, the last-two-fold T is 34-54% below the
all-rows T of the same λ.

| Cell | Median T | Range | Median T / median `oof_all` T |
|---|---|---|---|
| `l1p0_last2` | 0.490 | 0.382-1.118 | 0.66 |
| `l0p3_last2` | 0.758 | 0.624-1.648 | 0.57 |
| `l0p1_last2` | 0.959 | 0.829-2.058 | 0.46 |
| `l1p0_shrunk` | 0.972 | 0.600-1.576 | 1.00 |
| `l0p3_shrunk` | 1.597 | 0.914-2.915 | 0.90 |
| `l0p1_shrunk` | 2.300 | 1.179-4.437 | 0.83 |

*Gates and verdict* for `c*` = `l0p1_last2`:

| Gate | Result | Evidence |
|---|---|---|
| A1 | pass | −Δ 0.002677 > SE 0.001940 |
| A1s | **fail** | CI high +0.001103 ≥ 0 |
| A2 | pass | slope 1.013 [0.773, 1.266] |
| A3 | pass | sharpness 0.06498 > 0.03929 |
| A4a | fail | `t25_late` Δ +0.000094 ± 0.002438 [−0.004721, +0.004836] |
| A4b | pass | `t26_live` Δ −0.001064 ± 0.002191 [−0.005370, +0.003218] |
| A5 | pass | all 12 cells evaluable, no flag |

- **Verdict: BASE**, first failed gate **A1s**. The live model is
  unchanged.
- **Plain one-SE verdict (screening only): `world_multi_only`**, first
  failed gate A4a, which fails by 0.000094 on the point estimate.
- **Observed block** (ineligible; the same chain applied as if each
  cell were `c*`):

  | Cell | Failed gates | Verdict |
  |---|---|---|
  | `l1p0_off` | A1, A1s, A2, A3, A4b | BASE |
  | `l0p3_oofall` | A1, A1s, A2, A3, A4b | BASE |
  | `l0p1_oofall` | A1, A1s, A2, A3, A4b | BASE |
  | `l0p3_off` | A4a | `world_multi_only` |
  | `l0p1_off` | A1s, A4a | BASE |

  Every gate that the task-162 evidence already failed fails again.
  The extra A1s and A4b failures of three cells are structural: A1s
  fails wherever A1 fails with a positive Δ, and A4b was not among the
  gates of the earlier evidence.

*Transfer to the world corpus* (W arm on the targets of §11.2; seed 2026
plus offsets 0, 3, 1 and 4 in table order; Δ = cell minus W BASE; the
three `oof_last2` cells):

| Target (role) | Maps / matches | BASE LL | `l0p1_last2` Δ ± SE [95% CI] | `l0p3_last2` Δ ± SE [95% CI] | `l1p0_last2` Δ ± SE [95% CI] |
|---|---|---|---|---|---|
| `t25_late` (A4a; 2025 analogue) | 168 / 62 | 1.077630 | +0.000094 ± 0.002438 [−0.004721, +0.004836] | +0.001542 ± 0.001942 [−0.001914, +0.005698] | +0.004392 ± 0.004080 [−0.003222, +0.012772] |
| `t26_live` (A4b; live path) | 197 / 75 | 0.924784 | −0.001064 ± 0.002191 [−0.005370, +0.003218] | −0.001954 ± 0.002079 [−0.006068, +0.002082] | −0.002073 ± 0.002345 [−0.006714, +0.002479] |
| `t25_kickoff` (descriptive opener) | 235 / 88 | 1.026150 | +0.003092 ± 0.002912 [−0.002655, +0.008759] | +0.005566 ± 0.003537 [−0.001271, +0.012593] | +0.007763 ± 0.004543 [−0.000917, +0.016890] |
| `t26_kickoff` (descriptive; closest Kickoff analogue) | 320 / 120 | 1.030856 | **+0.007848 ± 0.003364 [+0.001400, +0.014585]** | +0.004577 ± 0.002104 [+0.000514, +0.008762] | +0.001156 ± 0.000933 [−0.000656, +0.002999] |

On the two late-season targets the candidate cannot be distinguished
from BASE: A4a fails by a negligible point margin, and A4b passes with
an interval that crosses zero. With SEs of about 0.002-0.003 against
effects of about 0.001-0.003, both are non-contradiction gates, not
evidence of improvement. The season openers point the other way. On
both, every `oof_last2` cell is worse than BASE, and on `t26_kickoff`,
the closest analogue of a Kickoff in the data, `c*` is **significantly
worse than BASE**: +0.007848 ± 0.003364, 95% CI [+0.001400, +0.014585].
`l0p3_last2` is also significantly worse there. On that target the
last-two-fold temperature of `c*` (2.2207) is higher than the all-rows
temperature at the same λ (2.0138), and `c*` is flatter than BASE (Δ
sharpness −0.01625, 95% CI [−0.01997, −0.01273]); BASE's own slope
there is 1.241 [0.240, 2.290].

*Kickoff 2027 frozen record.* All 12 cells were exported on the 12
listed Kickoff 2027 fixtures from replicas of the live model built at
the launch commit, as of 2026-12-25T16:41:50. The BASE replica
reproduced the committed live series probabilities on all 12 fixtures
(maximum |Δ| 2.22e-16). A cell whose procedure is not `oof_all` differs
from its λ replica only in the temperature. The serving feature vectors
were captured for every pool map (12 fixtures × 7 maps, 84 vectors), and
the per-map probabilities recomputed from each cell's frozen model files
match its exported ones exactly (maximum |Δ| 0.0). The record holds
every cell's series P(A), per-pool-map four-way probabilities, flags
and frozen model sha256s, together with the captured vectors. It was
written at 2026-12-26T22:25:02Z, before the first fixture
(2027-01-11T05:00Z).

The common-sense flags follow tasks 158 and 160: **F1**, a side with at
most one established player (at least 20 tier-1 maps in 2026) is
favoured above 55% over a side with at least three; **F2**, a
cold-v-cold fixture has P(A) above 0.75 or below 0.25; **F3**, any
standardised feature has |z| > 4 on a pool map. **No flag fires for any
of the 12 cells**; the largest |z| is 2.51. MIBR's pre-debut roster
entry is empty, so its latest 2026 lineup is used for F1.

| Cell | T | Slate min / max / mean \|P − 0.5\| | LEVIATÁN v MIBR | Favourite flips vs live |
|---|---|---|---|---|
| `l1p0_oofall` (BASE, live) | 0.6638 | 0.0057 / 0.0861 / 0.0390 | 0.5720 | none |
| **`l0p1_last2` (`c*`)** | 1.1177 | 0.0004 / 0.1236 / 0.0400 | 0.5720 | 800951, 801908 |
| `l0p3_last2` | 0.8181 | 0.0011 / 0.0979 / 0.0443 | 0.5859 | 801908 |
| `l1p0_last2` | 0.5033 | 0.0021 / 0.1076 / 0.0486 | 0.5997 | none |
| `l1p0_shrunk` | 0.7371 | 0.0068 / 0.0793 / 0.0360 | 0.5632 | none |
| `l0p3_shrunk` | 1.3034 | 0.0057 / 0.0682 / 0.0310 | 0.5478 | none |
| `l0p1_shrunk` | 1.9739 | 0.0030 / 0.0782 / 0.0260 | 0.5335 | none |

No cell puts any fixture above 0.75 or below 0.25. Under `c*` the slate
is barely sharper than live (mean |P − 0.5| 0.0400 against 0.0390), and
its two favourite flips are fixtures it places within 0.003 of 0.5. The
record is a local task-164 artifact (table sha256 `96a689e2…`; captured
vectors sha256 `9fb5aeb1…`).

*Prospective checks* (pre-registered with the study; they use only the
frozen record, applied to the same inputs for every cell):

- **PC-1, week-one read (descriptive).** From 2027-01-16, once the last
  frozen fixture (801942, 2027-01-15T18:00Z) has a result. Population:
  the played maps of the 12 fixtures, forfeits and unplayed maps
  excluded. Metrics: paired map four-way log loss from the frozen
  per-pool-map probabilities, looked up by map name, against frozen
  BASE, and series binary log loss on the 12 series; 10 000-draw
  match-cluster bootstrap, seed 2026 + 20. For `c*` a point Δ > 0
  raises a non-blocking contradiction flag. About 12 matches and 30
  maps give it no power.
- **PC-2, Kickoff-end read.** About mid-February 2027, once every
  Kickoff 2027 match forecast on the site is complete. Population:
  every played map of every Kickoff 2027 fixture with a live
  forecast-log entry. For each match, the last live refresh whose as-of
  precedes `scheduled_at` is replayed in a replica with the same vector
  capture, and frozen BASE and frozen `c*` are scored on the identical
  vectors. Primary endpoint: paired map four-way log-loss Δ = `c*` −
  BASE (both frozen), 10 000-draw match-cluster bootstrap, seed
  2026 + 21. Secondary: `c*` against live as served, if live was
  retrained during the Kickoff; the `c*` slope [CI]; sharpness. About
  120 matches and 300 maps give SE ≈ 0.004-0.005, which is
  non-contradiction evidence, not proof.
- **Confirmation rule.** CONFIRMED iff the PC-2 Δ point is ≤ 0 and the
  `c*` slope CI high is ≥ 1 (not significantly over-sharp); otherwise
  NOT CONFIRMED. The rule applies only to a
  `candidate_for_prospective_check` verdict. Under the BASE verdict,
  PC-2 is descriptive for `c_raw` and the λ = 1 selectable cells
  (`l1p0_last2`, `l1p0_shrunk`) and carries no confirmation claim. Only
  CONFIRMED plus an explicit maintainer decision could open a live
  change, as a separate task with a retrain and the normal promotion
  gate.

*The `l0p1_last2` shadow (M56c, task 165).* Following the maintainer's
decision of 2026-12-26, a retrained shadow of `c*` runs beside the
era_d00 shadow of §10.8 through Kickoff 2027. It is the `m56_l2_0p1`
form with the last-two-fold temperature, retrained on the live `world`
corpus with the live feature set and map-scope policy, in lock-step with
the live model. Both arms are scored on every pool map of every listed
fixture, and the shadow never reaches the site (operations in §14.3m).

- **A different object from the frozen record.** The shadow is
  retrained whenever live is, so its forecasts drift away from the
  frozen `l0p1_last2`. It can feed at most PC-2's secondary "`c*`
  against live as served" line; the frozen task-164 record stays the
  primary endpoint. Neither PC-2 nor the shadow is a confirmation.
- **Pre-registered descriptive read** (written 2026-12-26, before any
  2027 data; constants in
  `drivers.shadow_era.PREREGISTERED_READ_L0P1_LAST2`).
  Window: fixtures whose event name contains "Kickoff" and that are
  scheduled in 2027, read after every Kickoff 2027 match is played. Each
  log contributes its last entry with `as_of < scheduled_at`. Primary:
  Δ = mean map log loss of `l0p1_last2` minus live. Secondary:
  `l0p1_last2` minus era_d00, map RPS, calibration slope, sharpness and
  the temperature trajectory. Paired match-cluster bootstrap, 10 000
  draws, seed 2048, 95% percentile intervals.
- **Expectation.** Given the `t26_kickoff` result above, a shadow loss
  against live over the Kickoff would be unsurprising.
- **Temperature noise.** The shadow's T rests on about 2 × 175 maps per
  retrain. On the corpus of 2026-12-25 it is 1.1177 (all-rows T at the
  same λ: 2.8892); across the 56 CV windows the same procedure ranged
  from 0.83 to 2.06. T is therefore logged with every retrain.

*Summary.* The CV supports H-T for the `world_multi` model: fitting the
temperature on the two latest folds removes the CV flatness (slope
1.013) and lowers the loss by 0.002677. That gain does not clear the
strict bar, is indistinguishable from BASE on the late-season live-like
targets, and is reversed on the 2026 season opener, where the candidate
is significantly worse than BASE. The live model is unchanged, and the
candidate is followed only descriptively.

**Provenance and disclosure (task 164).** R3 and the R4 arms ran on the
launch commit `df6c2e8`, which R4 records as its `git_head`. R4 was
then written by the `report` subcommand with report-side verification
code at `a80f19b`. The three later commits (`ebfba98`, `7adf23a`,
`a80f19b`) changed only report-path checks: the BASE handling of the
R1 cross-check, date-only masks for the descriptive CV subsets, and the
basis check's treatment of the earlier failing-gate lists as required
rather than exact. No fit, score, pre-registered constant, grid or rule
changed after launch, and the selection and gate code is unchanged
since launch. The reports are local: R3
(`data/world_multi/temporal_policy_selection_m56b_temperature_procedure_2023_2025.json`,
sha256 `dd7cffb7…`) and R4
(`data/world_multi/calibration_procedure_study_m56b.json`, sha256
`dd0588ab…`). The Kickoff record is the local artifact named above.
Reproduction is in §14.3l.

### 11.9 Next steps

The calibration-procedure follow-up of §11.8 is complete; what remains
are prospective reads, none of which computes a 2027 loss before its
date.

- **PC-1** from 2027-01-16 and **PC-2** after the Kickoff, about
  mid-February 2027 (§11.8). Both are descriptive under the BASE
  verdict.
- **`l0p1_last2` shadow read** after every Kickoff 2027 match is played
  (§11.8, §14.3m).
- **Kickoff 2027 λ table.** Read the saved task-162 table against the
  first Kickoff results from 2027-01-11 (§14.3k).
- **Shadow read.** The era_d00 comparison of §10.8.
- **Prior-aware metrics.** Make the per-map and series evaluation drivers
  score with the served cold-start priors (§6.12).
- Any change to the live model remains a separate maintainer decision.

---

## 12. Limitations and negative results

The limitations are stated up front rather than buried, because at this
data scale they govern how every number above should be read. The negative
results follow them: a results document that reports only what worked is
not reporting.

### 12.1 Limitations

1. **The held-out sets are small.** The live split has 197 maps and 66
   best-of-three series; the standard error of the series match accuracy
   is **0.058** (5.8 percentage points), and the summary carries no paired
   interval for the model-versus-baseline comparisons of §6.12 and §8.2,
   so those are directional. The development split was smaller still (35
   maps and 15 series, a match-accuracy standard error of roughly 11
   percentage points). The scale-up decisions of §6.7-§6.11 rest on 1,080
   maps but only 119 cross-region maps.
2. **The model's probabilities are compressed.** Map-level sharpness is
   about 0.04, and no Kickoff 2027 fixture is above 0.75 or below 0.25.
   The multi-year analogue is significantly too flat on CV, while the
   live model's own calibration is unresolved at its sample size (§11).
   The development model's held-out binary P(A) spanned only 0.410 to
   0.520, and the sweep under-confidence of section 8.4 is the same fact
   seen from another angle.
3. **Parameters against rows.** The live model fits 14 coefficients, 3
   thresholds and a temperature on 1,071 training maps (v1: 13
   coefficients on 209). The overfitting risk is stated, not assumed
   away: every feature is standardised, every CV curve is reported, and a
   feature indistinguishable from zero is named as such (section 12.4).
4. **One live season; 2027 is the true test.** The live corpus covers one
   season, and its scale-up choices were selected on 2026 data. The
   multi-season research corpus measures season-boundary effects on CV and
   in one holdout (§10), but only 2027 results test the served model out
   of sample. Region strength is learned from qualified teams' cross-region
   maps (100 maps / 39 matches by 2026-09-24), so it estimates the gap
   between qualified teams (§6.8).
5. **Overtime is sparse**, at 131 of 1,268 live maps (29 of 244 in v1, 3
   in the v1 test split), so per-category overtime calibration rests on
   small counts.
6. **`B-regulation` ECE of 0.237 remains open** on the development corpus
   (section 12.3), and the per-category reliability analysis has not been
   repeated at scale.
7. **The cross-validated shrinkage for map win rate is not the deployed one**
   (section 5.2).
8. **Fixture event names must parse.** `export_predictions` passes each
   fixture's `event` through as `predict()`'s `event_name`, which appends a
   placeholder pending match row when no same-date row involves either
   team, so genuinely future fixtures predict end to end (the placeholder
   is dated exactly as-of and is invisible to every strict `<` history
   feature). `event_stage` accepts `Stage N` names, Kickoff names, the
   international Masters and Champions names and the 2023 event names
   (§14.1); any other name raises `ValueError`, and that fixture fails
   under the per-fixture exclusion policy rather than receiving a
   fallback.
9. **Per-fixture export cost is high.** On the development model a
   fixture took a measured **104.1 s** at the default knobs of 30 samples
   and a top-10 listing, of which 52.6% was the Stage-3 marginalisation and
   32.3% ranked-entry construction; twenty fixtures projected to roughly
   35 minutes.
10. **Research harnesses use flat priors.** Every CV family of §10 and §11
    scores with flat cold-start priors, while the served model and the
    curated held-out summary (§6.12) use in-corpus priors. The
    interactions of the research candidates with the live priors are
    therefore unmeasured.

The pre-registered expectation for any scale-up, written down *before* the
ablation that would test it: more data should most help the shrinkage
estimators, taking 5 or 6 games per team-map cell up to 15 or 20, along with
Elo convergence and the statistical power of the proportional-odds test. It
should least help head-to-head, since pairs still meet rarely. And it may
actively **hurt** if non-stationarity across map-pool rotations, agent releases
and league restructuring outweighs the sample gain. The outcome was mixed:
all-region training helped EMEA predictions on the scope ablation of §6.11 (Δ
−0.0347, 95% CI [−0.0659, −0.0061]), while multi-season training and
multi-season features did not improve the live form (§10, §11).

### 12.2 The hurdle model, built as a fallback, never triggered

A three-component hurdle model, comprising `P(OT)`, `P(A | regulation)` and
`P(A | OT)` with the overtime-conditional pinned near 0.5, was specified as the
fallback if the proportional-odds restriction failed. Its sole trigger condition
was the diagnostic finding a violation. The diagnostic found none, with a
sign-instability count of 0 and BIC of 513.84 against 630.57 at the time of the
test, and the granularity gate independently confirmed that granularity costs
nothing. It is **abandoned, not deferred**, with the reopening condition
recorded, since a feature-set change can flip the diagnostic.

### 12.3 The feature expansion that regressed, and the pruning that fixed it

On the development corpus, a later phase added four features, taking the vector
from 11 to 15. On the point metrics this looked like a straightforward win,
with RPS improving from 0.7238 to 0.7175 and log loss from 0.9815 to 0.9766.
But the post-feature diagnostic gate, which re-runs three *existing*
diagnostics unchanged, **tripped**.

| Diagnostic | Before, 11 features | After, 15 features | Verdict |
|---|---|---|---|
| Proportional odds | `holds` | **`violated`**, sign-instability count 2 | trip |
| Granularity | `viable`, gap 0.0 | `viable`, gap 0.029 | pass |
| `B-regulation` ECE | 0.183 | **0.237** | trip |
| `A-regulation` ECE | 0.130 | **0.169** | trip |

The diagnosis was that both sign-unstable features were near-zero, with absolute
coefficients under 0.007, *and* sign-flipped across cutpoints. They were
`defense_side_win_rate_diff` at -0.007 and `close_map_freq_diff` at +0.001. BIC
still favoured the ordinal form, at 532.8 against 692.3, so this was a mechanical
trip rather than a substantive break of the shared-coefficient assumption.

The fix was surgical, not a rollback: **drop those two features, taking the
vector from 15 to 13**, keeping the three that earned their place. Note what was
dropped. `close_map_freq_diff` was a *pre-existing* feature, not one of the new
four, and the defence-side cross-validated constant of 500.0 became unwired,
though it is retained and documented in `features/side_win_rate.py`. After
pruning, retraining and re-fitting temperature:

| Diagnostic | 11 features | 15 features | **13 features, shipped** |
|---|---|---|---|
| RPS | 0.7238 | 0.7175 | **0.7172** |
| Log loss | 0.9815 | 0.9766 | **0.9763** |
| Marginal accuracy | 0.543 | 0.543 | **0.543** |
| Proportional-odds verdict | `holds` | `violated` | **`holds`**, BIC 522.2 against 660.4 |
| Granularity verdict | `viable` | `viable` | **`viable`** |
| `A-regulation` ECE | 0.130 | 0.169 | **0.127**, recovered |
| `B-regulation` ECE | 0.183 | 0.237 | **0.237**, not recovered |

The final verdict was **go, with a caveat**. Three of four gates recovered.
`B-regulation` ECE did not, and it ships as a named open item rather than a
closed one.

### 12.4 A dead coefficient, reported as dead

`roster_decay_diff` fits to **exactly 0.0000** and is reported as such in the
coefficient report rather than quietly retained, in the development fit and
in the live fit alike (§5.5). Within a single season rosters do not change, so
the feature has no variance. It is kept in the vector because the frozen
feature order would otherwise change. The multi-season churn features that
could make roster change estimable were tested on 2023-2025 and not
selected (§10.5).

### 12.5 The veto machinery outruns the model that consumes it

The near-zero stage-isolation gap of section 8.3 is a negative result about
Stage 2, not a positive one about Stage 1. The veto is modelled in detail,
exactly enumerated to 5,040 sequences, and ranked, and it barely moves the series
prediction, because the Stage-2 model is predominantly a team-strength model. The
exported artifact makes this visible rather than hiding it: on the development
model, a typical fixture's
map-leverage table shows per-map swings of **0.0005** in `P(A wins series)`. The
product decision that follows is a design constraint, not a bug fix. When no map
has meaningful swing, the interface must *say so*. "The veto has little effect
here" is informative, whereas an interface that manufactures drama on every match
is dishonest.

### 12.6 Negative results at scale

The scale-up and research programme added further negative results, each
reported with its numbers in the section cited:

- **Opponent-adjusted inputs (M48b, §6.9).** No residualised arm passed
  the pre-registered rule; the closest was worse than the live form on
  cross-region log loss (+0.001156).
- **Cross-region scale correction (M48c, §6.10).** The compressed
  cross-region scale is real (calibration slope 3.226), but no correction
  cleared the rule; the separate cross-region temperature failed only the
  superiority criterion.
- **Temporal decay and season-boundary Elo (§10.2).** Every candidate was
  worse than BASE.
- **Roster churn, churn-scaled Elo and player continuity (§10.5).** All
  three families chose BASE.
- **The 2026 holdout after the rest-gap fix (§10.4).** The descriptive
  rerun fell from pass to `fail_inconclusive`.
- **L2 strength and multi-year training corpus (§11.4).** Both families
  chose BASE.
- **Calibration procedure (M56b, §11.8).** A temperature fitted on the
  two latest folds removed the CV flatness but missed the strict bar,
  and it was significantly worse than BASE on the 2026 Kickoff analogue;
  the verdict was BASE.

---

