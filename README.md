# A veto-aware, four-way model of VALORANT Champions Tour match outcomes

*Conditional-logit veto, proportional-odds map outcome and exact series
aggregation, with a record of every evaluation from the first baseline
to the three models in service.*

Snapshot: as of 2027-01-01; live `model_version` `64a4c48…`; shadow
forecasts logged from 2026-12-24T20:34:16 to 2027-01-01T07:47:32.

## Abstract

Most esports match predictors report a single number, the probability
that team A wins. A VALORANT series has more structure than that: its
maps are chosen by an adversarial ban-and-pick veto, and each map ends
either in regulation or in overtime. We model both. Stage 1 predicts the
veto as a sequence of conditional-logit choices over a shrinking set of
maps. Stage 2 predicts an ordered four-way outcome per map (A in
regulation, A in overtime, B in overtime, B in regulation) with a
proportional-odds logit on fourteen features, most of them opponent
differences, and a one-parameter temperature. Stage 3 turns per-map
probabilities into an exact scoreline distribution and averages it over
vetoes. The architecture was developed on 98 matches of one league,
where the four-way output cost nothing against a directly trained binary
model. The live model is built from all four 2026 leagues and three
international events (502 matches, 1,268 maps, of which 1,071 form the
training split). On a chronological held-out split of 197 maps it
improves on a shrunk win-rate baseline in log loss (0.9248 against
0.9317) and ranked probability score (0.7318 against 0.7428), as point
estimates without a paired interval. A pre-registered research programme
on a 2023–2026 corpus found that almost no multi-season signal improves
the model, and that the multi-year analogue of the live form is too flat
(calibration slope 1.65, 95% CI [1.23, 2.07]). Two variants, one with an
era-scoped map win rate and one with a weaker penalty and a late-fold
temperature, run as shadows beside the live model. We report every
existing evaluation of the three models, including a common,
descriptive scoring on the 197-map split. None has yet been scored on
2027 outcomes.

## 1. Introduction

A forecast for a professional VALORANT match is useful to the extent
that it is calibrated and that it describes how the series is likely to
unfold. A single match-win probability discards two quantities that the
sport makes observable. The first is *which maps are played*. Before a
series, the teams alternately ban and pick maps from a seven-map pool,
removing maps they are weak on and choosing maps they are strong on. A
forecast that ignores this veto implicitly averages over maps that will
not be played. The second is *how decisively each map is won*. A map is
played to 13 rounds, with overtime from 12–12, so a narrow overtime win
and a regulation win are different outcomes, and the four categories
from decisive A to decisive B form an ordinal scale.

We factorise a series forecast into three stages that mirror how a
series is decided: a veto model, a per-map outcome model and an exact
aggregator. The output for a best-of-three is a distribution over the
scorelines 2–0, 2–1, 1–2 and 0–2, from which the binary match-win
probability follows by marginalisation, so nothing is lost relative to a
conventional predictor. Because Stage 1 yields a distribution over veto
sequences and each sequence carries its own conditional series result,
the model can also say that one team is favoured overall while the other
is favoured under a particular veto.

The contributions are as follows.

- A three-stage factorisation in which everything that can be computed
  exactly is: the 5,040 veto sequences of a seven-map pool are ranked by
  exact enumeration, and the series recursion is closed-form.
- Evidence that four-way granularity is free. On the development corpus
  the marginalised ordinal model matched a logit trained on the binary
  target, and the result held on the all-region corpus (§6.1).
- An evaluation discipline suited to small samples: chronological
  splits, a strict as-of feature contract, a paired match-cluster
  bootstrap, pre-registered selection rules, and explicit labels for
  descriptive and post hoc results (§5).
- A record of negative results, which outnumber the positive ones
  (§6.3, §8).
- A side-by-side account of the three models in service, with every
  existing evaluation of each and a plain statement of what has not been
  measured (§6.4).

The findings are modest: small gains over simple baselines, reported
as point estimates; almost no benefit from multi-season information; and
probabilities that are demonstrably too flat for the multi-year
analogue, while the live model's calibration cannot be decided at its
sample size. TR section numbers refer to the archived technical report
(Companion documents), the long-form record of every study cited.

## 2. Background

**Ratings.** The Elo system [1] keeps one strength number per
competitor and moves it after each game by a fixed step times the
difference between the result and its expectation. It is the standard
baseline for paired competition and appears here as one feature among
fourteen, alongside a region-strength term estimated by a ridge-penalised
Bradley–Terry model [2, 3].

**Ordinal regression.** For an outcome with ordered categories, the
proportional-odds model [4] places one linear predictor on a latent
scale and cuts it with ordered thresholds. All categories share one
coefficient vector, which is the restriction that the model's main
diagnostic tests (§6.1).

**Discrete choice.** The conditional logit [5] gives the probability of
choosing an alternative as a softmax of alternative-specific scores over
the set that is still available. A veto step is exactly such a choice.

**Scoring rules.** A proper scoring rule is minimised in expectation by
the true distribution [6]. We use the multi-class log loss, the Brier
score [7] and the ranked probability score (RPS) [8], which penalises a
miss into an adjacent category less than a miss into a distant one and
is therefore natural for ordered outcomes.

**Calibration.** A forecaster is calibrated if events given probability
*p* happen with frequency *p*. The calibration slope [9] summarises
miscalibration of a binary forecast: regressing outcomes on the forecast
logit gives a slope of 1 when calibrated, above 1 when forecasts are too
close to one half, and below 1 when they are too extreme. Temperature
scaling [10] corrects the spread of a fitted model by dividing its latent
score by one scalar fitted on held-out likelihood. Intervals throughout
come from the bootstrap [11].

## 3. Data

All data come from vlr.gg, the public results site of the professional
scene, parsed from server-rendered pages. A match record holds the two
teams, the series format, the veto log, each map's score and side split,
and per-player statistics. Table 1 lists the corpora. The architecture
was developed on a deliberately narrow corpus of one league and one
season, because the first question was whether the four-way output
specification survives at small scale. The data were then widened across
regions for the live model, across seasons for research only, and into
second-tier competition as input to the cold-start prior only.

**Table 1.** Corpora. Counts are completed matches and played maps.

| Corpus | Coverage | Matches / maps | Role |
|---|---|---|---|
| `v1` | 2026 EMEA Stage 1 and Stage 2 | 98 / 244 | development snapshot (§6.1) |
| `v2` | EMEA Stage 1 and Stage 2, 2024–2026 | 258 / 648 | multi-season EMEA check |
| `world2026` | the 11 live events, frozen copy | 502 / 1,268 | scale-up experiments |
| `world` | 2026 Stage 1 and 2 of four leagues, Masters Santiago and London, Champions | 502 / 1,268 | live training corpus |
| `world_multi` | 55 events, 2023–2026, Kickoffs included | 1,885 / 4,794 | research corpus (§6.3, §7) |
| `tier2` | 73 Challengers, Ascension and qualifier events | 3,399 / 7,519 | cold-start prior input only |

**Labels.** Each played map is labelled A-regulation, A-overtime,
B-overtime or B-regulation, with A the team listed first. Overtime is
rare: 131 of the 1,268 live maps, a rate of 0.1033, and 0.1097 on
`world_multi`. This sparsity shapes the design: overtime-specific
estimators are heavily shrunk, and class reweighting is rejected because
it buys accuracy by distorting the base rate that a calibrated forecast
must respect. Score parsing validates every map (the winner reaches 13;
12–12 implies overtime; overtime ends on a two-round margin) and fails
loudly rather than caching a malformed result (TR §3.4).

**Veto structure.** A best-of-three veto over seven maps runs ban, ban,
pick, pick, ban, ban, and the last map is the forced decider; a
best-of-five runs ban, ban, then four picks and the decider. The acting
team normally alternates. The exception is a best-of-five grand final,
where the upper-bracket team acts in the order A A A B A B; all 11 grand
finals in `world2026` follow it.

**As-of contract.** Every feature is computed through one as-of
interface that admits only rows dated strictly before the match, and a
test enforces the boundary. Standardisation is a second leakage boundary:
feature means and deviations are fitted on the training design matrix
only.

**Identities and cold start.** A team's history follows its players, not
its page on the source site. A side continues an identity when at least
three of its five first-map players overlap that identity's last roster,
and otherwise founds a new one; the same rule runs before a team's first
match of a season, so a rebuilt roster starts fresh (TR §3.5–§3.6). A new
or rebuilt team receives a player-based starting rating rather than the
flat 1500 (§4.4); this is the only use of the second-tier corpus.

## 4. Method

### 4.1 Formulation

For a match between teams A and B with format Bo3 or Bo5, a map pool
and an as-of time, the model outputs (i) for each pool map, a four-way
distribution over the ordered categories; (ii) a distribution over full
veto sequences; and (iii) a scoreline distribution for the series.
Figure 1 shows the factorisation.

**Figure 1.** The three-stage factorisation.

```
Match (A, B, Bo3/Bo5, map pool, as-of time)
   |
   v
Stage 1  veto model: conditional logit per step over remaining maps
         ban and pick coefficient vectors; forced decider
         -> distribution over 7! = 5,040 veto sequences
   |
   v
Stage 2  map model: proportional-odds logit, 14 features, temperature
         -> four-way distribution per played map
         -> collapsed to P(A wins map) for aggregation
   |
   v
Stage 3  exact recursion over (A wins, B wins, map index)
         averaged over veto sequences by their probability
         -> scoreline distribution (Bo3: 4 outcomes, Bo5: 6)
```

### 4.2 Stage 2: ordinal logit with temperature

Let *x* be the standardised feature vector of a map. Team features are
A-minus-B differences, so one coefficient vector applies whichever team
is listed first. With categories *Y* = 0 (A
regulation) to 3 (B regulation), the served cumulative probabilities
are

$$
P(Y \le j - 1 \mid x) = \sigma\!\left(\theta_j + \frac{x^\top \beta}{T}\right),
\qquad j = 1, 2, 3,
$$

with ordered thresholds θ and temperature *T*. The coefficients and
thresholds are fitted at *T* = 1 by L2-penalised maximum likelihood [3]
with penalty weight λ, using gradient descent with an Armijo line search
implemented in the repository. *T* is then fitted on out-of-fold rows:
walk-forward folds inside the training window each predict the next
block of matches, and *T* minimises the negative log-likelihood of those
predictions over a grid from 0.05 to 20. *T* < 1 sharpens the fitted
model and *T* > 1 flattens it. Thresholds are not refitted, so the
A-versus-B boundary θ₂ + *x*ᵀβ/*T* = 0 moves with *T* and can in
principle flip a near-even map; on the development test split it
changed no decision.

### 4.3 Features

Table 2 lists the fourteen features. The first thirteen form the
development set; `region_strength_diff` was added for the all-region
model (§6.1). Rate estimators are partial-pooling Beta posteriors,

$$
\hat r = \frac{w + k\,p_0}{n + k},
$$

for *w* successes in *n* trials shrunk towards a prior mean *p*₀ with
strength *k*. Strengths are cross-validated where the data support it
and fixed as named constants otherwise. For the map win rate, CV loss
fell monotonically to the edge of the grid {1, …, 100} but was flat to
within 0.01 between 10 and 100, and the served value is *k* = 10
(TR §5.2). Missing values are neutralised per side before differencing:
a side with no qualifying history contributes the estimator's prior
value, never a partial difference against the other side.

**Table 2.** Features. All but rows 4 and 8, which describe the match,
are A-minus-B differences.

| # | Feature | Estimator |
|---|---|---|
| 1 | `map_win_rate_diff` | shrunk per-map win rate, *k* = 10 |
| 2 | `elo_differential` | map-by-map Elo, K = 32, cold-start prior for new teams |
| 3 | `ot_rate_diff` | overtime rate, heavily shrunk (*k* = 1000) |
| 4 | `map_round_margin_variance` | historical round-margin variance on the map |
| 5 | `acs_form_diff` | recency-weighted combat score, last 10 maps |
| 6 | `rating_form_diff` | recency-weighted player rating, last 10 maps |
| 7 | `h2h_win_rate_centered` | shrunk head-to-head rate (*k* = 20) |
| 8 | `event_stage` | stage of the event |
| 9 | `days_since_diff` | rest gap: 0 if either side is unseen, else each side capped at 30 days |
| 10 | `roster_decay_diff` | roster-change flag with 14-day half-life |
| 11 | `attack_side_win_rate_diff` | two-level shrunk attack-round win rate |
| 12 | `signed_margin_diff` | shrunk mean signed round margin |
| 13 | `first_blood_diff` | shrunk first-kill share |
| 14 | `region_strength_diff` | as-of region-strength offset difference (0 within a region) |

Three features read round-level data: side-specific round win rates,
signed round margins and first kills. They raise resolution rather than
sample size, replacing a one-bit map result with about 24 round-level
observations per map.

`region_strength_diff` is the difference of region offsets
θ<sub>r</sub> = *a*<sub>r</sub> + *b*<sub>r,y</sub> from a ridge
Bradley–Terry fit on cross-region maps dated before the match, with an
all-time offset of prior scale 160 Elo points and a season deviation of
prior scale 120. Cross-region pairs exist only between teams qualified
for international events, so θ measures the gap between qualified teams;
its coefficient is learned, so a mis-scaled θ is rescaled by the data.

### 4.4 Cold-start prior and cold-side imputation

A team whose first completed map falls on or after 2026-07-01 receives a
starting Elo computed from data strictly before its debut. A starter
whose last team was a league team is valued at that team's Elo; one
whose last team was in the second tier is valued at the region's anchor
plus half of that team's second-tier rating gap. The team prior shrinks
the mean of *n* valued starters towards the region anchor with weight
*n*/(*n* + 5) and is clipped to 200 points either side of the anchor
(TR §3.8). A prior alone would move only the Elo column while the team's
other strength features sat at the league average. Cold-side imputation
therefore shifts six strength features (rows 1, 5, 6, 11, 12 and 13 of
Table 2) by *s*<sub>j</sub> times the prior offset difference, where
*s*<sub>j</sub> is a frozen, label-free regression slope of feature *j*
on the Elo difference. With flat priors the rule is a no-op. The served
model is trained, gated and scored with the same 15 in-corpus priors.

### 4.5 Stage 1: veto model

Each veto step is a conditional-logit choice among the maps still in the
pool,

$$
P(m \mid \mathcal{R}) =
\frac{\exp(z_m^\top \gamma)}{\sum_{m' \in \mathcal{R}} \exp(z_{m'}^\top \gamma)},
$$

where 𝓡 is the remaining set and *z*<sub>m</sub> describes map *m*
from the acting team's viewpoint: its specialisation on the map, its own
and its opponent's map win rates, the map's overtime rate and its
round-margin variance. Bans and picks have separate coefficient vectors,
and the forced decider is excluded from the likelihood because it is not
a choice. Maps are scored by features, never by identity. In the
development fit, specialisation dominates both models with opposite
signs (−0.1035 in the ban model, +0.1671 in the pick model): teams
protect the maps they specialise on and pick them when they can.

### 4.6 Stage 3: exact aggregation

Each map's four-way distribution is collapsed to *p*<sub>i</sub> =
*P*(A wins map *i*). For a fixed veto sequence the scoreline distribution
follows from the recursion

$$
f(a, b, i) = p_i\, f(a{+}1, b, i{+}1) + (1 - p_i)\, f(a, b{+}1, i{+}1),
$$

over wins *a*, *b* and map index *i*, terminated when either side
reaches the required number of wins. The recursion is exact and shared by
all series lengths. A sequence's probability is the product of its
per-step conditional-logit probabilities, so the veto ranking is
enumerated exactly; only the veto-marginal series forecast is estimated
by ancestral sampling of sequences, because a full Stage-2 pass over
every sequence is not worth its cost.

### 4.7 The three models in service

Three map models share Stages 1 and 3, the feature set, the training
split and the cold-start priors. They differ only in how one feature is
computed, in the penalty and in the temperature procedure (Table 3).

- **Live** (`m48_sep_wide`). The served model: λ = 1.0, one out-of-fold
  temperature fitted on all out-of-fold rows.
- **era_d00.** The live form with an era-scoped map win rate: maps from
  earlier map-pool eras receive weight 0 in `map_win_rate_diff`, so only
  the current era counts. It is the one candidate selected by the
  multi-season research programme (§6.3).
- **l0p1_last2.** λ = 0.1 with the temperature fitted only on the
  out-of-fold rows of the last two walk-forward folds, whose fold models
  saw the most data. It is the candidate of the calibration-procedure
  study (§7).

Both shadows are retrained in lock-step with the live model and scored on
every pool map of every listed fixture from the same run; neither is
served. The era_d00 and live temperatures coincide because *T* is
chosen from a fixed grid and the two fits are nearly identical; their
thresholds and coefficients differ slightly (Table 8).

**Table 3.** Model cards at the snapshot.

| | Live | era_d00 | l0p1_last2 |
|---|---|---|---|
| Form; L2 λ | `m48_sep_wide`; 1.0 | `m48_sep_wide`; 1.0 | `m56_l2_0p1`; 0.1 |
| Map win-rate scope | all history | current era only (discount 0) | all history |
| Temperature procedure | all out-of-fold rows | all out-of-fold rows | last two folds |
| T (out-of-fold rows) | 0.6638 (897) | 0.6638 (897) | 1.1177 (351) |
| T if fitted on all rows | 0.6638 | 0.6638 | 2.8892 |
| Training maps; priors | 1,071; 15 | 1,071; 15 | 1,071; 15 |
| Iterations; final loss | 78; 1.0334 | 89; 1.0333 | 118; 1.0257 |
| Trained at | 2026-12-25T11:27:02 | 2026-12-25T11:28:53 | 2026-12-27T01:55:57 |
| Identifier | `model_version` `64a4c48…` | ordinal `d12e8343…` | ordinal `1ef757e3…` |

## 5. Evaluation protocol

**Chronological split.** The latest 15% of matches are held out, split
by match so that maps of one series never straddle the boundary. On
`world` this gives 427 training and 75 test matches, or 1,071 training
and 197 test maps, with test matches from 2026-08-22. Out-of-fold
calibration rows come from walk-forward folds inside the training window:
the live temperature uses 897 rows from 355 of the 427 training matches,
the other 72 being warm-up matches with no earlier fold to predict them.
On `v1` the split was 209 training and 35 test maps.

**Metrics.** The headline metric is the four-way RPS, with multi-class
log loss as the strictly proper reference, marginal binary accuracy for
comparability with conventional predictors, and the calibration slope
and sharpness for spread. Sharpness is the mean |*p*<sub>A</sub> − 0.5|
of the map-win probability. Veto steps are scored by cross-entropy and
top-1 and top-3 accuracy against a most-frequently-played baseline.

**Research protocols.** Three larger protocols serve model-form research.
The decisive multi-year cross-validation truncates `world_multi` before
2026, keeps 2023 as warm-up, and refits weekly from 2024-01-01. Its 56
windows give a validation set *V* of 2,376 maps from 932 matches, scored
by the temperature arm's four-way log loss. The 2026 season holdout
scores all 1,588 maps of 2026 with weekly walk-forward refits; after it
was run, all later analyses of 2026 data are descriptive. A weekly
region-split harness on `world2026` (22 windows, 1,080 maps, 119 of them
cross-region) served the scale-up decisions, which are therefore
selected on 2026 data. All three use flat cold-start priors, so the
research BASE is the live form's analogue on another corpus, not the
served model.

**Inference.** Every interval comes from a paired match-cluster
bootstrap [11]: matches are resampled with replacement, all maps of a
match move together, the same draws apply to both arms, and Δ =
candidate − reference is reported with a 95% percentile interval from
10,000 draws, seeded at 2026 or a fixed offset from it, except for 2,000
draws with other seeds in the `world2026` experiments (Table 4) and seed
2036 for the pooled cold-side rows. Comparisons without an interval are
reported as point estimates. The standard error is derived from the
interval as (high − low)/(2 · 1.959964). A negative Δ in a loss favours
the candidate. We call a difference *directional* when its interval
covers zero.

**Decision rules.** Within a pre-registered candidate family the
*one-SE rule* selects the lowest-loss candidate only if it beats BASE by
more than one standard error, and otherwise keeps BASE. It is a screen,
not proof of superiority. Holdout, shadow and adoption decisions require
*strict superiority*: the upper end of the 95% interval below zero,
together with a non-worse secondary metric. Grids, rules and follow-up
triggers are fixed before a run, and every later change is disclosed.

**Promotion gate.** The live model is retrained daily when new results
exist. A candidate replaces the served model only if, on the 197-map
test split, neither its paired per-map log-loss difference nor its RPS
difference against the served model exceeds max(floor, 2·SE), with
floors of 0.01 and 0.005. The gate protects against regressions; it is
not a test of improvement.

## 6. Results

### 6.1 Development history

Table 4 traces the model from the first baselines to the current
shadows. The development phase asked whether the output specification
holds at small scale. The ordinal model beat the four-way baseline and
the constant base rate, and a multinomial model with 42 free parameters
against the ordinal's 16 did worse on both proper scores. The
proportional-odds diagnostic found no sign-unstable coefficient, and the
*granularity gate* settled the project's go/no-go question: collapsed to
a binary winner, the four-way model was at least as well calibrated as a
logit trained on the binary target. A hurdle model built as the fallback
for a failed diagnostic was abandoned because its trigger never fired.

Two development results were negative. Four round-level features raised
the vector from 11 to 15 and improved point metrics, but tripped the
diagnostic gate. Pruning two near-zero, sign-unstable features gave the
13-feature model, which passed three of four gates; the per-category
calibration error for B-regulation (0.237 on 35 maps) was never
recovered and remains a named open item. And the ordinal temperature was
essentially 1 at this scale, changing held-out loss by less than 0.001;
it was kept for its mechanism.

The all-region phase fitted the model on 2026 data from every league. A
region offset helped cross-region maps, and a separate hierarchical
region-strength feature (`m48_sep_wide`) cleared every pre-registered
rule; residualised strength inputs and cross-region scale corrections did
not. At scale the proportional-odds diagnostic found one sign-unstable
feature whose instability was not material under bootstrap, and the
granularity gate again passed, and training on all regions beat
EMEA-only training on EMEA maps. The live model then gained the
cold-start prior, a corrected rest-gap rule and cold-side imputation.

**Table 4.** Development history. v1 rows use the 35-map development
test split; later rows name their protocol.

| Phase | Corpus, held-out | Comparison | Result | Verdict |
|---|---|---|---|---|
| Baselines and floors | `v1`, 35 maps | ordinal logit vs four-way baseline vs constant base rate | RPS 0.7172 vs 0.7317 vs 0.7403 | skill over floors |
| Model family | `v1`, 35 maps | multinomial (42 parameters) vs ordinal (16) | RPS 0.7211 vs 0.7172; BIC 660.44 vs 522.15; 0 of 13 sign-unstable | ordinal |
| Granularity gate | `v1`, 35 maps | marginalised ordinal vs direct binary logit, binary log loss | 0.6727 vs 0.6764 | viable |
| Temperature | `v1`, 165 out-of-fold rows | fitted T; held-out Δ log loss | T 1.0501; +0.00073 | kept as mechanism |
| Round-level features | `v1`, 35 maps | 11 → 15 → 13 features, RPS | 0.7238 → 0.7175 → 0.7172; 15 tripped the diagnostic | 13 shipped |
| Veto models | `v1`, 90 steps | conditional logit vs frequency baseline, cross-entropy | ban 1.3407 vs 1.6871; pick 1.4428 vs 2.6314 | learned models |
| Series | `v1`, 15 series | veto-marginalised vs flat scoreline, log loss | 1.3429 vs 1.3660 | two-stage |
| Temporal decay | `v2`, walk-forward | half-life grid vs no decay, mean fold log loss | 730 days better by 0.00015, SE 0.00132 | no decay (one-SE) |
| Region offset | `world2026`, 119 cross-region maps | offset vs none, cross-region Δ log loss | −0.003868 [−0.007326, −0.000614] | offset kept |
| Region strength | `world2026`, 119 cross-region maps | `m48_sep_wide` vs offset, Δ log loss | 0.9207 vs 0.9266, [−0.0109, −0.0013] | adopted |
| Scale gate and scope | `world2026`, 1,080 maps; scope on 194 EMEA maps | diagnostic, granularity gap; all-region vs EMEA-only Δ | 1 sign-unstable, not material; +0.00006; −0.0347 [−0.0659, −0.0061] | form confirmed |
| Live model | `world`, 197 maps | live vs four-way baseline, log loss | 0.9248 vs 0.9317 | served |
| Research and flatness | `world_multi`, 2,376 maps | see Tables 6 and 9 | one candidate per study | two shadows |

### 6.2 The live model on held-out data

Table 5 reports the served model on the 75 held-out matches. The map
model improves on the four-way baseline by 0.0110 in RPS and 0.0069 in
log loss, and its marginal accuracy is higher by 12 of 197 maps. The
learned veto models beat the frequency baseline on every metric; at this
scale the pick model also wins on top-1 accuracy, which it did not on
the development corpus (0.367 against 0.400). The veto-marginalised
series predictor beats the flat scoreline classifier on all three
metrics; its match-accuracy gain is 9 of 66 series, against a standard
error of 0.058 for the two-stage accuracy. No paired interval was
computed for these comparisons; they are reported as point estimates.
The scores use the same in-corpus priors as serving; scoring the same
coefficients with flat priors raises log loss by 0.000125.

**Table 5.** Live model on the held-out split. Map and series rows give
RPS, log loss and accuracy; veto rows give cross-entropy, top-1 and
top-3 accuracy.

| Component (held-out n) | Arm | RPS / CE | Log loss / top-1 | Accuracy / top-3 |
|---|---|---|---|---|
| Map (197 maps) | four-way baseline | 0.7428 | 0.9317 | 0.543 |
| Map (197 maps) | **live** | **0.7318** | **0.9248** | **0.604** |
| Ban (282 steps) | frequency baseline | 1.5383 | 0.277 | 0.730 |
| Ban (282 steps) | **conditional logit** | **1.3254** | **0.411** | **0.862** |
| Pick (168 steps) | frequency baseline | 1.5771 | 0.280 | 0.756 |
| Pick (168 steps) | **conditional logit** | **1.3290** | **0.411** | **0.845** |
| Series (66 Bo3) | flat scoreline | 0.6645 | 1.3783 | 0.530 |
| Series (66 Bo3) | **veto-marginalised** | **0.6373** | **1.3478** | **0.667** |

The veto machinery is better motivated than Stage 2 can exploit. On the
development corpus, scoring Stage 2 on the maps the sampler predicted
instead of the maps actually played changed RPS by −0.0014: getting the
veto wrong cost nothing, because the map model barely distinguishes maps
(TR §8.3). In the live fit `map_win_rate_diff` has the eighth-largest of
fourteen coefficients; the model is chiefly a team-strength model
(Table 8).

### 6.3 Research programme on the model form

After the live form was fixed on 2026 data, a research programme asked
whether multi-season information improves it (Table 6). Each
multi-season family was pre-registered and scored on the decisive CV
against the live form's analogue as BASE, and each was re-run after the
rest-gap correction; the post-fix results are shown. Decay of old maps
and every season-boundary Elo policy were worse than BASE in point loss.
Roster churn, churn-scaled Elo and player-level form all kept BASE. The
only selected candidate was era-scoped map shrinkage, era_d00, and its
margin was under 1.5 standard errors. era_d00 then passed the strict
rule on the pre-registered 2026 season holdout (walk-forward Δ
−0.000726 [−0.001385, −0.000076]). After that pass it was placed in a
pre-registered prospective comparison instead of being adopted. The
later re-run after the rest-gap correction is descriptive, because 2026
had already been spent: the log-loss and RPS point estimates still
favoured era_d00, but the walk-forward interval crossed zero and the
grade became `fail_inconclusive`.

The cold-start work is the exception: it changed the live model. The
player-based prior was adopted under a non-inferiority rule, and
cold-side imputation under five pre-registered criteria, with a clear
gain on the 133 pooled cold-side rows.

**Table 6.** Research programme. Δ is candidate minus BASE, four-way log
loss; ± is one SE; post-fix runs where re-run.

| Family (question) | Rule | Best candidate: Δ ± SE [95% CI] | Verdict |
|---|---|---|---|
| Half-life decay (down-weight old maps?) | one-SE | 730 days: +0.000414 ± 0.000134 | BASE |
| Season-boundary Elo (regress or boost?) | one-SE | `elo_r10`: +0.000118 ± 0.000039 | BASE |
| Era-aware map shrinkage (discount old eras?) | one-SE | era_d00: −0.000201 ± 0.000139 [−0.000475, +0.000069] | era_d00 selected |
| 2026 season holdout (does era_d00 transfer?) | strict | walk-forward −0.000629 ± 0.000349 [−0.001318, +0.000048] | `fail_inconclusive` (original run: pass) |
| Roster churn (off-season changes?) | one-SE | `churn_h060`: −0.000038 ± 0.000198 | BASE |
| Churn-scaled Elo | one-SE | `churn_elo_r025`: +0.000115 ± 0.000041 | BASE |
| Player continuity (player-level form?) | one-SE | `pc_all`: +0.000212 ± 0.000289 | BASE |
| Rest-gap correction (defect fix) | promotion gate | CV BASE −0.000672 ± 0.000561 | live |
| Cold-start prior (player-based start?) | non-inferiority | all maps −0.000214 [−0.000488, +0.000043] | live |
| Cold-side imputation (propagate the prior?) | five criteria | pooled cold rows −0.006993 [−0.012216, −0.002476] | live |
| L2 strength and training corpus (§7) | one-SE; four criteria | λ 10: −0.000194 ± 0.000278 | BASE |

Before the rest-gap correction, a side with no earlier match was given
zero days of rest while the other side kept its real gap, so in the
off-season a cold fixture produced values far outside the training
range. At its retrain the corrected rule moved the live
`days_since_diff` coefficient from +0.0335 to +0.0050. On the CV the
fixed BASE improved by −0.000672 ± 0.000561, almost entirely on rows the
fix did not touch, which points to a less distorted fit rather than
better predictions on the affected rows. No family changed its verdict.

### 6.4 The three models side by side

Only the `world` test split scores all three models on the same rows
(197 maps and 66 Bo3 series, paired against live). Other protocols
cover some of the models, so Table 7 collects every evaluation that
exists; cells are comparable only within a row.

**Table 7.** Evidence for the three models. Δ is model minus the row's
reference (live, or the live-form analogue BASE), four-way log loss
unless the row says otherwise, ± SE [95% CI]. "Not evaluated" means no
evaluation of that model exists under that protocol.

| Protocol | Quantity | Live | era_d00 | l0p1_last2 |
|---|---|---|---|---|
| `world` test split, 197 maps | log loss / RPS / accuracy | 0.9248 / 0.7318 / 0.604 | 0.9253 / 0.7325 / 0.589 | 0.9237 / 0.7292 / 0.579 |
| `world` test split | Δ vs live | reference | +0.000490 ± 0.000283 [−0.000082, +0.001027] | −0.001064 ± 0.002191 [−0.005370, +0.003218] |
| `world` test split | Δ RPS vs live | reference | +0.000679 ± 0.000366 [−0.000057, +0.001377] | −0.002543 ± 0.002860 [−0.008204, +0.003006] |
| `world` test split | slope [95% CI]; sharpness | 1.981 [0.577, 3.721]; 0.0393 | 1.922 [0.520, 3.649]; 0.0392 | 1.820 [0.575, 3.300]; 0.0450 |
| `world` test split, 66 Bo3 series | log loss / RPS; Δ log loss vs live | 1.3478 / 0.6373; reference | 1.3477 / 0.6373; −0.000181 ± 0.000390 [−0.000960, +0.000568] | 1.3408 / 0.6316; −0.007091 ± 0.005350 [−0.017386, +0.003585] |
| `world` out-of-fold calibration rows | NLL per row at T | 1.03634 (897 rows) | 1.03629 (897 rows) | 1.06148 (351 rows; not comparable) |
| Decisive CV, 2,376 maps (BASE 1.023576) | Δ vs BASE | BASE is the analogue | −0.000201 ± 0.000139 [−0.000475, +0.000069] | −0.002677 ± 0.001940 [−0.006501, +0.001103] |
| Decisive CV | slope [95% CI]; sharpness | BASE: 1.649 [1.230, 2.072]; 0.0393 | not evaluated | 1.013 [0.773, 1.266]; 0.0650 |
| 2026 holdout re-run, 1,588 maps (BASE 1.012144) | walk-forward Δ vs BASE | BASE is the analogue | −0.000629 ± 0.000349 [−0.001318, +0.000048] | not evaluated |
| 2026 holdout re-run, 1,588 maps (BASE 1.012546) | frozen-model Δ vs BASE | BASE is the analogue | −0.000705 ± 0.000273 [−0.001241, −0.000171] | not evaluated |
| 2026 holdout re-run, tail from 2026-08-19, 256 maps (BASE 0.950079) | one-window Δ vs BASE | BASE is the analogue | +0.000734 ± 0.000939 [−0.001158, +0.002525] | not evaluated |
| `t25_late`, 168 maps (BASE 1.077630) | Δ vs BASE | BASE is the analogue | not evaluated | +0.000094 ± 0.002438 [−0.004721, +0.004836] |
| `t25_kickoff`, 235 maps (BASE 1.026150) | Δ vs BASE | BASE is the analogue | not evaluated | +0.003092 ± 0.002912 [−0.002655, +0.008759] |
| `t26_kickoff`, 320 maps (BASE 1.030856) | Δ vs BASE | BASE is the analogue | not evaluated | **+0.007848 ± 0.003364 [+0.001400, +0.014585]** |
| Kickoff 2027 forecasts, 112 pool maps | sharpness; mean \|ΔP(A)\| vs live | 0.0252 | 0.0251; 0.0011 | 0.0273; 0.0154 |
| Kickoff 2027 forecasts | favourite differs from live | — | 1 of 112 maps | 16 of 112 maps |
| 2027 outcomes | scored evidence | none yet | none yet | none yet |

**Reading the rows.** On the `world` test split each shadow is scored
from its deployed artifacts, with its own map policy and temperature and
the served in-corpus priors; the l0p1_last2 loss, slope and sharpness
figures reproduce the calibration-procedure study's live-path cell
exactly. l0p1_last2 is better by 0.0011 in log loss (interval
half-width four times the point estimate), by 0.0025 in RPS and by
0.0071 in series log loss, all directional, but its favourite differs
from live's on 13 maps and its accuracy is lower by 5 of 197. Its slope
estimate is closer to 1 and its sharpness higher; the two slope
intervals overlap almost entirely. era_d00 is worse by 0.0005 in log
loss and 0.0007 in RPS, both directional, while its differences in
binary log loss (+0.00055) and slope (−0.059, towards 1) have intervals
that exclude zero. Its favourite differs from live's on 3 maps, all won
by live's favourite, so its accuracy is lower by 3 of 197; its series
log loss is lower by 0.0002, directional, with equal series accuracy.
These rows are descriptive, not an adoption test: the split was used in
development, lies inside era_d00's 2026 holdout, and was already a study
target for l0p1_last2.
era_d00's other evidence is the CV selection and the 2026 holdout, both
on `world_multi` with flat priors. It gained about 0.0002 nats on CV and
0.0006 in the walk-forward holdout, both directional, and 0.0007 with a
model frozen at the start of 2026, whose interval excludes zero. In the
one-window tail from 2026-08-19, which nearly coincides with the live
test period, it was worse by 0.0007, a directional difference.

The out-of-fold calibration rows give a second, weaker comparison on the
live corpus. Live and era_d00 share the same 897 rows, and era_d00's
negative log-likelihood per row is lower by 0.000055, a difference that
carries no interval. l0p1_last2's 351 rows are the last two folds only,
the latest maps of the training window, so its per-row figure is not
comparable.

The two decisive-CV rows share one BASE: both reports score the same 56
windows and 2,376 maps, with identical BASE loss (1.023576) and the same
bootstrap seed. On that common footing l0p1_last2's point gain is about
thirteen times era_d00's, but neither interval excludes zero, and
l0p1_last2 is significantly worse than BASE on the closest analogue of a
season opener, `t26_kickoff`. The targets `t25_late`, `t25_kickoff` and
`t26_kickoff` train a single-season `world`-style model at the end or
start of a season; the live model did not exist at those dates, so BASE
is its analogue.

**Kickoff 2027 forecasts.** The shadow logs hold forecasts for the 16
Kickoff 2027 fixtures scheduled from 2027-01-11 to 2027-01-15, in four
regional events: 47 era_d00 entries and 31 l0p1_last2 entries. Taking
the latest entry per fixture (all from 2027-01-01T07:47:32) gives 112
pool maps per model. The live arm matched the served forecast wherever
the two overlap (0 mismatches in 141 and 93 checks), and the live arms
of the two logs agree exactly on all 133 shared rows. era_d00 is nearly
indistinguishable from live: it changes P(A wins map) by 0.0011 on
average and at most 0.0039. l0p1_last2 moves predictions by 0.0154 on
average and at most 0.0507, and reverses the favourite on 16 of 112
maps, while its mean sharpness is only slightly higher than live (0.0273
against 0.0252). These are descriptions of forecasts, not evidence of
accuracy.

**Table 8.** Fitted coefficients on standardised features (latent scale,
before the temperature), with the development model for reference.

| Feature | Development (`v1`) | Live | era_d00 | l0p1_last2 |
|---|---|---|---|---|
| `map_win_rate_diff` | +0.0183 | +0.0128 | +0.0165 | −0.0403 |
| `elo_differential` | +0.0333 | +0.0210 | +0.0206 | +0.0167 |
| `ot_rate_diff` | +0.0074 | +0.0065 | +0.0064 | +0.0213 |
| `map_round_margin_variance` | −0.0308 | +0.0046 | +0.0046 | +0.0140 |
| `acs_form_diff` | +0.0326 | +0.0401 | +0.0397 | +0.0932 |
| `rating_form_diff` | +0.0218 | +0.0388 | +0.0384 | +0.0842 |
| `h2h_win_rate_centered` | +0.0198 | +0.0026 | +0.0025 | −0.0025 |
| `event_stage` | −0.0561 | −0.0065 | −0.0064 | −0.0285 |
| `days_since_diff` | +0.0472 | +0.0051 | +0.0052 | +0.0316 |
| `roster_decay_diff` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `attack_side_win_rate_diff` | +0.0440 | +0.0226 | +0.0223 | +0.0229 |
| `signed_margin_diff` | +0.0168 | +0.0225 | +0.0224 | +0.0305 |
| `first_blood_diff` | +0.0606 | +0.0500 | +0.0498 | +0.1579 |
| `region_strength_diff` | — | +0.0155 | +0.0154 | +0.0498 |
| Thresholds θ | −0.3642, −0.0673, +0.1479 | −0.2427, −0.0450, +0.2095 | −0.2428, −0.0451, +0.2095 | −0.2468, −0.0462, +0.2123 |
| Temperature T | 1.0501 | 0.6638 | 0.6638 | 1.1177 |
| Σ\|β\| / T | — | 0.3745 | 0.3770 | 0.5309 |

A positive coefficient favours team A. `first_blood_diff` is the largest
term in all four fits, and in the three current models the two form
features rank second and third, ahead of Elo. era_d00 differs from live
almost only in `map_win_rate_diff`, whose coefficient rises from 0.0128
to 0.0165 when earlier eras are discarded, consistent with a current-era
win rate carrying more map-specific signal; the largest change in any
other coefficient is 0.0004. Under the weaker penalty of l0p1_last2 the
form and first-blood terms roughly double or triple, and
`map_win_rate_diff` turns negative. That sign is best read as a
collinearity effect among correlated strength measures rather than as
evidence that map win rate is anti-predictive. Dividing by T, the served
l0p1_last2 model has a latent scale (Σ|β|/T) about 1.4 times that of
live. The development model's large `event_stage` and `days_since_diff`
terms did not survive the move to all regions, and `roster_decay_diff`
is exactly zero in every fit because the roster flag has no variance
within one season (§8).

### 6.5 Uncertainty

Three kinds of uncertainty are reported separately rather than collapsed
into one error bar, because they shrink for different reasons. On the
development corpus, the aleatoric component dominated: the mean
probability of the top category was 0.487. Parameter uncertainty from a
match-block bootstrap gave a mean per-category 90% band width of 0.0814,
and the structural spread across veto sequences gave a mean series band
width of 0.0074 (TR §9.1). More data reduces the second, the veto
resolves the third, and only sharper features reduce the first. The live
model carries per-map parameter bands from bootstrap refits; those bands
are marginal per category, not joint regions of the probability simplex.

## 7. Model flatness

The live model's probabilities sit close to one half. On the 197-map
test split its map-level sharpness is 0.0393, and on the 112 pool maps
of the Kickoff 2027 slate no map-win probability lies outside
[0.4362, 0.5570]. The question is whether this compression is
miscalibration, so that outcomes are more predictable than the model
says, or honest uncertainty.

Three explanations were examined in order. A feature defect, the
rest-gap error of §6.3, had *added* spurious confidence on cold fixtures,
so it could not explain compression. Missing propagation of the
cold-start prior compressed cold fixtures, and cold-side imputation
repaired part of that, but the slate stayed compressed. The third
explanation was model scale, tested in a pre-registered study of the L2
penalty and the training corpus. Its hypothesis H-T was that the
out-of-fold temperature, fitted on early folds whose fold models are
immature, leaves the final model too flat.

**Evidence.** On the decisive CV the live-form analogue is significantly
too flat: slope 1.649, 95% CI [1.230, 2.072]. The live-like data, pooled
over the live test split and a 2025 late-season analogue (365 maps),
give a slope of 1.296 [0.277, 2.430], an interval containing both 1 and
the CV estimate. The pre-registered diagnosis was therefore *mixed*. A
weaker penalty did not sharpen the served model; it made it flatter,
because the out-of-fold temperature grew to absorb the overfitting
(Table 9, first two rows). Stronger penalties were marginally better and
marginally sharper, but no λ passed the one-SE rule, and training on all
earlier multi-year data did not beat single-season training on the
selectable 2025 target (Δ +0.001730 ± 0.005555). Both families kept
BASE.

**Calibration-procedure follow-up.** A post hoc look showed that at low
λ the pre-temperature ordinal arm was already calibrated on CV (Table 9,
third row) and that the temperature step then flattened it. The
pre-registered follow-up tested temperature procedures that flatten less.
Fitting T only on the last two folds, whose fold models see four and
five sixths of a window's matches, removed the CV flatness in every
λ, with slopes between 1.013 and 1.036. The lowest-loss cell,
l0p1_last2, met the one-SE rule but failed the strict gate A1s, because
its interval crossed zero. Shrinking log T towards 0 did not help.

**Table 9.** Temperature procedure and penalty on the decisive CV (2,376
maps). Δ is served four-way log loss minus BASE; window T is the range of
fitted temperatures across the 56 windows.

| Cell (λ, procedure) | Δ ± SE | Slope [95% CI] | Sharpness | Window T |
|---|---|---|---|---|
| λ 1, all rows (BASE, live form) | 0 | 1.649 [1.230, 2.072] | 0.0393 | 0.578–1.754 |
| λ 0.1, all rows | +0.001880 ± 0.000719 | 1.935 [1.423, 2.470] | 0.0314 | 1.190–6.682 |
| λ 0.1, no temperature (post hoc) | −0.003477 ± 0.001960 | 1.021 [0.788, 1.269] | 0.0681 | 1 (fixed) |
| λ 1, last two folds | −0.001998 ± 0.001640 | 1.036 [0.791, 1.293] | 0.0630 | 0.382–1.118 |
| **λ 0.1, last two folds (l0p1_last2)** | **−0.002677 ± 0.001940** | **1.013 [0.773, 1.266]** | **0.0650** | **0.829–2.058** |
| λ 0.1, shrunk towards T = 1 | +0.000837 ± 0.000621 | 1.843 [1.376, 2.330] | 0.0346 | 1.179–4.437 |

**Transfer to the live corpus.** On the two late-season live-like
targets the candidate cannot be distinguished from BASE: +0.000094 on the
2025 analogue and −0.001064 on the live split, each with an SE above
0.002. On both season openers it is worse, and on `t26_kickoff` it is
significantly worse (+0.007848 [+0.001400, +0.014585]); there its
last-two-fold temperature (2.2207) exceeds its all-rows temperature
(2.0138), so the procedure flattened rather than sharpened. The verdict
was BASE, first failed gate A1s; the plain one-SE chain would have given
`world_multi_only`, first failed gate the 2025 analogue, by 0.000094.

**Interpretation.** The mechanism behind H-T is real for the multi-year
model on CV. It does not transfer to the world-only live model on the
present evidence, and at a season opener it reverses. Whether the live
model is too flat is unresolved: its two live-like slope estimates are
0.709 and 1.981, and the pooled estimate has an interval wider than 2.
The candidate was therefore not adopted; it runs as a descriptive shadow
through Kickoff 2027, and a shadow loss there would be unsurprising.

## 8. Limitations and negative results

**Sample size.** The live test split has 197 maps and 66 series, and the
scale-up decisions rested on 119 cross-region maps. Differences of the
size reported in §6.2 carry no interval, and the live-like calibration
slopes have intervals wider than 2. Every conclusion about the live
model carries that qualification; 2027 results are the first true
out-of-sample test, because the live form was selected on 2026 data.

**Flat research priors.** All research protocols use flat cold-start
priors while the served model uses in-corpus priors, so the interaction
of the research candidates with the priors is unmeasured. Retraining the
live model with flat priors raised its test log loss by 0.000854 ±
0.000791, a small effect late in a season but a larger concern at
openers.

**Negative results.** Several results are negative and are reported as
such. The hurdle fallback was never triggered. The 15-feature expansion
regressed on the diagnostics and was pruned, and its B-regulation
calibration error was not recovered. `roster_decay_diff` is exactly zero
in every fit; it stays in the vector only because the feature order is
frozen, and the multi-season churn features that could revive it were
not selected. Residualised strength inputs, cross-region scale
corrections, temporal decay, season-boundary Elo, roster churn,
churn-scaled Elo and player continuity all failed their rules. The
cross-region compression is real (cross-region calibration slope 3.226
for the live form on `world2026`) but no correction cleared the bar. The
one CV-selected candidate passed the original 2026 holdout but was
inconclusive in the descriptive re-run, and the calibration-procedure
candidate reversed at season openers.

**Other limitations.** The cross-validated map win-rate shrinkage is not
the served value (§4.3). Region strength measures qualified teams only.
The veto models outrun the map model that consumes them: because Stage 2
is chiefly a team-strength model, the veto rarely moves a series
forecast. The data come from one public source, so a systematic error
there would propagate; the parser's strict validation limits but cannot
exclude that risk.

## 9. Conclusion and future work

A three-stage model with an ordinal map outcome is a sound specification
at this data scale: four-way output costs nothing, the veto models learn
the expected adversarial behaviour, and the veto-aware series predictor
beats a flat classifier. The gains over simple baselines are small and
carry no interval, the multi-season signals tested add almost nothing,
and the model's compressed probabilities are too flat for its multi-year
analogue while their calibration for the live model is unresolved.

Three prospective reads are pre-registered, and none computes a 2027
loss before its date. The era_d00 comparison is read on maps before
2027-04-01 from 2027-04-08, where an early pass needs at least 150 maps,
a negative log-loss Δ whose 99.8th bootstrap percentile is below zero
and a non-positive RPS Δ; and on maps before 2027-09-01 from 2027-09-08,
where a pass needs strict superiority and a non-positive RPS Δ. At an
expected 1,100 final-look maps the pass probability is about 0.45 if
the true Δ equals the original 2026 holdout point (−0.000726) and about
0.09 at the pooled CV-plus-holdout estimate, so a failure would mean
"not adopted", not "harmful".
The calibration-procedure study reads its frozen Kickoff record in week
one (PC-1, from 2027-01-16) and at the end of the Kickoff (PC-2, about
mid-February 2027); under the BASE verdict both reads are descriptive
and carry no confirmation claim, as does the l0p1_last2 shadow read.

On the 197-map `world` test split, scored descriptively for all three
models (Table 7), l0p1_last2's log loss is lower than live's and
era_d00's higher, both directional. The live model would change only
after a prospective pass under a pre-registered rule, followed by a
retrain, the promotion gate and an explicit decision.

## References

1. Elo, A. E. (1978). *The Rating of Chessplayers, Past and Present*.
   Arco.
2. Bradley, R. A., & Terry, M. E. (1952). Rank analysis of incomplete
   block designs: I. The method of paired comparisons. *Biometrika*,
   39(3/4), 324–345.
3. Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased
   estimation for nonorthogonal problems. *Technometrics*, 12(1), 55–67.
4. McCullagh, P. (1980). Regression models for ordinal data. *Journal of
   the Royal Statistical Society, Series B*, 42(2), 109–142.
5. McFadden, D. (1974). Conditional logit analysis of qualitative choice
   behavior. In P. Zarembka (Ed.), *Frontiers in Econometrics*
   (pp. 105–142). Academic Press.
6. Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules,
   prediction, and estimation. *Journal of the American Statistical
   Association*, 102(477), 359–378.
7. Brier, G. W. (1950). Verification of forecasts expressed in terms of
   probability. *Monthly Weather Review*, 78(1), 1–3.
8. Epstein, E. S. (1969). A scoring system for probability forecasts of
   ranked categories. *Journal of Applied Meteorology*, 8(6), 985–987.
9. Cox, D. R. (1958). Two further applications of a model for binary
   regression. *Biometrika*, 45(3/4), 562–565.
10. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On
    calibration of modern neural networks. *Proceedings of the 34th
    International Conference on Machine Learning*, PMLR 70, 1321–1330.
11. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the
    Bootstrap*. Chapman & Hall.

## Companion documents

The data pipeline, training and evaluation commands, serving, operations
and the archived long-form technical report (cited above as TR §N) are
indexed in [`docs/README.md`](docs/README.md); the forecasts are
published at <https://vctpredictor.vercel.app>.

## Licence

MIT. See `LICENSE`.
