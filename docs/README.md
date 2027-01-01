# Companion documents

The repository [README](../README.md) is a self-contained paper about the prediction model. The files below hold everything else, archived verbatim from the earlier long-form README at commit `22e242f` with their original section numbers.

- [`technical-report.md`](technical-report.md): The full long-form record of the model: data, evaluation protocol, features, the three stages, uncertainty, the research programme, the flatness study and the limitations.
- [`architecture.md`](architecture.md): The three-stage system diagram and live-system summary, the module dependency graph, the engineering process and the licence.
- [`delivery.md`](delivery.md): The frozen `Predictor.predict()` contract and the export and presentation layer.
- [`reproducing.md`](reproducing.md): Data pipeline, training, evaluation and research commands, the reference-floor derivation and the test suite.
- [`operations.md`](operations.md): Prediction and export commands, the pipeline script, the scheduled refresh and metrics workflows, event tracking, the live all-region job, deployment and production hardening.

## Section map

Every heading of the archived README, in its original order, and the file that now holds it.

| Old section | Heading | File |
|---|---|---|
| Abstract | Abstract | [`technical-report.md`](technical-report.md#abstract) |
| Contents | Contents | [`technical-report.md`](technical-report.md#contents) |
| §1 | 1. Problem formulation | [`technical-report.md`](technical-report.md#1-problem-formulation) |
| §2 | 2. System architecture | [`architecture.md`](architecture.md#2-system-architecture) |
| §3 | 3. Data | [`technical-report.md`](technical-report.md#3-data) |
| §3.1 | 3.1 Corpora | [`technical-report.md`](technical-report.md#31-corpora) |
| §3.1.1 | 3.1.1 Development corpus (`v1`) | [`technical-report.md`](technical-report.md#311-development-corpus-v1) |
| §3.1.2 | 3.1.2 Season, region and stage columns | [`technical-report.md`](technical-report.md#312-season-region-and-stage-columns) |
| §3.2 | 3.2 Label distribution | [`technical-report.md`](technical-report.md#32-label-distribution) |
| §3.3 | 3.3 Veto structure | [`technical-report.md`](technical-report.md#33-veto-structure) |
| §3.4 | 3.4 Score-parser hardening | [`technical-report.md`](technical-report.md#34-score-parser-hardening) |
| §3.5 | 3.5 Team identity resolution | [`technical-report.md`](technical-report.md#35-team-identity-resolution) |
| §3.6 | 3.6 Pre-debut identity continuity | [`technical-report.md`](technical-report.md#36-pre-debut-identity-continuity) |
| §3.7 | 3.7 Tier-2 results and rosters | [`technical-report.md`](technical-report.md#37-tier-2-results-and-rosters) |
| §3.8 | 3.8 Cold-start prior | [`technical-report.md`](technical-report.md#38-cold-start-prior) |
| §4 | 4. Evaluation protocol | [`technical-report.md`](technical-report.md#4-evaluation-protocol) |
| §4.1 | 4.1 Splitting | [`technical-report.md`](technical-report.md#41-splitting) |
| §4.2 | 4.2 Leakage contract | [`technical-report.md`](technical-report.md#42-leakage-contract) |
| §4.3 | 4.3 Scoring rules | [`technical-report.md`](technical-report.md#43-scoring-rules) |
| §4.4 | 4.4 Reference floors | [`technical-report.md`](technical-report.md#44-reference-floors) |
| §4.5 | 4.5 Research protocols | [`technical-report.md`](technical-report.md#45-research-protocols) |
| §4.6 | 4.6 Inference conventions and terms | [`technical-report.md`](technical-report.md#46-inference-conventions-and-terms) |
| §5 | 5. Feature layer | [`technical-report.md`](technical-report.md#5-feature-layer) |
| §5.1 | 5.1 The fourteen features | [`technical-report.md`](technical-report.md#51-the-fourteen-features) |
| §5.2 | 5.2 Shrinkage, and how `k` was chosen | [`technical-report.md`](technical-report.md#52-shrinkage-and-how-k-was-chosen) |
| §5.3 | 5.3 The round-level substrate | [`technical-report.md`](technical-report.md#53-the-round-level-substrate) |
| §5.4 | 5.4 Missing-value policy | [`technical-report.md`](technical-report.md#54-missing-value-policy) |
| §5.5 | 5.5 Fitted coefficients | [`technical-report.md`](technical-report.md#55-fitted-coefficients) |
| §6 | 6. Stage 2, per-map outcome | [`technical-report.md`](technical-report.md#6-stage-2-per-map-outcome) |
| §6.1 | 6.1 Model | [`technical-report.md`](technical-report.md#61-model) |
| §6.2 | 6.2 Held-out results on the development corpus, 35 maps | [`technical-report.md`](technical-report.md#62-held-out-results-on-the-development-corpus-35-maps) |
| §6.3 | 6.3 Is the proportional-odds restriction justified? | [`technical-report.md`](technical-report.md#63-is-the-proportional-odds-restriction-justified) |
| §6.4 | 6.4 The granularity gate | [`technical-report.md`](technical-report.md#64-the-granularity-gate) |
| §6.5 | 6.5 Temperature calibration | [`technical-report.md`](technical-report.md#65-temperature-calibration) |
| §6.6 | 6.6 Cross-region model path | [`technical-report.md`](technical-report.md#66-cross-region-model-path) |
| §6.7 | 6.7 Region-split evaluation harness | [`technical-report.md`](technical-report.md#67-region-split-evaluation-harness) |
| §6.8 | 6.8 Region-strength prior and rating-graph connectivity | [`technical-report.md`](technical-report.md#68-region-strength-prior-and-rating-graph-connectivity) |
| §6.9 | 6.9 Opponent-adjusted inputs | [`technical-report.md`](technical-report.md#69-opponent-adjusted-inputs) |
| §6.10 | 6.10 Cross-region scale correction | [`technical-report.md`](technical-report.md#610-cross-region-scale-correction) |
| §6.11 | 6.11 Full retrain and scope ablation | [`technical-report.md`](technical-report.md#611-full-retrain-and-scope-ablation) |
| §6.12 | 6.12 The live model | [`technical-report.md`](technical-report.md#612-the-live-model) |
| §7 | 7. Stage 1, veto prediction | [`technical-report.md`](technical-report.md#7-stage-1-veto-prediction) |
| §7.1 | 7.1 Models | [`technical-report.md`](technical-report.md#71-models) |
| §7.2 | 7.2 Fitted coefficients | [`technical-report.md`](technical-report.md#72-fitted-coefficients) |
| §7.3 | 7.3 Held-out step-level results | [`technical-report.md`](technical-report.md#73-held-out-step-level-results) |
| §8 | 8. Stage 3, series aggregation | [`technical-report.md`](technical-report.md#8-stage-3-series-aggregation) |
| §8.1 | 8.1 Exact enumeration | [`technical-report.md`](technical-report.md#81-exact-enumeration) |
| §8.2 | 8.2 The headline two-arm comparison | [`technical-report.md`](technical-report.md#82-the-headline-two-arm-comparison) |
| §8.3 | 8.3 Stage isolation: what does Stage-1 error cost? | [`technical-report.md`](technical-report.md#83-stage-isolation-what-does-stage-1-error-cost) |
| §8.4 | 8.4 Compounding diagnostics | [`technical-report.md`](technical-report.md#84-compounding-diagnostics) |
| §9 | 9. Uncertainty and calibration | [`technical-report.md`](technical-report.md#9-uncertainty-and-calibration) |
| §9.1 | 9.1 Uncertainty decomposition | [`technical-report.md`](technical-report.md#91-uncertainty-decomposition) |
| §9.2 | 9.2 Map arm, expected calibration error | [`technical-report.md`](technical-report.md#92-map-arm-expected-calibration-error) |
| §9.3 | 9.3 Mean-probability calibration | [`technical-report.md`](technical-report.md#93-mean-probability-calibration) |
| §9.4 | 9.4 Series arm, Bo3, 3 bins of 5 | [`technical-report.md`](technical-report.md#94-series-arm-bo3-3-bins-of-5) |
| §10 | 10. Research programme on the live model form | [`technical-report.md`](technical-report.md#10-research-programme-on-the-live-model-form) |
| §10.1 | 10.1 The multi-year corpus | [`technical-report.md`](technical-report.md#101-the-multi-year-corpus) |
| §10.2 | 10.2 Temporal decay and season-boundary Elo policy | [`technical-report.md`](technical-report.md#102-temporal-decay-and-season-boundary-elo-policy) |
| §10.3 | 10.3 Era-aware map win-rate shrinkage | [`technical-report.md`](technical-report.md#103-era-aware-map-win-rate-shrinkage) |
| §10.4 | 10.4 The 2026 season holdout | [`technical-report.md`](technical-report.md#104-the-2026-season-holdout) |
| §10.5 | 10.5 Roster churn, churn-scaled Elo and player continuity | [`technical-report.md`](technical-report.md#105-roster-churn-churn-scaled-elo-and-player-continuity) |
| §10.6 | 10.6 The rest-gap fix and the post-fix re-run | [`technical-report.md`](technical-report.md#106-the-rest-gap-fix-and-the-post-fix-re-run) |
| §10.7 | 10.7 Cold-start prior and cold-side imputation | [`technical-report.md`](technical-report.md#107-cold-start-prior-and-cold-side-imputation) |
| §10.8 | 10.8 The 2027 era_d00 shadow comparison | [`technical-report.md`](technical-report.md#108-the-2027-era_d00-shadow-comparison) |
| §10.9 | 10.9 Summary | [`technical-report.md`](technical-report.md#109-summary) |
| §11 | 11. Model flatness | [`technical-report.md`](technical-report.md#11-model-flatness) |
| §11.1 | 11.1 Definition and observation | [`technical-report.md`](technical-report.md#111-definition-and-observation) |
| §11.2 | 11.2 Hypotheses and causes investigated | [`technical-report.md`](technical-report.md#112-hypotheses-and-causes-investigated) |
| §11.3 | 11.3 Evidence | [`technical-report.md`](technical-report.md#113-evidence) |
| §11.4 | 11.4 Pre-registered verdict | [`technical-report.md`](technical-report.md#114-pre-registered-verdict) |
| §11.5 | 11.5 Post hoc evidence on H-T | [`technical-report.md`](technical-report.md#115-post-hoc-evidence-on-h-t) |
| §11.6 | 11.6 Interpretation | [`technical-report.md`](technical-report.md#116-interpretation) |
| §11.7 | 11.7 Limitations of the study | [`technical-report.md`](technical-report.md#117-limitations-of-the-study) |
| §11.8 | 11.8 Calibration-procedure follow-up (M56b) | [`technical-report.md`](technical-report.md#118-calibration-procedure-follow-up-m56b) |
| §11.9 | 11.9 Next steps | [`technical-report.md`](technical-report.md#119-next-steps) |
| §12 | 12. Limitations and negative results | [`technical-report.md`](technical-report.md#12-limitations-and-negative-results) |
| §12.1 | 12.1 Limitations | [`technical-report.md`](technical-report.md#121-limitations) |
| §12.2 | 12.2 The hurdle model, built as a fallback, never triggered | [`technical-report.md`](technical-report.md#122-the-hurdle-model-built-as-a-fallback-never-triggered) |
| §12.3 | 12.3 The feature expansion that regressed, and the pruning that fixed it | [`technical-report.md`](technical-report.md#123-the-feature-expansion-that-regressed-and-the-pruning-that-fixed-it) |
| §12.4 | 12.4 A dead coefficient, reported as dead | [`technical-report.md`](technical-report.md#124-a-dead-coefficient-reported-as-dead) |
| §12.5 | 12.5 The veto machinery outruns the model that consumes it | [`technical-report.md`](technical-report.md#125-the-veto-machinery-outruns-the-model-that-consumes-it) |
| §12.6 | 12.6 Negative results at scale | [`technical-report.md`](technical-report.md#126-negative-results-at-scale) |
| §13 | 13. Delivery surface | [`delivery.md`](delivery.md#13-delivery-surface) |
| §13.1 | 13.1 The frozen contract | [`delivery.md`](delivery.md#131-the-frozen-contract) |
| §13.2 | 13.2 Export and presentation | [`delivery.md`](delivery.md#132-export-and-presentation) |
| §14 | 14. Reproducing the results | [`reproducing.md`](reproducing.md#14-reproducing-the-results) |
| §14.1 | 14.1 Data pipeline | [`reproducing.md`](reproducing.md#141-data-pipeline) |
| `world2026` scope (M47.1a) | `world2026` scope (M47.1a) | [`reproducing.md`](reproducing.md#world2026-scope-m471a) |
| Multi-year world dataset (`world_multi`, M47a) | Multi-year world dataset (`world_multi`, M47a) | [`reproducing.md`](reproducing.md#multi-year-world-dataset-world_multi-m47a) |
| Score parser: final-page tolerance (§3.4) | Score parser: final-page tolerance (§3.4) | [`reproducing.md`](reproducing.md#score-parser-final-page-tolerance-34) |
| Team identity resolver (§3.5) | Team identity resolver (§3.5) | [`reproducing.md`](reproducing.md#team-identity-resolver-35) |
| Pre-debut identities (§3.6) | Pre-debut identities (§3.6) | [`reproducing.md`](reproducing.md#pre-debut-identities-36) |
| Tier-2 scrape and compact artifact (§3.7) | Tier-2 scrape and compact artifact (§3.7) | [`reproducing.md`](reproducing.md#tier-2-scrape-and-compact-artifact-37) |
| Cold-start priors (§3.8) | Cold-start priors (§3.8) | [`reproducing.md`](reproducing.md#cold-start-priors-38) |
| §14.2 | 14.2 Training | [`reproducing.md`](reproducing.md#142-training) |
| §14.3 | 14.3 Evaluation and diagnostics | [`reproducing.md`](reproducing.md#143-evaluation-and-diagnostics) |
| Scale-up experiments on `world2026` (§6.6-§6.11) | Scale-up experiments on `world2026` (§6.6-§6.11) | [`reproducing.md`](reproducing.md#scale-up-experiments-on-world2026-66-611) |
| §14.3a | 14.3a Temporal decay half-life selection (M43.5a) | [`reproducing.md`](reproducing.md#143a-temporal-decay-half-life-selection-m435a) |
| §14.3b | 14.3b Temporal policy CV (M43.5a re-tune + M43.5c Elo season policy) | [`reproducing.md`](reproducing.md#143b-temporal-policy-cv-m435a-re-tune--m435c-elo-season-policy) |
| §14.3c | 14.3c Era-aware map win-rate shrinkage (M43.5b, task 150) | [`reproducing.md`](reproducing.md#143c-era-aware-map-win-rate-shrinkage-m435b-task-150) |
| §14.3d | 14.3d Cross-season temporal holdout (M45, task 151) | [`reproducing.md`](reproducing.md#143d-cross-season-temporal-holdout-m45-task-151) |
| §14.3e | 14.3e Off-season roster churn (M46a, task 152) | [`reproducing.md`](reproducing.md#143e-off-season-roster-churn-m46a-task-152) |
| §14.3f | 14.3f era_d00 shadow test (2027, pre-registered) | [`reproducing.md`](reproducing.md#143f-era_d00-shadow-test-2027-pre-registered) |
| §14.3g | 14.3g Churn-scaled Elo season regression (M46b, task 154) | [`reproducing.md`](reproducing.md#143g-churn-scaled-elo-season-regression-m46b-task-154) |
| §14.3h | 14.3h Player-continuity form (M46.5, task 155) | [`reproducing.md`](reproducing.md#143h-player-continuity-form-m465-task-155) |
| §14.3i | 14.3i Post-158 re-run of the research CV (task 159) | [`reproducing.md`](reproducing.md#143i-post-158-re-run-of-the-research-cv-task-159) |
| §14.3j | 14.3j Cold-side strength imputation (task 160) | [`reproducing.md`](reproducing.md#143j-cold-side-strength-imputation-task-160) |
| §14.3k | 14.3k Model-scale / flatness study (M56, task 162) | [`reproducing.md`](reproducing.md#143k-model-scale--flatness-study-m56-task-162) |
| §14.3l | 14.3l Calibration-procedure follow-up (M56b, task 164) | [`reproducing.md`](reproducing.md#143l-calibration-procedure-follow-up-m56b-task-164) |
| §14.3m | 14.3m l0p1_last2 shadow lane (Kickoff 2027, descriptive; M56c, task 165) | [`reproducing.md`](reproducing.md#143m-l0p1_last2-shadow-lane-kickoff-2027-descriptive-m56c-task-165) |
| §14.4 | 14.4 The no-skill reference floors of section 4.4 | [`reproducing.md`](reproducing.md#144-the-no-skill-reference-floors-of-section-44) |
| §14.5 | 14.5 Prediction and export | [`operations.md`](operations.md#145-prediction-and-export) |
| §14.5a | 14.5a Upcoming fixtures (P17) | [`operations.md`](operations.md#145a-upcoming-fixtures-p17) |
| §14.5b | 14.5b Forecast log (P30) | [`operations.md`](operations.md#145b-forecast-log-p30) |
| §14.5c | 14.5c Retrospective forecasts (P32) | [`operations.md`](operations.md#145c-retrospective-forecasts-p32) |
| §14.5d | 14.5d Team identity (P39a/P39b) | [`operations.md`](operations.md#145d-team-identity-p39ap39b) |
| §14.5e | 14.5e Event index and home window (P41a) | [`operations.md`](operations.md#145e-event-index-and-home-window-p41a) |
| §14.5f | 14.5f Data backing and veto impact (P43/P44) | [`operations.md`](operations.md#145f-data-backing-and-veto-impact-p43p44) |
| §14.6 | 14.6 Tests | [`reproducing.md`](reproducing.md#146-tests) |
| §14.7 | 14.7 Pipeline script | [`operations.md`](operations.md#147-pipeline-script) |
| §14.8 | 14.8 Scheduled refresh workflow — live all-region job | [`operations.md`](operations.md#148-scheduled-refresh-workflow--live-all-region-job) |
| External scheduler (P45) | External scheduler (P45) | [`operations.md`](operations.md#external-scheduler-p45) |
| Metrics summary workflow (task 167) | Metrics summary workflow (task 167) | [`operations.md`](operations.md#metrics-summary-workflow-task-167) |
| §14.8a | 14.8a Event discovery and tracking (P36) | [`operations.md`](operations.md#148a-event-discovery-and-tracking-p36) |
| §14.8b | 14.8b Live all-region job (P37/P38) | [`operations.md`](operations.md#148b-live-all-region-job-p37p38) |
| §14.9 | 14.9 Deployment (Vercel) | [`operations.md`](operations.md#149-deployment-vercel) |
| §14.10 | 14.10 Production hardening (P25) | [`operations.md`](operations.md#1410-production-hardening-p25) |
| §15 | 15. Repository layout and engineering process | [`architecture.md`](architecture.md#15-repository-layout-and-engineering-process) |
| §15.1 | 15.1 The dependency graph | [`architecture.md`](architecture.md#151-the-dependency-graph) |
| §15.2 | 15.2 Process | [`architecture.md`](architecture.md#152-process) |
| Licence | Licence | [`architecture.md`](architecture.md#licence) |
