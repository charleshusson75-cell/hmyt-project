# PROBAST+AI self-appraisal of this study (final state)

Framework: PROBAST+AI (Moons et al., BMJ 2025), four domains for the model development and for the evaluation of
its performance. Format: the one of the course appendix (section 9.1): key judgements, then a conclusion per domain.
Answer codes in the judgements: Y, PY, PN, N, NI (no information), NA. This updates the draft of Progress Test 2
(`report/kiem_tra_lan_2.md`, section C3, 10 November 2026), written before the cross-validation, the logistic
regression baseline and the calibration measures.

## Risk of bias

| Domain | Key judgements | Development | Evaluation |
|---|---|---|---|
| 1. Participants and data sources | Retrospective clinical EEG from routine care at one hospital (data source appropriate: PY). Segments were chosen by the original annotation process, not sampled from continuous recordings (selection: NI). The primary evaluation uses only windows with >= 10 votes (16,255 windows, 1,053 of 1,950 patients), a subset with clearer labels and probably clearer patterns. On one window per recording, performance is lower: KL 0.882 vs 0.576 for the fine-tuned CNN with all recordings (`results/final_cv/figures/cv_kl_all.csv`) | High | High |
| 2. Predictors | Same preprocessing for every window and model, fixed before the final runs (`src/hms_data.py`); standardisation statistics from training windows only (Y); predictors are the EEG itself, available at T0 (Y); computed without knowledge of the label (Y) | Low | Low |
| 3. Outcome | Outcome = expert votes, defined the same way for every window (Y). The reference standard is the experts' reading of the same EEG, as in [2]; this is the diagnostic task itself, not incorporation of a predictor into the label. Blinding of raters: NI. Training labels are noisy (median 3 votes); the primary metric uses >= 10-vote windows, and results by number of votes are reported (IV-E) | Unclear | Low |
| 4. Analysis | Patient-disjoint 10-fold cross-validation, checked by an `assert` (Y); every choice (regularisation, trees, learning rate, stopping) on validation patients only, test windows never used for a choice (Y); logistic regression baseline and mean-vote baseline included (Y); KL, Brier, AUC, calibration curves, calibration-in-the-large and slope with 95% CI over patients (Y); 1,053 test patients, intervals that separate most models. Not done: a formal sample-size calculation (the training size is the studied variable); correction for the many paired comparisons (CIs only); 4 of 564 runs failed, those cells use 9 folds and paired tests use common folds | Low | Low |
| **Overall** | Driven by domain 1 | **High** | **High** |

## Applicability

| Domain | Concern | Reason |
|---|---|---|
| 1. Participants | High for clinical use; low for the research question | One hospital, selected segments; the question is how models behave as labelled data grow, on these data |
| 2. Predictors | Low | 16-chain scalp EEG at 200 Hz is standard in ICU monitoring |
| 3. Outcome | Low | Same six patterns and the same vote-based target as the source study and the competition |
| **Overall** | High for deployment, low for the question studied | Results do not transfer to continuous ICU monitoring or other centres without external validation |

## What changed since Progress Test 2

| Item | Then (10 November) | Now |
|---|---|---|
| Test patients | 109 (one fold) | 1,053 (10 folds, every patient tested once) |
| Logistic regression baseline | Missing | Included (band power, MiniRocket features, both) |
| Calibration | Missing | Curves, calibration-in-the-large, slope, Brier, with CI (paper Section IV-D) |
| CNN early stopping at small N | Flawed (patience in epochs) | Fixed: recipe 2, patience in gradient steps (`src/models/deep.py`) |
| Domain 4 | High | Low |

## How to lower the remaining risk

- External validation on another centre's data (domain 1, applicability).
- Evaluation on continuous recordings rather than selected segments (domain 1).
- Holm or similar correction for the paired comparisons (domain 4).
