# TRIPOD+AI checklist for the final paper

Guideline: TRIPOD+AI (Collins et al., BMJ 2024;385:e078378, doi: 10.1136/bmj-2023-078378, CC BY). Item numbers and
topics follow its checklist table; the item texts are summarised here, see the BMJ paper for the full wording.

**Why TRIPOD+AI.** The research question (course appendix, section 3.2): how the test performance of diagnostic
classification models changes with the number of labelled training recordings, for 10 s EEG windows, on a
patient-disjoint split. The study develops and internally validates prediction models, so TRIPOD+AI applies; not
STARD-AI (no fixed index test against a reference standard) and not DECIDE-AI (no clinical use).

**Outcome, label, prediction time.** Outcome: the distribution of expert votes over seizure, LPD, GPD, LRDA, GRDA and
"other" for the central 10 s of a 50 s EEG sample; label: the vote proportions (the majority class only for AUC,
F1, sensitivity and specificity). Prediction time T0: the end of the 50 s sample (the filter runs on the 50 s and the
models read its central 10 s, so the models are not causal). Variables available at T0: that EEG only (16 bipolar
chains); no clinical variables, no demographics.

Status: **R** reported, **P** partly reported, **N** not reported, **NA** not applicable. "Paper" = the final paper
(`report/N42_final_paper.pdf`); sections are those of the paper.

| Item | Topic | Status | Where | Note |
|---|---|---|---|---|
| 1 | Title | P | Title | Names the task and the question; does not say "development and internal validation" or name the population |
| 2 | Abstract | P | Abstract | Data, models, sizes, metric, main results with CI; no setting or population, no registration |
| 3a | Healthcare context, existing models | R | I, II | Continuous EEG in critically ill patients (diagnostic task); SPaRCNet, VIPEEGNet, SCORE-AI |
| 3b | Target population, intended use and users | P | I | Critically ill patients under EEG monitoring; users: teams choosing a model for the labels they have. No care-pathway placement |
| 3c | Health inequalities | N | - | No sociodemographic data in HMS (`docs/datasheet.md`) |
| 4 | Objectives | R | I | Development and internal validation of 7 models at 6 training sizes |
| 5a | Data sources, representativeness | R | III-A, V-A, V-E | HMS (Kaggle), from MGH; single centre stated as a limitation |
| 5b | Dates of the data | N | - | Not provided by the data owners |
| 6a | Setting, centres | P | V-A | One hospital (MGH, via [2]); clinical setting per recording not provided |
| 6b | Eligibility | P | III-A | Window selection described (primary windows, non-overlapping windows, >= 10 votes); patient eligibility of the source study not available |
| 6c | Treatments | NA | - | Not relevant to classifying the EEG window itself; not in the data |
| 7 | Data preparation, quality checks | R | III-B | Filters, montage, standardisation on training windows, clipping; checks by subgroup impossible (no demographics) |
| 8a | Outcome definition | R | III-A | Vote distribution of the central 10 s; no time horizon (the label describes the same window) |
| 8b | Outcome assessors | P | `docs/datasheet.md` | Experts of the source study; not in the paper |
| 8c | Blinding of outcome assessment | N | - | No information from the data owners |
| 9a | Choice of predictors | R | III-B, III-D | Standard EEG bands; raw signal for the signal models |
| 9b | Predictor definitions | R | III-B | 160 band-power features; 16 chains x 2,000 samples |
| 9c | Subjective predictors | NA | - | Predictors computed automatically |
| 10 | Sample size | P | III-A, III-C | The training size is the variable studied; test set size given (16,255 windows, 1,053 patients); no formal sample-size calculation |
| 11 | Missing data | P | `docs/datasheet.md`, `src/hms_data.py` | Recordings missing an electrode dropped, missing samples set to the chain median; 4 failed runs reported (V-E). Not described in the paper |
| 12a | Use and partitioning of the data | R | III-C | 10 patient folds, validation fold, nested training subsets |
| 12b | Handling of predictors | R | III-B | Median/IQR standardisation, clipping, log and relative power |
| 12c | Model type, building, tuning, internal validation | R | III-D, Table I | Tuning budget declared per model; choices on validation patients only |
| 12d | Heterogeneity across clusters | R | IV-C, Fig. 4 | Patients as clusters in the bootstrap; per-fold KL |
| 12e | Performance measures | R | III-C, III-E | KL, Brier, AUC, PR-AUC, F1, sensitivity, specificity, calibration curves, calibration-in-the-large and slope, 95% CI over patients. No clinical-utility analysis |
| 12f | Model updating | NA | - | None |
| 12g | How predictions are computed | R | Data and Code Availability | `src/run.py` and `src/models/` |
| 13 | Class imbalance | R | III-D | No reweighting (soft labels, calibration); stratified folds; macro metrics |
| 14 | Fairness | N | - | No demographics available |
| 15 | Model output | R | III-D, III-E, V-D | Probabilities over six classes; most likely class for the decision metrics; threshold choice discussed |
| 16 | Training vs evaluation data | R | III-A, III-D, IV-D | Training on all primary windows, evaluation on >= 10-vote windows; class mix of each given |
| 17 | Ethical approval | P | `docs/datasheet.md` | Public de-identified data; approval and consent waiver of the source study. Not in the paper |
| 18a | Funding | N | - | None (course project) |
| 18b | Conflicts of interest | N | - | None |
| 18c | Protocol | N | - | No protocol prepared; decisions logged in `docs/ai_disclosure_log.md` and the commit history |
| 18d | Registration | N | - | Not registered |
| 18e | Data sharing | R | Data and Code Availability | Kaggle; not redistributable |
| 18f | Code sharing | R | Data and Code Availability | This repository folder |
| 19 | Patient and public involvement | N | - | None |
| 20a | Flow of participants | P | III-A, III-C | Windows, recordings and patients at each step; no flow diagram |
| 20b | Characteristics | P | III-D, `docs/datasheet.md` | Class mix; no demographics |
| 20c | Development vs evaluation distribution | P | III-D | Class mix of training-type windows vs high-agreement test windows |
| 21 | Numbers in each analysis | R | III-C, III-E | Training pool per fold, N, test windows, metric subset (14,793 windows, 947 patients) |
| 22 | Full model specification | P | `src/` | Code and settings allow retraining; trained weights not published |
| 23a | Performance with CI, subgroups | R | IV, Tables II-III | 95% CI over patients; by class and by number of votes (IV-E) |
| 23b | Heterogeneity in performance | R | IV-C | KL of each fold |
| 24 | Model updating results | NA | - | None |
| 25 | Interpretation | R | V-A to V-D | Including the comparison with published results (Table IV); fairness not discussed |
| 26 | Limitations | R | V-E | |
| 27a | Poor-quality input at implementation | P | IV-E | Artifacts and focal patterns discussed as error sources; no implementation guidance |
| 27b | User interaction and expertise | N | - | Research study, not a tool |
| 27c | Next steps | R | VI | Seizure threshold on validation, the same fine-tuning for the feature models, pretrained EEG models |

Count: 24 R, 14 P, 10 N, 4 NA (52 items and sub-items). Most N items are information the data owners do not provide
(dates, demographics, blinding) or open-science statements a course project does not have (funding, protocol,
registration).
