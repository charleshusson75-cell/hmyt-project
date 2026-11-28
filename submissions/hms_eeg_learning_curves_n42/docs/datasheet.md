# Datasheet: HMS Harmful Brain Activity data, as used in this project

Format: Gebru et al., "Datasheets for datasets" (Commun. ACM, 2021), as asked by the course appendix on FAIR,
TRIPOD+AI and PROBAST+AI (section 7). Numbers marked *(train.csv)* were computed from the competition file
`train.csv`; numbers marked *(source study)* come from Jing et al. 2023 (paper reference [2]) and are not checkable
from the HMS files. Where the providers give no information, this sheet says so.

## 1. Identity, version, checksum

| Item | Value |
|---|---|
| Name | HMS - Harmful Brain Activity Classification (Kaggle competition, 2024) |
| Where | https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification (paper reference [4]) |
| Version | Kaggle gives no version number. Files used: `train.csv` (dated 10 January 2024 inside the competition archive) and `train_eegs/<eeg_id>.parquet` |
| Checksum | SHA-256 of `train.csv`: `e13cc8c7a040c6db5adfb850ee0c2e605365f7e1b7e34ee231c52717886a7886` (106,801 lines with the header). The EEG parquet files are read on Kaggle and were not checksummed |
| Frozen split | 10 patient folds (`src/hms_data.py`, `assign_split`, seed 0). Fingerprint of each fold's test windows (`test_ids_hash` in every result file): fold 0 `b96aae4165ee`, 1 `d03f335e8b75`, 2 `441b15ccbf7e`, 3 `8e35bfbcdbc5`, 4 `e3ebde9b04b9`, 5 `d61b67def9e8`, 6 `4110f0a4f77f`, 7 `075d0eca589a`, 8 `a7c1e56a2b2e`, 9 `5c40adc9cc7b` |
| Local copy | `train.csv` downloaded 22 September 2026; the Kaggle runs read the competition files directly |

## 2. Motivation

Built for a public competition on the automatic classification of seizures and other harmful patterns in the EEG of
hospitalised patients. The data come from the work of the Massachusetts General Hospital (MGH) and Harvard Medical
School team behind SPaRCNet *(source study, [2]; Sun et al. [5])*. Expert review of continuous EEG is slow and scarce;
the competition asked for models that reproduce the experts' vote distribution.

## 3. Composition

| Item | Value |
|---|---|
| Unit | A labelled sample: a 50 s EEG window whose central 10 s were rated by experts |
| Size | 106,800 samples from 17,089 EEG recordings of 1,950 patients *(train.csv)*; samples per recording: median 3, maximum 743; recordings per patient: median 3, maximum 270 |
| Signals | 19 scalp electrodes of the 10-20 system and one ECG channel at 200 Hz, one parquet file per recording. Units and recording devices are not documented in the files |
| Labels | Number of expert votes for seizure, LPD, GPD, LRDA, GRDA and "other", plus the majority class (`expert_consensus`) |
| Votes per sample | 1 to 28, median 3 *(train.csv)*. 39,946 samples (37.4%) have at least 10 votes, from 1,063 patients |
| Class mix (majority class, all samples) | seizure 19.6%, GRDA 17.7%, other 17.6%, GPD 15.6%, LRDA 15.6%, LPD 13.9% *(train.csv)*. With one window per recording and on the >= 10-vote test windows of this project, the mix is different (paper, Section III-D) |
| Identifiers | `patient_id`, `eeg_id`, `spectrogram_id` are pseudonymous integers. No names, dates, age or sex in the files |
| Demographics | Not in the files. *(source study)* reports for its training set of 1,950 patients a mean age of 47.7 years (SD 25.5) and 49.4% women (Table 1 of [2]); HMS has the same number of patients, but the match cannot be checked from the HMS files |
| Missing values | Some samples contain missing values (NaN). In this project a recording without all 19 electrodes is dropped, and missing values are set to the median of their chain (`src/hms_data.py`, `to_bipolar`) |
| Not used | Kaggle's precomputed spectrograms. The competition's test set is hidden: it can only be scored through Kaggle |

## 4. Collection

*(source study)* EEGs recorded at MGH during clinical care (6,095 EEGs from 2,711 patients in [2]), de-identified;
the study was approved by the Mass General Brigham Institutional Review Board (protocol 2013P001024), which waived
informed consent for this retrospective analysis. The HMS files give no recording dates, no clinical setting per
recording (ICU, ward, epilepsy unit) and no information on how the competition subset was drawn.

## 5. Labelling

Each sample was rated by experts who saw the 50 s EEG and the spectrograms of the surrounding minutes, and labelled its
central 10 s (Sun et al. [5]). *(source study)* 124 raters took part; the "high-quality" labels of [2] (>= 10 votes)
came from 20 fellowship-trained clinical neurophysiologists. The HMS files do not say which experts rated which
sample. Experts often disagree on these patterns (Jing et al. [3]), which is why this project uses the vote
distribution as the target.

## 6. Preprocessing in this project (protocol v2)

200 Hz kept; 60 Hz notch and 0.3-75 Hz band-pass; 16 longitudinal bipolar chains; central 10 s of each sample. One
primary window per recording for training (fixed seed); for validation and test, the other windows of a recording
whose central 10 s do not overlap a kept one. Standardisation statistics from training windows only. Details: paper
Sections III-A to III-C and `src/hms_data.py`.

## 7. Uses

Research on the classification of harmful EEG patterns, here: how the amount of labelled data changes each model
family's performance. Not suited for clinical decisions: single hospital, selected segments rather than continuous
recordings, no external validation.

## 8. Distribution and legal basis

Access through a Kaggle account after accepting the competition rules, which do not allow redistribution. No data
file is stored in this repository; `README.md` (Data) explains how to get it.

## 9. Maintenance

Kept by the competition organisers on Kaggle. The competition has ended; no updates are announced.

## 10. Limitations

- One hospital and one population: results may not transfer to other centres, devices or patient groups.
- Segments were chosen by the original annotation process, not sampled from continuous monitoring.
- No demographics, so fairness across sociodemographic groups cannot be assessed.
- Experts used 50 s of signal and spectrograms; the models of this project see 10 s.
- Label noise: most samples have few votes; the primary metric uses the >= 10-vote windows only.

## FAIR summary

| Principle | Status |
|---|---|
| Findable | Kaggle page and the DOI of the source study [2]; no dataset DOI or version number |
| Accessible | Controlled: Kaggle account and competition rules; metadata (this sheet, the Kaggle page) open |
| Interoperable | Open formats (CSV, Parquet); 10-20 electrode names; no units or controlled vocabulary for the signals |
| Reusable | Limited by the competition rules and by missing metadata (dates, devices, setting, demographics) |
