# HLS-CMDS Heart-Sound Classification Project

This repository contains the working code, data, experiment outputs, and detailed notes for a final-year major project on binary classification of phonocardiogram (PCG) recordings as **Normal** or **Abnormal**. The current workflow also includes an exploratory method for extracting S1/S2 candidate events.

> **Research status:** These results are exploratory. They do not establish a clinical diagnostic system or performance on a patient population. The recording sets are small and imbalanced, and the S1/S2 clips produced here are model-assigned candidates rather than expert-verified annotations.

## Detailed exam notes

See [PROJECT_EXAM_NOTES.md](PROJECT_EXAM_NOTES.md) for detailed study notes covering why each experiment was run, how it was implemented, the results, S1/S2 basics, limitations, likely viva questions, and the next S1/S2 classification plan.

## Project stages and work completed

### Stage 1 - Baseline on the initial 50 recordings

The initial selected subset contains **9 Normal** and **41 Abnormal** recordings. Two representations were compared:

1. **Whole recording:** time-domain and spectral summary features are calculated from the complete recording, without aligning to S1 or S2.
2. **Fixed-alternation pseudo-events:** an RMS envelope with a 40 ms window is thresholded at median + 0.60 x (90th percentile - median). Gaps up to 80 ms are merged, candidate bursts must be at least 140 ms apart, and the first candidate is forced to S1. Later bursts are alternated S2, S1, and so on. Features from odd- and even-position bursts are summarized separately.

The second representation intentionally tests the assumption that the recording begins at S1. It detects candidate bursts and alternates their labels; it does **not** verify the true physiological identity of S1/S2.

Logistic regression, RBF SVM, and random forest were compared. Results below are mean percentages over repeated cross-validation splits.

| Input representation | Classifier | Accuracy | Balanced accuracy | Abnormal sensitivity | Normal specificity | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| Whole recording | Logistic regression | 64.2 | 58.7 | 67.3 | 50.0 | 54.5 |
| Whole recording | RBF SVM | 58.6 | 57.4 | 59.3 | 55.6 | 51.3 |
| Whole recording | Random forest | 68.1 | 48.9 | 78.9 | 18.9 | 48.8 |
| Fixed alternation | Logistic regression | 64.4 | 56.6 | 68.8 | 44.4 | 53.3 |
| Fixed alternation | RBF SVM | 67.2 | 63.7 | 69.1 | 58.3 | 58.2 |
| Fixed alternation | Random forest | 70.9 | 46.5 | 84.6 | 8.3 | 45.9 |

In the whole-recording comparison, logistic regression has the highest balanced accuracy. In the fixed-alternation comparison, RBF SVM has the highest balanced accuracy and macro-F1. Random forest has the highest raw accuracy in both groups, but low Normal specificity; this shows why accuracy alone is not sufficient for this imbalanced dataset.

### Stage 2 - Conventional augmentation on the initial 50 recordings

Two training-only approaches were compared with the baseline. All model evaluation remained on real held-out recordings.

- **Waveform perturbation:** for each Normal training-fold recording, two variants are produced using gain from 0.9 to 1.1, zero-padded time shift up to +/-250 ms, and additive Gaussian noise with standard deviation equal to 1% of the source RMS.
- **Feature-space SMOTE:** after standardizing from the training fold only, Normal feature vectors are interpolated between a Normal training row and one of its three nearest Normal training neighbors, until the number of synthetic Normal feature rows matches the Abnormal training count. This creates no audio.

Neither method is generative AI. No new clinically realistic or generated heart sounds were created. Selected whole-recording logistic-regression results:

| Training approach | Accuracy | Balanced accuracy | Abnormal sensitivity | Normal specificity | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| No augmentation | 64.2 | 58.7 | 67.3 | 50.0 | 54.5 |
| Waveform perturbation | 66.5 | 51.4 | 75.0 | 27.8 | 50.7 |
| Feature-space SMOTE | 65.3 | 58.7 | 69.0 | 48.3 | 55.0 |

Waveform perturbation raises raw accuracy but reduces balanced accuracy and Normal specificity for this example. Feature-space SMOTE gives only a small change. Effects vary by classifier and representation, so augmentation is reported as an experiment, not a demonstrated solution to class imbalance.

### Stage 3 - Expanded and deduplicated recording set

The expanded set combines standalone HS recordings and isolated H components from Mix. The experiment metadata lists 195 raw candidate files; removing 88 exact duplicate files leaves **107 unique recordings**:

| Source | Unique recordings |
|---|---:|
| Standalone HS | 50 |
| Isolated H components from Mix | 57 |
| **Total** | **107** |

The class counts are **12 Normal** and **95 Abnormal**. The Normal class is approximately 11.2% of the set, so the expanded set remains substantially imbalanced. The same three classifier families and both representations were compared.

| Input representation | Classifier | Accuracy | Balanced accuracy | Abnormal sensitivity | Normal specificity | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| Whole recording | Logistic regression | 59.8 | 55.0 | 61.2 | 48.8 | 47.1 |
| Whole recording | RBF SVM | 55.0 | 56.2 | 54.6 | 57.9 | 45.3 |
| Whole recording | Random forest | 73.5 | 48.1 | 80.8 | 15.4 | 47.9 |
| Fixed alternation | Logistic regression | 62.3 | 50.6 | 65.7 | 35.4 | 46.4 |
| Fixed alternation | RBF SVM | 56.5 | 53.3 | 57.4 | 49.2 | 45.1 |
| Fixed alternation | Random forest | 80.5 | 50.3 | 89.3 | 11.3 | 50.2 |

On whole-recording features, RBF SVM has the highest balanced accuracy of these models (56.2%). On fixed-alternation features, RBF SVM again has the highest balanced accuracy (53.3%). The random forest raw accuracy is higher, but its Normal specificity is low.

### Stage 4 - Augmentation on the expanded set

Waveform perturbation and feature-space SMOTE were repeated on the 107-recording set. Synthetic examples are created within training folds; testing is on real held-out recordings. No synthetic audio is produced by feature-space SMOTE.

For whole-recording logistic regression, waveform perturbation changes mean accuracy from **59.8% to 68.0%**, while balanced accuracy changes from **55.0% to 49.8%** and Normal specificity from **48.8% to 26.3%**. Feature-space SMOTE gives **60.8% accuracy** and **53.0% balanced accuracy**, compared with 59.8% and 55.0% for the unaugmented baseline. Other classifier/representation combinations also vary; the saved results do not show a consistent improvement across classes and metrics.

Detailed results and per-recording predictions are in `03_Experiments/Results/step4_expanded_augmentation_results.json` and the associated CSV files.

### Stage 5 - Provisional S1/S2 candidate extraction

A Springer logistic-regression hidden semi-Markov model (HSMM) workflow was adapted to run with the bundled Octave-compatible helpers. The 107-recording manifest is processed, and complete candidate S1/S2 intervals are exported as WAV clips, grouped by event label and the parent recording diagnosis.

| Output | Count |
|---|---:|
| Complete S1 candidates | 1,794 |
| Complete S2 candidates | 1,790 |
| Total exported candidates | 3,584 |
| Boundary-touching runs excluded | 28 |

The event CSV includes the recording ID and recording-level label, event type and index, start/end times, duration, sample indices, and segment path. The four output folders are `Normal_S1`, `Normal_S2`, `Abnormal_S1`, and `Abnormal_S2` under `04_S1_S2_Segmentation/Segments/`.

A compatibility sanity check on one held-out annotated example from the Springer package produced **0.9282 four-state sample-level accuracy**. This is a check on the implementation using the package's example data; it is **not** an HLS-CMDS segmentation score. The wavelet feature was disabled because the bundled Octave environment lacks `wavedec`; the same three-feature variant was used for training and inference, so this is not a full reproduction of the original MATLAB configuration.

## Evaluation setup

The classifier results use **20 repeats of stratified 5-fold cross-validation**. Data scaling is fit on the training fold only, and each held-out fold is evaluated on real recordings. Baseline logistic regression uses L2 regularization, class weighting, and a 0.5 decision threshold. The prediction files encode `1` as Abnormal and `0` as Normal.

Metrics are shown as percentages:

- **Accuracy:** fraction of all predictions that are correct.
- **Abnormal sensitivity:** fraction of Abnormal recordings correctly classified.
- **Normal specificity:** fraction of Normal recordings correctly classified.
- **Balanced accuracy:** average of sensitivity and specificity.
- **Macro-F1:** F1 averaged equally across the two classes.

Repeated cross-validation reuses the same small recordings; repeats are not independent external tests. Variation across folds does not estimate performance across new patients. Because most recordings are Abnormal, accuracy should always be interpreted together with Normal specificity, balanced accuracy, and macro-F1.

## Project references

The problem statement and literature synthesis are in `01_Project_References/`. Read them for the project scope and paper context.

## Project structure

- `01_Project_References/` - PS36 problem statement and literature synthesis.
- `02_Dataset/HLS-CMDS/` - dataset audio and metadata.
- `03_Experiments/Scripts/` - JavaScript scripts for Steps 1-4.
- `03_Experiments/Results/` - result JSON files and prediction CSVs.
- `03_Experiments/Logs/` - saved experiment logs.
- `04_S1_S2_Segmentation/Scripts/` - Step 5 extraction script.
- `04_S1_S2_Segmentation/Results/` - segmentation CSV, JSON summary, and unique-recording manifest.
- `04_S1_S2_Segmentation/Segments/` - exported candidate WAV clips.
- `04_S1_S2_Segmentation/Software/` - bundled Springer code and Octave helper functions.

## Running the experiments

Run scripts from the repository root because paths are relative to the root folder.

- Steps 1-4: scripts are under `03_Experiments/Scripts/`; they read audio and metadata under `02_Dataset/HLS-CMDS/` and write outputs under `03_Experiments/Results/`.
- Step 5: run `04_S1_S2_Segmentation/Scripts/step5_run_springer_hls.m` with the bundled Octave/Springer software available. It reads the manifest in `04_S1_S2_Segmentation/Results/`, accesses the dataset under `02_Dataset/HLS-CMDS/`, and writes candidate clips and result files under `04_S1_S2_Segmentation/`.

Detailed revision notes are in `PROJECT_EXAM_NOTES.md`. The Octave distribution itself is not stored in the repository; install a compatible Octave environment separately. The scripts are included, but no experiment was re-run when this README was updated.

## Limitations and next steps

- The sample counts, especially the 9 and 12 Normal recordings, are too small for strong generalization claims.
- Repeated cross-validation on these same records is not an independent external validation.
- HLS-CMDS is generated from a clinical manikin rather than a patient cohort.
- The fixed-alternation representation forces the first detected burst to S1 and cannot establish correct S1/S2 identity.
- HLS-CMDS has no S1/S2 ground-truth annotations for these clips. The Springer output is provisional and should be expert-reviewed before being used as ground truth.
- Each candidate clip inherits the diagnosis of its parent recording. That does not establish that the individual S1/S2 event is itself abnormal.
- No generative-AI audio experiment has been completed.

A stronger next study would use expert-verified S1/S2 boundaries on a subset, patient-independent or external evaluation, and uncertainty estimates suited to the small number of Normal recordings.