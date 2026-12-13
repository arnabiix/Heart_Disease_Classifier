# Project Work Reference for Report Writing

This document is a detailed working record of the experiments available in this project folder. Use it as a source of facts and structure when preparing the final report or paper. It describes what the saved scripts and result files show; it does not claim that unrecorded experiments were completed.

## 1. Project focus

The project studies binary classification of heart-sound recordings into **Normal** and **Abnormal** classes using HLS-CMDS. The workflow began with a small selected subset for baseline experiments, then expanded the available set through deduplication, compared conventional data-augmentation approaches, and finally generated provisional S1/S2 candidate clips using a Springer hidden semi-Markov model (HSMM) segmentation workflow.

The work is exploratory. The data are imbalanced, the HLS-CMDS recordings used here are generated from a clinical manikin, and there is no independent patient cohort or HLS-CMDS S1/S2 ground-truth annotation in this project. The results should therefore be presented as a method-development study rather than as clinical validation.

## 2. Dataset and labels

### 2.1 Initial 50-recording subset

The selected subset contains:

| Label | Number of recordings |
|---|---:|
| Normal | 9 |
| Abnormal | 41 |
| **Total** | **50** |

The class distribution is strongly imbalanced: 82% of this subset is labeled Abnormal. This means raw accuracy alone can hide poor recognition of the Normal class.

### 2.2 Expanded deduplicated set

The expanded-set result metadata records 195 raw candidate files. After removing 88 exact duplicate files, the working set contains 107 unique recordings:

| Source | Unique recordings |
|---|---:|
| Standalone HS recordings | 50 |
| Isolated H components from Mix recordings | 57 |
| **Total** | **107** |

The resulting label counts are 12 Normal and 95 Abnormal. The expanded set is still highly imbalanced: approximately 11.2% Normal and 88.8% Abnormal.

The dataset itself is stored in `02_Dataset/HLS-CMDS/`. The unique-recording manifest for the segmentation stage is `04_S1_S2_Segmentation/Results/step5_unique_recordings.csv`.

## 3. Evaluation and metric meanings

The saved classifier experiments use **20 repeats of stratified 5-fold cross-validation**. Within each fold, scaling is fit on the training partition. The held-out fold is used to score each model, and the stored summaries report averages and standard deviations across repeats. The baseline logistic-regression experiments use L2 regularization, class weighting, and a 0.5 decision threshold.

The evaluated classifier families are:

- Logistic regression
- Radial-basis-function support vector machine (RBF SVM)
- Random forest

The report should define the positive class explicitly. In the prediction files, `1` denotes Abnormal and `0` denotes Normal. In this document, **Abnormal sensitivity** is the fraction of Abnormal recordings correctly detected, while **Normal specificity** is the fraction of Normal recordings correctly recognized.

Recommended metrics to report together:

- **Accuracy:** fraction of all predictions that are correct.
- **Abnormal sensitivity/recall:** fraction of Abnormal cases correctly classified.
- **Normal specificity:** fraction of Normal cases correctly classified.
- **Balanced accuracy:** average of sensitivity and specificity; more informative than accuracy under class imbalance.
- **Macro-F1:** average F1 across the two classes, giving each class equal weight.

Cross-validation folds and repeats reuse the same 50 or 107 source recordings. They are not independent test cohorts. The standard deviations describe variation across these repeated splits, not uncertainty across a population of new patients.

## 4. Work completed by stage

### Stage 1 - Baseline classification on 50 recordings

Two input representations were evaluated.

#### 1A. Whole-recording features

The entire recording is summarized with time-domain and spectral features. No S1/S2 event localization is applied in this half. Three classifier families were compared using the repeated stratified cross-validation setup.

| Model | Mean accuracy | Mean balanced accuracy | Mean Abnormal sensitivity | Mean Normal specificity | Mean macro-F1 |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 64.2% | 58.7% | 67.3% | 50.0% | 54.5% |
| RBF SVM | 58.6% | 57.4% | 59.3% | 55.6% | 51.3% |
| Random forest | 68.1% | 48.9% | 78.9% | 18.9% | 48.8% |

The random forest has the highest raw accuracy in this comparison, but its Normal specificity is only 18.9%. The logistic regression has the highest balanced accuracy among the three whole-recording models. This illustrates why reporting accuracy alone would give an incomplete picture.

#### 1B. Fixed-alternation pseudo-event features

A 40 ms RMS envelope is thresholded at median + 0.60 x (90th percentile - median). Gaps up to 80 ms are merged, candidate bursts must be at least 140 ms apart, and the first detected burst is forced to S1; later bursts alternate S2, S1, and so on. Features from odd- and even-position candidates are summarized separately for each recording. This is a deliberately crude fixed-start pseudo-event baseline: the detector finds sound bursts, not verified S1/S2 events, so it is not true S1/S2 segmentation.

| Model | Mean accuracy | Mean balanced accuracy | Mean Abnormal sensitivity | Mean Normal specificity | Mean macro-F1 |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 64.4% | 56.6% | 68.8% | 44.4% | 53.3% |
| RBF SVM | 67.2% | 63.7% | 69.1% | 58.3% | 58.2% |
| Random forest | 70.9% | 46.5% | 84.6% | 8.3% | 45.9% |

Within this representation, the RBF SVM has the best balanced accuracy and macro-F1. The random forest again gets relatively high accuracy by favoring the majority Abnormal class and has very low Normal specificity.

### Stage 2 - Conventional augmentation comparison on 50 recordings

This stage compares the same classifier families and the same evaluation structure against two conventional approaches:

1. **Waveform perturbation:** for each Normal training-fold recording, creates two variants using gain between 0.9 and 1.1, a zero-padded time shift of up to +/-250 ms, and additive Gaussian noise with standard deviation equal to 1% of the source RMS. Synthetic variants are created only from training-fold Normal recordings; evaluation is performed on real held-out recordings.
2. **Feature-space SMOTE:** after fitting standardization on the training fold, interpolates Normal feature vectors between a Normal training example and one of its three nearest Normal training neighbors. It creates enough synthetic feature rows to match the training-fold Abnormal count. It creates no audio recordings.

These methods are not generative AI, and they do not create clinically validated normal heart sounds. The Step 2 summary is stored in `03_Experiments/Results/step2_augmentation_results.json`.

The saved comparison shows that improvements are mixed. For example, in the whole-recording logistic-regression comparison, waveform perturbation increases mean accuracy from 64.2% to 66.5%, but balanced accuracy falls from 58.7% to 51.4% and Normal specificity falls from 50.0% to 27.8%. Thus, this accuracy increase does not mean the model became better balanced across the classes. Feature-space SMOTE also produces mixed changes, so it should be reported as an experiment rather than as a successful balancing solution.

### Stage 3 - Expanded, deduplicated dataset baseline

The standalone HS recordings and isolated H components from Mix were combined after exact-file deduplication, producing 107 unique recordings (12 Normal, 95 Abnormal). Whole-recording and fixed-alternation features were evaluated with logistic regression, RBF SVM, and random forest.

| Input representation | Model | Mean accuracy | Mean balanced accuracy | Mean Abnormal sensitivity | Mean Normal specificity | Mean macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| Whole recording | Logistic regression | 59.8% | 55.0% | 61.2% | 48.8% | 47.1% |
| Whole recording | RBF SVM | 55.0% | 56.2% | 54.6% | 57.9% | 45.3% |
| Whole recording | Random forest | 73.5% | 48.1% | 80.8% | 15.4% | 47.9% |
| Fixed alternation | Logistic regression | 62.3% | 50.6% | 65.7% | 35.4% | 46.4% |
| Fixed alternation | RBF SVM | 56.5% | 53.3% | 57.4% | 49.2% | 45.1% |
| Fixed alternation | Random forest | 80.5% | 50.3% | 89.3% | 11.3% | 50.2% |

On whole-recording features, the RBF SVM has the highest balanced accuracy of these three models, although that value is only 56.2%. In the fixed-alternation comparison, the RBF SVM also has the best balanced accuracy (53.3%). The random forest has the largest raw accuracies but very low Normal specificity, so it mainly reflects the class imbalance.

### Stage 4 - Augmentation comparison on the 107-recording set

The expanded-set experiments compare the unaugmented baseline with the same waveform perturbation and fold-local feature-space interpolation methods described in Stage 2. The held-out evaluation remains on real recordings. No synthetic audio is produced by feature-space interpolation.

The saved results do not show a consistent improvement across classes and metrics. For whole-recording logistic regression, waveform perturbation raises mean accuracy from 59.8% to 68.0%, while balanced accuracy falls from 55.0% to 49.8% and Normal specificity falls from 48.8% to 26.3%. Feature-space SMOTE gives whole-recording logistic regression 60.8% mean accuracy and 53.0% balanced accuracy, compared with 59.8% and 55.0% in the unaugmented baseline. This is a small accuracy gain alongside a lower balanced accuracy.

The appropriate conclusion is that these augmentation experiments have mixed effects, not that they solve the limited-Normal-data problem. Full per-model metrics and predictions are in `03_Experiments/Results/step4_expanded_augmentation_results.json` and the associated CSV files.

### Stage 5 - Provisional S1/S2 candidate segmentation

A Springer logistic-regression HSMM pipeline was run with Octave-compatible helper functions. It uses the Springer package's example training recordings and the bundled model to assign heart-sound states, then exports complete S1 and S2 candidate intervals from the HLS-CMDS recordings. The 107-recording manifest contains 12 Normal and 95 Abnormal recordings.

| Segmentation output | Count |
|---|---:|
| Complete S1 candidates | 1,794 |
| Complete S2 candidates | 1,790 |
| Total exported candidates | 3,584 |
| Boundary-touching runs excluded | 28 |

The event CSV records the source recording ID and diagnosis, event label, event index, start/end times, duration, sample indices, and segment path. WAV clips are grouped under `04_S1_S2_Segmentation/Segments/Normal_S1`, `Normal_S2`, `Abnormal_S1`, and `Abnormal_S2`.

A pipeline sanity check on one held-out annotated example supplied with the Springer package produced four-state sample-level accuracy of 0.9282. This is not an HLS-CMDS result and must not be presented as HLS S1/S2 segmentation accuracy. The HLS-CMDS clips do not contain ground-truth S1/S2 annotations for this work.

The bundled environment did not provide the wavelet function `wavedec`, so the wavelet feature was disabled and the same three-feature variant was used for Springer training and inference. This is not a full reproduction of the original MATLAB feature configuration.

## 5. Results in context

The experiments demonstrate a complete exploratory workflow across two data sizes and two feature representations, multiple conventional classifier families, two augmentation methods, and model-based S1/S2 candidate extraction. The results also show important methodological effects:

- Class imbalance makes overall accuracy an unreliable standalone measure.
- Adding recordings increases the set from 50 to 107, but the Normal class remains small (12 recordings).
- Whole-recording and fixed-alternation representations yield different scores; fixed alternation is only a heuristic and does not prove correct cycle alignment.
- Conventional augmentation does not consistently improve balanced performance.
- Model-generated S1/S2 candidates are useful for a later manually verified event-level study, but are not yet validated annotations.

Avoid selecting a single best accuracy without noting the class distribution and the other class-sensitive metrics. Avoid claiming that the model diagnoses disease or generalizes to real patients.

## 6. Current artifacts

### Sources and report

- `01_Project_References/PS36.pdf`
- `01_Project_References/literature_synthesis.pdf`
- `05_Final_Report/JISCE_Project_Report_Filled.docx`

### Steps 1-4

- Scripts: `03_Experiments/Scripts/`
- JSON experiment summaries: `03_Experiments/Results/`
- Prediction CSVs: `03_Experiments/Results/`
- Logs: `03_Experiments/Logs/`

### Step 5

- Extraction script: `04_S1_S2_Segmentation/Scripts/step5_run_springer_hls.m`
- Candidate event manifest: `04_S1_S2_Segmentation/Results/step5_s1_s2_segments.csv`
- Segmentation summary: `04_S1_S2_Segmentation/Results/step5_springer_hls_results.json`
- Unique recording list: `04_S1_S2_Segmentation/Results/step5_unique_recordings.csv`
- Provisional WAV clips: `04_S1_S2_Segmentation/Segments/`
- Explanatory notes: `04_S1_S2_Segmentation/Results/step5_s1_s2_README.md`

## 7. Suggested wording for the report

> We evaluated binary Normal-versus-Abnormal classification on an initial 50-recording subset and an expanded set of 107 exact-deduplicated recordings. Experiments compared whole-recording features with a fixed-alternation feature representation using logistic regression, RBF SVM, and random forest under repeated stratified five-fold cross-validation. Conventional waveform perturbation and fold-local feature-space interpolation were also compared. Because the datasets were small and imbalanced, results were interpreted using sensitivity, specificity, balanced accuracy, and macro-F1 in addition to accuracy. A Springer HSMM was used to extract provisional S1/S2 candidate events; because HLS-CMDS ground-truth S1/S2 annotations were unavailable, these events were not treated as verified segmentation labels.

Replace or supplement this paragraph with the institute's preferred methodology format and citations from the allowed literature synthesis. Do not report the validation accuracy from the single Springer example as a result on HLS-CMDS.

## 8. Work still needed for stronger claims

The current artifacts do not establish generalization to an independent patient population or accuracy of the HLS-CMDS S1/S2 boundaries. Stronger evidence would require, at minimum, expert-verified S1/S2 annotations on a subset of HLS-CMDS, a patient-independent train/test split or external dataset, and uncertainty analysis that accounts for the small number of Normal recordings. Any added generative-audio experiment would need a clearly documented generator, quality checks, leakage-safe splitting, and evaluation on untouched real recordings.