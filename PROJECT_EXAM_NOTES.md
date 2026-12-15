# Project Exam Notes - Heart-Sound Classification with HLS-CMDS

These are detailed revision notes describing the experiments that are actually present in this repository. They are arranged as **why, what, how, result, and interpretation** so the work can be explained in a project viva or exam. The last section is a plan for the next S1/S2 classification experiment; it has not been run yet.

## 1. The project in one minute

**Problem:** Use recorded phonocardiogram (PCG) audio to distinguish recordings labelled Normal from recordings labelled Abnormal.

**Dataset:** HLS-CMDS. The first experiment used 50 selected recordings (9 Normal, 41 Abnormal). A later expanded set used 107 exact-deduplicated recordings (12 Normal, 95 Abnormal).

**Approach so far:** Extract numerical features from complete recordings and from a deliberately crude burst-based fixed-alternation representation; compare logistic regression, RBF support vector machine, and random forest; test conventional augmentation; expand the data; then use a Springer hidden semi-Markov model (HSMM) to create provisional S1/S2 candidate clips.

**Main conclusion so far:** Class imbalance strongly affects results. Accuracy alone is misleading, and the present results are exploratory because the sets are small, repeated cross-validation reuses the same recordings, and the event clips do not have verified HLS-CMDS S1/S2 labels.

**What has not been done:** No generative-AI heart-sound synthesis, no expert verification of the extracted HLS S1/S2 boundaries, and no classifier trained on the extracted S1 and S2 clips yet.

## 2. Heart-sound basics needed to explain the project

A PCG is an acoustic recording of heart sounds. A simplified normal cardiac sequence is **S1, S2, S1, S2, ...** across repeated cardiac cycles. S1 is associated with closure of the mitral and tricuspid (atrioventricular) valves at the start of ventricular systole. S2 is associated with closure of the aortic and pulmonary (semilunar) valves at the end of systole and start of diastole. See [NCBI Bookshelf: Physiology, Heart Sounds](https://www.ncbi.nlm.nih.gov/books/NBK541010/) and [NCBI Bookshelf: Physiology, Cardiac Cycle](https://www.ncbi.nlm.nih.gov/books/NBK459327/).

### Important distinction

- **S1 and S2 identify event types/positions in the heart cycle.** They do not mean Normal and Abnormal.”
- A **recording diagnosis** labels the overall source recording. It does not automatically prove that every short clip from that recording is itself abnormal.
- A 15-second recording can contain many S1 and S2 events. The recording start may occur in the middle of a cycle, so its first sound event is not guaranteed to be S1.
- Correct segmentation needs a way to locate and identify event boundaries and labels. Simply alternating labels from the first detected burst is only an assumption-based baseline.

### Why separate S1 and S2 later?

S1 and S2 occur at different points in the cardiac cycle, are produced by different valve closures, and have different relationships to systole and diastole. A later experiment can ask whether their signal features differ between recordings labelled Normal and Abnormal. It must first create credible event candidates, avoid leakage between train and test recordings, and clearly state that the event label is inherited from the parent recording unless experts provide event-level ground truth.

## 3. What the current repository contains

- `01_Project_References/PS36.pdf` - project problem statement.
- `01_Project_References/literature_synthesis.pdf` - literature review/synthesis supplied for the project.
- `02_Dataset/HLS-CMDS/` - HLS-CMDS audio and metadata.
- `03_Experiments/Scripts/` - Steps 1-4 experiment scripts.
- `03_Experiments/Results/` - JSON experiment summaries, per-recording/fold prediction CSVs, and the unique-recording list used by the expanded set.
- `03_Experiments/Logs/` - saved run logs.
- `04_S1_S2_Segmentation/Scripts/step5_run_springer_hls.m` - Step 5 event extraction script.
- `04_S1_S2_Segmentation/Results/` - event CSV and JSON summary.
- `04_S1_S2_Segmentation/Segments/` - extracted candidate clips in `Normal_S1`, `Normal_S2`, `Abnormal_S1`, and `Abnormal_S2` folders.
- `04_S1_S2_Segmentation/Software/` - Springer package and compatibility/runtime helpers.
- `README.md` - repository overview and concise stage summary.

The Octave distribution itself is not stored in GitHub; it must be installed separately if the Step 5 script needs to be run again.

## 4. Dataset and class counts

### Initial selected set

| Recording label | Count | Share |
|---|---:|---:|
| Normal | 9 | 18% |
| Abnormal | 41 | 82% |
| **Total** | **50** | **100%** |

This set is small and skewed toward Abnormal. A model can score reasonably on accuracy while failing to identify Normal recordings.

### Expanded exact-deduplicated set

The experiment metadata records 195 raw candidate files. An exact-duplicate audit removed 88 exact duplicates, leaving 107 unique recordings:

| Source | Unique recordings |
|---|---:|
| Standalone HS recordings | 50 |
| Isolated H components from Mix recordings | 57 |
| **Total unique** | **107** |

| Recording label | Count | Share |
|---|---:|---:|
| Normal | 12 | about 11.2% |
| Abnormal | 95 | about 88.8% |
| **Total** | **107** | **100%** |

**How to explain the deduplication:** The candidates from the two sources were checked for exact duplicate audio files; identical files were not counted twice in the expanded set. This is exact-file deduplication, not proof that recordings from different files or subjects are clinically independent.

**Key limitation:** Even after expansion, the Normal class has only 12 recordings. Model scores and cross-validation folds can change noticeably when one or two Normal samples move between folds.

## 5. Signal features: what was calculated and why

The JavaScript experiment scripts decode WAV files and compute compact numerical summaries. The models receive feature vectors, rather than the raw audio waveform as a sequence.

### Whole-recording feature vector

The feature extractor uses 1,024-sample frames, a 512-sample hop, and a Hann window for spectral calculations. The vector has 27 features:

1. Whole-signal RMS and peak amplitude.
2. Mean and standard deviation of the signal zero-crossing indicator.
3. Mean and standard deviation of frame RMS (short-time energy).
4. Mean and standard deviation of frame zero-crossing rate.
5. Mean and standard deviation of spectral centroid (where spectral energy is concentrated).
6. Mean and standard deviation of spectral roll-off (the frequency below which 85% of spectral power falls).
7. Mean and standard deviation of spectral flatness (how noise-like versus tone-like the spectrum is).
8. Log-transformed total spectral energy.
9. Mean and standard deviation of relative spectral power in six bands: 0-50, 50-100, 100-200, 200-400, 400-800, and 800-2000 Hz.

**Why these features:** RMS and peak capture signal level; zero crossings and spectral descriptors summarize the waveform's frequency/texture; band-power fractions summarize where energy lies. They are compact and make classical classifiers practical on a small dataset. They also discard timing detail, which is a limitation for heart-cycle analysis.

### Fixed-alternation pseudo-event feature vector

This is a heuristic alternative representation and should not be called verified S1/S2 segmentation.

1. Calculate an RMS envelope using 40 ms frames, advanced by 20 ms.
2. Set the active threshold to `median + 0.60 x (90th percentile - median)` of the envelope.
3. Join active runs separated by gaps of up to 80 ms. Enforce a minimum 140 ms separation between candidate events.
4. Force the first detected event to be S1, then assign S2, S1, S2, etc.
5. Around the peak of each detected burst, calculate event features: RMS, peak amplitude, zero-crossing rate, spectral centroid, 85% roll-off, spectral flatness, and relative power in four bands (0-100, 100-400, 400-1000, 1000-2000 Hz).
6. Summarize odd-position and even-position events separately for each recording using feature means and standard deviations, plus event counts and duration summaries. This produces a 45-value pseudo-event feature vector per recording.

**Why test this at all?** It measures what happens under the mentor's “assume the first is S1” idea. It provides a deliberately simple comparison against whole-recording features and demonstrates why alignment matters.

**Why can it be wrong?** If recording begins during S2, the first event is mislabeled. A burst detector can miss quiet sounds, split one sound, merge adjacent sounds, or mistake noise for a heart sound. The labels alternate even when real physiology does not fit that assumption.

## 6. Classifiers and evaluation

### Models compared

- **Logistic regression:** linear decision boundary; the baseline uses L2 regularization and class weighting. In the saved code its regularization setting is lambda=1.
- **RBF SVM:** nonlinear boundary based on radial-basis-function similarity; the saved comparison uses C=1 and gamma=1/number-of-features, with class-weighted penalties.
- **Random forest:** ensemble of 100 shallow CART trees (maximum depth 4), using balanced bootstrap samples and a random subset of features at each split.

These are conventional machine-learning baselines. The experiments did not train a deep neural network from scratch.

### Repeated stratified cross-validation

The classifier experiments use 20 repeats of stratified 5-fold cross-validation:

1. Stratification distributes the class labels across five folds as evenly as possible.
2. In each fold, four folds are used to fit and one fold is held out for evaluation.
3. Feature standardization is fitted on the training fold only, then applied to its held-out fold.
4. Each recording is held out once in each repeat. The process is repeated with new fold assignments 20 times.
5. Saved metrics are the mean and standard deviation across repeats; prediction CSVs store per-recording predictions, repeat, fold, true label, predicted label, and abnormal-class probability.

This is useful for making better use of a small dataset, but it does not create new independent data. The repeated scores reuse the same 50 or 107 recordings, so they are not equivalent to testing on new people or a separate external cohort. Splitting was stratified by recording label; it was not a patient-grouped split.

### Metrics to explain at an exam

In the predictions, `1 = Abnormal` and `0 = Normal`.

- **Accuracy:** `(true Normal + true Abnormal) / all predictions`.
- **Abnormal sensitivity/recall:** fraction of Abnormal recordings correctly called Abnormal.
- **Normal specificity:** fraction of Normal recordings correctly called Normal.
- **Balanced accuracy:** average of Abnormal sensitivity and Normal specificity. It gives the two classes equal weight.
- **Macro-F1:** compute F1 for each class and average them equally.

Because 41/50 or 95/107 recordings are Abnormal, a model that mostly predicts Abnormal can have high accuracy but poor Normal specificity. Always interpret the class-sensitive metrics beside accuracy.

## 7. Experiments completed and their results

All table values below are mean percentages from the saved repeated-CV summaries; they are not external-test scores.

### Step 1A - Whole recording on 50 samples

| Model | Accuracy | Balanced accuracy | Abnormal sensitivity | Normal specificity | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 64.2 | 58.7 | 67.3 | 50.0 | 54.5 |
| RBF SVM | 58.6 | 57.4 | 59.3 | 55.6 | 51.3 |
| Random forest | 68.1 | 48.9 | 78.9 | 18.9 | 48.8 |

**Interpretation:** Logistic regression has the strongest balanced accuracy of these whole-recording models. Random forest has the largest accuracy but only 18.9% Normal specificity, so the raw accuracy hides poor recognition of the minority class.

### Step 1B - Fixed alternation on 50 samples

| Model | Accuracy | Balanced accuracy | Abnormal sensitivity | Normal specificity | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 64.4 | 56.6 | 68.8 | 44.4 | 53.3 |
| RBF SVM | 67.2 | 63.7 | 69.1 | 58.3 | 58.2 |
| Random forest | 70.9 | 46.5 | 84.6 | 8.3 | 45.9 |

**Interpretation:** RBF SVM gives the best balanced accuracy and macro-F1 for this heuristic representation. Random forest again has high accuracy but very poor Normal specificity. The result does not show that S1/S2 were correctly identified; it only scores the fixed-alternation representation against the recording-level class labels.

### Step 2 - Augmentation comparison on 50 samples

The comparison uses the same classifiers, feature sets, and cross-validation splits. Synthetic training data are made within a training fold only, and the held-out samples remain real recordings.

For whole-recording logistic regression:

| Training data | Accuracy | Balanced accuracy | Abnormal sensitivity | Normal specificity | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Original training data | 64.2 | 58.7 | 67.3 | 50.0 | 54.5 |
| Waveform perturbation | 66.5 | 51.4 | 75.0 | 27.8 | 50.7 |
| Feature-space SMOTE | 65.3 | 58.7 | 69.0 | 48.3 | 55.0 |

**Interpretation:** Waveform perturbation raises accuracy, but lowers balanced accuracy and Normal specificity in this model/input comparison. Feature-space SMOTE makes only small changes. Results vary across classifiers and feature representations; the experiments do not prove that augmentation solves the imbalance problem.

### Step 3 - Baseline on 107 unique recordings

| Input representation | Model | Accuracy | Balanced accuracy | Abnormal sensitivity | Normal specificity | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| Whole recording | Logistic regression | 59.8 | 55.0 | 61.2 | 48.8 | 47.1 |
| Whole recording | RBF SVM | 55.0 | 56.2 | 54.6 | 57.9 | 45.3 |
| Whole recording | Random forest | 73.5 | 48.1 | 80.8 | 15.4 | 47.9 |
| Fixed alternation | Logistic regression | 62.3 | 50.6 | 65.7 | 35.4 | 46.4 |
| Fixed alternation | RBF SVM | 56.5 | 53.3 | 57.4 | 49.2 | 45.1 |
| Fixed alternation | Random forest | 80.5 | 50.3 | 89.3 | 11.3 | 50.2 |

**Interpretation:** RBF SVM has the highest balanced accuracy in both feature representations, but the values are modest (56.2% and 53.3%). The random forest's 80.5% accuracy for fixed alternation comes with only 11.3% Normal specificity.

### Step 4 - Augmentation comparison on 107 recordings

For whole-recording logistic regression, the unaugmented baseline has 59.8% accuracy, 55.0% balanced accuracy, 61.2% Abnormal sensitivity, 48.8% Normal specificity, and 47.1% macro-F1.

- With **waveform perturbation**, means are 68.0% accuracy, 49.8% balanced accuracy, 73.3% sensitivity, 26.3% specificity, and 47.8% macro-F1.
- With **feature-space SMOTE**, means are 60.8% accuracy, 53.0% balanced accuracy, 63.1% sensitivity, 42.9% specificity, and 46.9% macro-F1.

**Interpretation:** Waveform perturbation again improves raw accuracy but makes class balance worse for this comparison. Feature-space interpolation gives a small accuracy improvement with lower balanced accuracy and specificity than baseline. Read all metrics together; do not claim augmentation succeeded just because accuracy rose.

## 8. Step 5 - How S1/S2 candidates were extracted

### Why use an HSMM?

A segmentation model tries to label the heart-sound signal over time, rather than assuming that every first burst is S1. The Springer HSMM is a published state-based segmentation approach bundled with example training recordings and annotations. A hidden semi-Markov model uses state probabilities and explicit state-duration behavior to assign a sequence of states to the audio.

### What the script does

1. Loads the bundled Springer example data.
2. Trains the Springer logistic-regression HSMM using example recordings with indices `[1, 47, 361, 402, 572]`.
3. Before processing HLS-CMDS, evaluates on the package's held-out annotated example at index `664`.
4. Resamples each HLS-CMDS recording to 1 kHz and runs the model to produce a four-state sequence.
5. Treats state 1 as an S1 candidate and state 3 as an S2 candidate. The other states are not exported as S1/S2 clips.
6. Excludes candidate runs that touch the beginning or end of the recording because they may be incomplete.
7. Maps sample boundaries back to the original sample rate, cuts WAV segments, and writes a CSV manifest.
8. Places each clip in one of four folders based on the event state and the **recording-level** diagnosis.

### Step 5 counts

The 107-recording manifest contains 12 Normal and 95 Abnormal recordings. The script exported 1,794 complete S1 candidates and 1,790 complete S2 candidates, for 3,584 event clips. It excluded 28 runs touching a recording boundary.

The CSV stores recording ID, parent recording label, event type, event index, start/end time, duration, original sample rate, sample indices, and relative clip path.

### What does the 0.9282 validation figure mean?

The 0.9282 (92.82%) accuracy is four-state, sample-level agreement on the single Springer annotated validation example, after training on the package's five example training recordings. It checks that the adapted pipeline produces plausible state output. It is **not** an HLS-CMDS result, not a Normal/Abnormal classifier result, and not proof that 92.82% of HLS S1/S2 boundaries are correct.

The bundled Octave environment lacked `wavedec`, so the wavelet feature was disabled. The same three-feature variant was used in training and inference, with compatibility helper functions for Octave. This is not a full reproduction of the original MATLAB feature configuration.

### Limits of the exported event folders

- HLS-CMDS has no expert S1/S2 ground-truth labels for these recordings in this project.
- The Springer output is a model-generated candidate segmentation and has not been manually reviewed here.
- A candidate clip inherits its recording's Normal/Abnormal label. This is weak supervision at event level, not an expert annotation that that particular S1 or S2 is abnormal.
- Thus the files are useful for building the next exploratory classifier, but the resulting event-classification scores must be described with this label limitation.

## 9. How to explain the results honestly

### Short oral-exam answer

> We started with a 50-recording HLS-CMDS subset containing 9 Normal and 41 Abnormal recordings. We compared whole-recording statistical/spectral features with a fixed-alternation pseudo-event representation, using logistic regression, RBF SVM, and random forest under repeated stratified five-fold cross-validation. We then tested training-fold-only waveform perturbation and feature-space SMOTE, expanded the unique set to 107 recordings after exact deduplication, repeated the baseline/augmentation comparisons, and used a Springer HSMM to export provisional S1/S2 event candidates. Because the data are imbalanced and small, and because HLS-CMDS S1/S2 ground truth was unavailable, the results are exploratory and are not clinical validation.

### Likely questions and answers

**Q: What are S1 and S2?**
A: S1 is mainly associated with mitral/tricuspid valve closure at the start of ventricular systole. S2 is associated with aortic/pulmonary valve closure at the end of systole and start of diastole. They are both normal heart-sound events; they do not mean healthy versus abnormal.

**Q: Why might the first recorded burst not be S1?**
A: A recording can start at any point in a cardiac cycle. The microphone or recording process does not synchronize the start to the physiology, so the first detected event could be S1, S2, a partial event, or noise.

**Q: Why did the fixed-alternation score matter?**
A: It provided an intentionally simple baseline for the first-is-S1 assumption. Its results illustrate that representation and alignment can affect classification. The burst detector did not verify the events, so it is not a real segmentation accuracy result.

**Q: Why compare three classifiers?**
A: They provide different decision boundaries: logistic regression is linear, RBF SVM is nonlinear, and random forest combines decision trees. Comparing them helps test whether a result depends on one model. It does not prove one model is best for other datasets.

**Q: Why isn't accuracy enough?**
A: Abnormal is the majority class. Predicting Abnormal often can produce high accuracy while missing most Normal recordings. Specificity, balanced accuracy, and macro-F1 help expose that.

**Q: Did the project use generative AI to create normal heart sounds?**
A: No. It tested conventional waveform perturbations (gain, short time shifts, small Gaussian noise) and feature-space interpolation. Neither is a generative-AI heart-sound model.

**Q: What is the main limitation of the 107-sample experiment?**
A: Only 12 recordings are Normal, and the 20 repeats reuse the same 107 recordings. This is not independent external validation and cannot establish performance on new patients.

**Q: Are the S1/S2 clips verified?**
A: No. They are candidates generated by the Springer model. There are no project ground-truth S1/S2 annotations for the HLS-CMDS clips, so expert review is still needed.

**Q: Does an Abnormal parent label prove every exported event is abnormal?**
A: No. The clip inherits its parent recording label, so its event label is weakly supervised at the recording level.

**Q: Did the project train a deep neural network from scratch?**
A: No. The saved classifiers are classical models based on hand-designed signal features. The Springer segmentation stage uses the provided Springer algorithm and example annotations, adapted for the available Octave environment.

## 10. Next work: classification using S1 and S2 separately (not completed)

This is the next proposed experiment after cloning the repository. Do not report it as completed until the models have been run and results saved.

### Planned workflow

1. Clone the latest GitHub `main` branch and install a compatible Octave runtime if needed.
2. Audit the S1/S2 CSV and clip folders: check file counts, durations, sample rates, empty/corrupt files, and agreement between manifest paths and disk.
3. Establish the analysis unit: one event clip per example. Create separate datasets for S1 and S2, each with Normal and Abnormal **parent recording** labels.
4. Split by parent recording ID **before** training. Every event from one parent recording must remain wholly within either training or test folds. Otherwise clips from the same recording can leak into both sets and inflate performance.
5. Start with simple features/classifiers (the current feature extractor and logistic regression, RBF SVM, random forest) and compare S1-only, S2-only, and combined S1+S2 results.
6. Keep any oversampling or waveform perturbation within training folds only. Evaluate on real held-out clips from recordings not used for training.
7. Report per-class counts, accuracy, sensitivity, specificity, balanced accuracy, macro-F1, confusion matrix, and uncertainty across recording-level folds. Include the parent-label caveat.
8. If possible, get a subset of events manually annotated by a qualified reviewer. Use these annotations to evaluate segmentation correctness separately from the recording-level classifier.

### Why recording-level splitting is essential

Each recording may yield many similar S1 and S2 clips. If clips from the same recording appear in both training and test partitions, the model can recognize recording-specific noise, microphone placement, or signal level rather than disease-related properties. Split at the recording (and patient, if patient IDs are available) level first, then assign all child segments to that split.

### Claims to avoid until further validation

- “The system accurately diagnoses heart disease.”
- “The extracted S1/S2 labels are ground truth.”
- “The event classifier generalizes to patients” when only HLS-CMDS recordings and parent labels were used.
- Reporting the Springer example's 92.82% accuracy as HLS-CMDS segmentation accuracy.

## 11. Key artifacts for the exam

- Initial baseline and comparisons: `03_Experiments/Results/step1_whole_recording_results.json`.
- Initial augmentation comparisons: `03_Experiments/Results/step2_augmentation_results.json`.
- Expanded-set baseline: `03_Experiments/Results/step3_expanded_heart_results.json`.
- Expanded-set augmentation: `03_Experiments/Results/step4_expanded_augmentation_results.json` and `step4_expanded_augmentation_summary.json`.
- Step 5 event manifest: `04_S1_S2_Segmentation/Results/step5_s1_s2_segments.csv`.
- Step 5 summary: `04_S1_S2_Segmentation/Results/step5_springer_hls_results.json`.
- Actual event WAVs: `04_S1_S2_Segmentation/Segments/`.
- Experiment scripts: `03_Experiments/Scripts/` and `04_S1_S2_Segmentation/Scripts/`.
