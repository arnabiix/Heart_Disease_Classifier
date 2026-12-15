# HLS-CMDS Heart Sound Classification

Final-year major project exploring binary classification of heart-sound recordings as **Normal** or **Abnormal** using HLS-CMDS, with an additional exploratory S1/S2 candidate-segmentation workflow.

> This is an academic experiment, not a clinically validated diagnostic system. The dataset is small and strongly imbalanced. The HLS-CMDS recordings used here have no ground-truth S1/S2 annotations for this project.

## Work completed

1. **Initial baseline:** compared whole-recording features and a fixed-alternation pseudo-event representation on 50 recordings (9 Normal, 41 Abnormal).
2. **Augmentation comparison:** tested conventional waveform perturbation and feature-space SMOTE on the initial set. These are not generative-AI methods; feature-space SMOTE does not create audio.
3. **Expanded data:** combined standalone HS recordings and isolated heart-sound components from Mix, removed exact duplicates, and formed a 107-recording set (12 Normal, 95 Abnormal).
4. **Expanded experiments:** repeated classifier and augmentation comparisons on the deduplicated set.
5. **Candidate segmentation:** used a Springer HSMM workflow to extract provisional S1/S2 candidate clips from the expanded set.

## Repository layout

- `01_Project_References/` - PS36 problem statement and literature synthesis.
- `02_Dataset/HLS-CMDS/` - source audio and metadata.
- `03_Experiments/Scripts/` - Steps 1-4 JavaScript experiment scripts.
- `03_Experiments/Results/` - JSON summaries and prediction CSV files.
- `03_Experiments/Logs/` - experiment logs.
- `04_S1_S2_Segmentation/Scripts/` - Step 5 Springer/Octave script.
- `04_S1_S2_Segmentation/Results/` - event manifest, summary, and segmentation notes.
- `04_S1_S2_Segmentation/Segments/` - candidate WAV clips grouped as Normal/Abnormal S1/S2.
- `04_S1_S2_Segmentation/Software/` - bundled Springer code and Octave runtime helpers.

## Running the scripts

Run scripts from the repository root so their relative paths resolve correctly. Steps 1-4 are under `03_Experiments/Scripts/`; Step 5 is `04_S1_S2_Segmentation/Scripts/step5_run_springer_hls.m`. Outputs are written under the matching `Results/` folders; Step 5 also writes clips under `04_S1_S2_Segmentation/Segments/`.

## Interpretation notes

- Repeated stratified five-fold cross-validation reuses the same small set of recordings; it is not external validation.
- Because most samples are Abnormal, accuracy should be reported with sensitivity, specificity, balanced accuracy, and macro-F1.
- The fixed-alternation experiment assumes the first detected burst is S1. It does not verify that events are true S1 or S2.
- Step 5 clips are model-assigned candidates and inherit their parent recording label. They are not expert-verified segment annotations.
- The Step 5 accuracy of 0.9282 is a sanity check on one annotated Springer example, not HLS-CMDS segmentation performance.
- No generative-AI heart sounds were produced in the saved experiments.

See `04_S1_S2_Segmentation/Results/step5_s1_s2_README.md` for Step 5-specific details and limitations.