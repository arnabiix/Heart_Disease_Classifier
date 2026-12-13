# HLS-CMDS Heart Sound Classification Project

This repository contains the working experiments for a final-year major project on classifying heart-sound recordings as **Normal** or **Abnormal**, using the HLS-CMDS dataset. It also contains an exploratory S1/S2 candidate-segmentation stage.

> **Research status:** This is an experimental academic project, not a clinically validated diagnostic system. The dataset is small and imbalanced, and HLS-CMDS recordings do not have ground-truth S1/S2 annotations for this work.

## Project at a glance

The work was organized into five experimental stages:

1. Build a baseline using 50 selected recordings (9 Normal, 41 Abnormal), comparing whole-recording features with a fixed-alternation assumption.
2. Compare the baseline with conventional waveform perturbation and feature-space SMOTE experiments. These experiments do not use generative AI and do not create new heart-sound recordings.
3. Expand the source set by deduplicating standalone recordings and isolated heart-sound components from the mixed recordings. The resulting set contains 107 recordings (12 Normal, 95 Abnormal).
4. Repeat baseline and augmentation comparisons on the 107-recording set.
5. Use a Springer HSMM implementation to produce provisional S1/S2 candidate segments and organize them by the parent recording label.

## Repository layout

- `01_Project_References/` - PS36 problem statement and literature synthesis.
- `02_Dataset/HLS-CMDS/` - HLS-CMDS data and metadata.
- `03_Experiments/Scripts/` - JavaScript scripts for whole-recording and expanded-set experiments.
- `03_Experiments/Results/` - experiment JSON summaries and prediction CSV files.
- `03_Experiments/Logs/` - run logs.
- `04_S1_S2_Segmentation/Scripts/` - Springer/Octave segmentation script.
- `04_S1_S2_Segmentation/Results/` - segmentation manifest, summary, and notes. Invalid-run outputs are under `Archive_Invalid_Runs/`.
- `04_S1_S2_Segmentation/Segments/` - exported candidate WAV segments grouped into Normal/Abnormal S1/S2 folders.
- `04_S1_S2_Segmentation/Software/` - bundled Springer code and runtime helpers.
- `05_Final_Report/` - current filled project report template.
- `06_Octave_Toolchain/` - Octave toolchain folder and archive.
- `99_Old_Submissions_Archive/` - earlier reports and presentations retained for reference.
- [`PROJECT_WORK_REFERENCE.md`](PROJECT_WORK_REFERENCE.md) - detailed experiment-by-experiment notes, results, interpretation, and limitations for preparing the report.

## Reproducing the experiments

The scripts use the repository root as their working directory. Run them with the project root as the current directory so the relative dataset and output paths resolve correctly.

- Steps 1-4: see `03_Experiments/Scripts/`.
- Step 5: see `04_S1_S2_Segmentation/Scripts/step5_run_springer_hls.m`.

The scripts write their outputs under the corresponding `Results/` folders. Step 5 writes WAV files under `04_S1_S2_Segmentation/Segments/`.

The scripts and dependencies are included as project artifacts; runtime requirements depend on the JavaScript and Octave installations available on the machine. No experiment was rerun when this README was prepared.

## Key interpretation cautions

- A high accuracy can be misleading when most recordings are Abnormal. Report sensitivity, specificity, balanced accuracy, and macro-F1 alongside accuracy.
- Repeated cross-validation reuses the same small recording set. It is not an independent external test and does not establish performance on new patients.
- The fixed-alternation experiment assumes an S1/S2-like order and is not equivalent to ground-truth S1/S2 segmentation.
- Step 5 output consists of model-assigned candidate events. The recording-level diagnosis is inherited by each event; this does not prove that each event is itself abnormal.
- The Step 5 validation accuracy of 0.9282 is a pipeline sanity check on one annotated Springer example, not a measured HLS-CMDS segmentation accuracy.
- No generative-AI heart sounds were produced in the recorded experiments.

See [`PROJECT_WORK_REFERENCE.md`](PROJECT_WORK_REFERENCE.md) for full methods and result summaries.