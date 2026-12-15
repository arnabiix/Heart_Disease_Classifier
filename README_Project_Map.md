# Project Folder Map

This map describes the folders tracked in this GitHub repository.

- `01_Project_References/` - PS36 problem statement and literature synthesis PDFs.
- `02_Dataset/HLS-CMDS/` - HLS-CMDS heart, lung, and mixed-sound recordings with dataset notes.
- `03_Experiments/Scripts/` - scripts for Steps 1-4.
- `03_Experiments/Results/` - experiment summaries, prediction files, and result tables for Steps 1-4.
- `03_Experiments/Logs/` - experiment run logs.
- `04_S1_S2_Segmentation/Scripts/` - Step 5 segmentation run script.
- `04_S1_S2_Segmentation/Results/` - S1/S2 event tables, run notes, and manifests.
- `04_S1_S2_Segmentation/Segments/` - extracted candidate WAV clips grouped by inherited recording label and event type.
- `04_S1_S2_Segmentation/Software/` - Springer segmentation code and runtime helpers used for Step 5.
- `05_Final_Report/` - current project report and its `Report_Figures/` images.
- `06_Presentation/` - `PS36_Heart_Sound_Project_Presentation_Lit_Gaps_Plan.pptx` is the updated 29-slide deck; PNG illustrations show the S1/S2 cycle and current experimental plan.

At the repository root:

- `README.md` - short project overview and status.
- `PROJECT_WORK_REFERENCE.md` - detailed work record and report-writing reference.
- `README_Project_Map.md` - this folder guide.
- `.gitignore` - excludes local temporary build files, the installed Octave distribution, old submissions, and macOS metadata.

The installed Octave toolchain, temporary report-rendering/build files, and old submission archive remain on the local computer and are not tracked in this repository.

The Step 5 clips are algorithm-generated S1/S2 candidates. The project does not have expert-verified S1/S2 ground-truth annotations for HLS-CMDS, so these clips must not be presented as confirmed event labels.
