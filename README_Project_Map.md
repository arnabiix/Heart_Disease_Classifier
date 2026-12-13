# Project Folder Map

- `01_Project_References` - PS36 problem statement and literature synthesis.
- `02_Dataset` - HLS-CMDS source dataset and metadata.
- `03_Experiments/Scripts` - Steps 1-4 experiment scripts.
- `03_Experiments/Results` - Steps 1-4 result summaries and prediction files.
- `03_Experiments/Logs` - experiment run logs.
- `04_S1_S2_Segmentation/Scripts` - Step 5 Springer/Octave extraction script.
- `04_S1_S2_Segmentation/Results` - event CSV, run summary, manifest, and Step 5 notes.
- `04_S1_S2_Segmentation/Segments` - candidate WAV clips grouped by inherited recording label and event type.
- `04_S1_S2_Segmentation/Software` - bundled Springer code and runtime helpers.
- `05_Final_Report` - current filled report document.
- `06_Octave_Toolchain` - Octave runtime folder and archive.
- `99_Old_Submissions_Archive` - prior report and presentation files retained for reference.

See [README.md](README.md) for a repository overview and [PROJECT_WORK_REFERENCE.md](PROJECT_WORK_REFERENCE.md) for detailed experiment notes and report-writing reference.

## Important note

The Step 5 clips are model-generated S1/S2 candidates. HLS-CMDS has no S1/S2 ground-truth annotations in this project, so the candidates are not expert-verified segment labels.