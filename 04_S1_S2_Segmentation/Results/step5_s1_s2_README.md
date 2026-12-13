# Step 5: provisional S1/S2 event extraction

## Outputs

- `step5_s1_s2_segments.csv` contains one row per exported event, including recording ID, original recording diagnosis, event type, start/end times, duration, sample indices, and relative WAV path.
- `../Segments/` contains the matching WAV clips, grouped into `Normal_S1`, `Normal_S2`, `Abnormal_S1`, and `Abnormal_S2`.
- `step5_springer_hls_results.json` records validation metrics and counts.
- `../Scripts/step5_run_springer_hls.m` reproduces the extraction with the bundled Octave runtime and Springer package.

## Results

The input manifest contains 107 exact-deduplicated recordings: 12 labeled Normal and 95 labeled Abnormal. The Springer HSMM assigned 1,794 complete S1 candidates and 1,790 complete S2 candidates. It excluded 28 S1/S2 runs touching a recording boundary. The CSV has 3,584 rows, and each row has a corresponding WAV clip.

As a pipeline sanity check, the implementation was evaluated on one held-out annotated example from the Springer package after training on its five example training recordings. The four-state sample-level accuracy was 0.9282. The actual-state by predicted-state confusion matrix (states 1–4) is:


```text
171  26   0   6
  1 341   3   0
  0  28 115   2
 20   2  34 951
```

## Interpretation limits

- These HLS-CMDS clips do not have S1/S2 ground-truth annotations. The extracted events are provisional Springer model assignments, not verified heart-cycle annotations.
- Event clips inherit the recording diagnosis. This does not mean each individual S1 or S2 event is independently abnormal.
- The package's wavelet feature was disabled because the bundled Octave environment does not provide `wavedec`; the same three-feature variant was used in training and inference. This is not a reproduction of the full MATLAB configuration.
- The 0.9282 validation result is from one annotated example and is not a robust estimate of generalization to HLS-CMDS.
- No generative samples were added in this stage.

For a paper, describe these as model-generated S1/S2 candidate segments, and present the annotated example result only as an implementation sanity check. Expert review or a separately annotated HLS-CMDS subset is needed before making claims about HLS segmentation accuracy.
