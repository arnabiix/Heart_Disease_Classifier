% Apply the Springer logistic-regression HSMM to the deduplicated HLS heart set.
% Run from the project root with the bundled Octave runtime and signal/statistics packages.
root_dir = pwd();
runtime_dir = fullfile(root_dir, '04_S1_S2_Segmentation', 'Software', 'SpringerRuntime');
springer_dir = fullfile(root_dir, '04_S1_S2_Segmentation', 'Software', 'SpringerPackage', 'SpringerSegmentationCode');
addpath(runtime_dir, '-begin');
addpath(genpath(springer_dir), '-end');
pkg load signal;
pkg load statistics;

Fs = 1000;
data_file = fullfile(springer_dir, 'example_data.mat');
d = load(data_file);
train_idx = [1 47 361 402 572];
validation_idx = 664;
[B_matrix, pi_vector, total_obs_distribution] = trainSpringerSegmentationAlgorithm( ...
  d.example_data.example_audio_data(train_idx), ...
  d.example_data.example_annotations(train_idx, :), Fs, false);

% Sanity-check on the official held-out annotated example before touching HLS.
validation_audio = d.example_data.example_audio_data{validation_idx}(:);
validation_annotations = d.example_data.example_annotations(validation_idx, :);
[validation_features, feature_fs] = getSpringerPCGFeatures(validation_audio, Fs);
reference = labelPCGStates(validation_features(:, 1), validation_annotations{1}, ...
                           validation_annotations{2}, feature_fs, false);
validation_states = runSpringerSegmentationAlgorithm(validation_audio, Fs, ...
  B_matrix, pi_vector, total_obs_distribution, false);
validation_audio_ix = min(numel(validation_states), ...
  max(1, round((0:numel(reference)-1)' * Fs / feature_fs) + 1));
predicted = validation_states(validation_audio_ix);
confusion = accumarray([reference(:), predicted(:)], 1, [4 4]);
validation_accuracy = mean(reference(:) == predicted(:));
if !isfinite(validation_accuracy) || validation_accuracy < 0.6 || ...
   numel(validation_states) != numel(validation_audio)
  error('Springer validation failed basic output checks; stopping before HLS segmentation.');
end

% Read the exact 107-recording, exact-deduplicated manifest made in Step 3.
manifest_file = fullfile(root_dir, '04_S1_S2_Segmentation', 'Results', 'step5_unique_recordings.csv');
fid = fopen(manifest_file, 'r');
if fid < 0, error('Could not open %s', manifest_file); end
fgetl(fid);
manifest = textscan(fid, '%s%s', 'Delimiter', ',', 'CollectOutput', false);
fclose(fid);
record_ids = manifest{1};
record_labels = manifest{2};
if numel(record_ids) != 107, error('Expected 107 unique heart recordings; found %d.', numel(record_ids)); end

out_dir = fullfile(root_dir, '04_S1_S2_Segmentation', 'Segments');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
for group = {'Normal_S1','Abnormal_S1','Normal_S2','Abnormal_S2'}
  group_dir = fullfile(out_dir, group{1});
  if ~exist(group_dir, 'dir'), mkdir(group_dir); end
end
csv_file = fullfile(root_dir, '04_S1_S2_Segmentation', 'Results', 'step5_s1_s2_segments.csv');
csv_id = fopen(csv_file, 'w');
fprintf(csv_id, ['recording_id,recording_label,event_label,event_index,start_time_s,end_time_s,' ...
                 'duration_s,original_sample_rate,start_sample,end_sample,segment_file\n']);

recording_counts = zeros(numel(record_ids), 4); % S1, S2, boundary-excluded, total candidate runs
for r = 1:numel(record_ids)
  id = record_ids{r};
  label = record_labels{r};
  standalone_file = fullfile(root_dir, '02_Dataset', 'HLS-CMDS', 'HS', 'HS', [id '.wav']);
  mixed_heart_file = fullfile(root_dir, '02_Dataset', 'HLS-CMDS', 'Mix', 'Mix', [id '.wav']);
  if exist(standalone_file, 'file')
    wav_file = standalone_file;
  elseif exist(mixed_heart_file, 'file')
    wav_file = mixed_heart_file;
  else
    error('Could not find WAV for %s', id);
  end
  [audio, original_fs] = audioread(wav_file);
  if columns(audio) > 1, audio = mean(audio, 2); end
  audio = audio(:);
  audio_1k = resample(audio, Fs, original_fs);
  states = runSpringerSegmentationAlgorithm(audio_1k, Fs, B_matrix, ...
    pi_vector, total_obs_distribution, false);
  if numel(states) != numel(audio_1k), error('State length mismatch for %s', id); end

  boundaries = [1; find(diff(states) != 0) + 1; numel(states) + 1];
  event_index = [0 0];
  recording_counts(r, 4) = numel(boundaries) - 1;
  for j = 1:numel(boundaries)-1
    first = boundaries(j);
    last = boundaries(j+1) - 1;
    state = states(first);
    if state != 1 && state != 3, continue; end
    if first == 1 || last == numel(states)
      recording_counts(r, 3) += 1;
      continue;
    end
    kind = 'S1';
    col = 1;
    if state == 3, kind = 'S2'; col = 2; end
    event_index(col) += 1;
    recording_counts(r, col) += 1;
    class_label = 'Abnormal';
    if strcmp(label, 'Normal'), class_label = 'Normal'; end
    group = [class_label '_' kind];
    start_sample = max(1, round((first - 1) * original_fs / Fs) + 1);
    end_sample = min(numel(audio), round(last * original_fs / Fs));
    if end_sample < start_sample, continue; end
    segment = audio(start_sample:end_sample);
    segment_file = sprintf('%s_%s_%04d.wav', id, kind, event_index(col));
    relative_file = fullfile(group, segment_file);
    audiowrite(fullfile(out_dir, relative_file), segment, original_fs);
    fprintf(csv_id, '%s,%s,%s,%d,%.4f,%.4f,%.4f,%d,%d,%d,%s\n', ...
      id, label, kind, event_index(col), (first-1)/Fs, last/Fs, ...
      (last-first+1)/Fs, original_fs, start_sample, end_sample, relative_file);
  end
end
fclose(csv_id);

result = struct();
result.method = 'Springer logistic-regression HSMM; official example training indices [1 47 361 402 572]; external annotated example index 664 used as an implementation sanity check.';
result.compatibility = 'Wavelet feature disabled because bundled Octave lacks wavedec; 3-feature Springer variant used for both training and inference. Octave spectrogram/mnrval compatibility functions are in step5_springer_runtime.';
result.validation_accuracy = validation_accuracy;
result.validation_confusion_actual_by_predicted = confusion;
result.validation_feature_rate_hz = feature_fs;
result.samples = numel(record_ids);
result.class_counts = struct('Normal', sum(strcmp(record_labels, 'Normal')), ...
  'Abnormal', sum(!strcmp(record_labels, 'Normal')));
result.complete_boundary_events = struct('S1', sum(recording_counts(:,1)), ...
  'S2', sum(recording_counts(:,2)));
result.excluded_boundary_events = sum(recording_counts(:,3));
result.mean_candidate_runs_per_recording = mean(recording_counts(:,4));
result.caveat = 'HLS-CMDS has no S1/S2 ground-truth annotations. Segments are model-assigned candidates; event labels are inherited from recording-level labels and do not establish that each event itself is abnormal.';
json_file = fullfile(root_dir, '04_S1_S2_Segmentation', 'Results', 'step5_springer_hls_results.json');
fid = fopen(json_file, 'w');
fwrite(fid, jsonencode(result), 'char');
fclose(fid);
fprintf('Validation state accuracy: %.4f\n', validation_accuracy);
fprintf('Unique HLS recordings segmented: %d (%d Normal, %d Abnormal)\n', ...
  numel(record_ids), result.class_counts.Normal, result.class_counts.Abnormal);
fprintf('Boundary-complete candidate events: S1=%d, S2=%d; excluded boundary events=%d\n', ...
  result.complete_boundary_events.S1, result.complete_boundary_events.S2, result.excluded_boundary_events);
fprintf('Saved %s and %s\n', csv_file, out_dir);
