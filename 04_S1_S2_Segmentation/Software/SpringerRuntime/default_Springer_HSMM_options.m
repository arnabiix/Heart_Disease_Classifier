function springer_options = default_Springer_HSMM_options()
  % Local compatibility settings for the official Springer HSMM code.
  % Keep feature sampling and source sampling at the paper defaults.
  springer_options.audio_Fs = 1000;
  springer_options.audio_segmentation_Fs = 50;
  springer_options.segmentation_tolerance = 0.1;
  springer_options.use_mex = false;
  % The portable Octave bundle has no MATLAB Wavelet Toolbox / wavedec.
  % Training and inference both use this same 3-feature configuration.
  springer_options.include_wavelet_feature = false;
end
