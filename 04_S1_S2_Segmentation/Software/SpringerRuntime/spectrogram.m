function [s, f, t, p] = spectrogram(x, window, noverlap, nfft_or_f, fs)
  % Compatibility wrapper for MATLAB's spectrogram call used by Springer HSS.
  % The Springer file requests explicit 1 Hz frequency bins (1:Fs/2).
  x = x(:);
  if isscalar(window)
    win = hamming(window);
  else
    win = window(:);
  end
  if isvector(nfft_or_f) && numel(nfft_or_f) > 1
    requested_f = nfft_or_f(:);
    df = min(diff(requested_f));
    nfft = max(length(win), round(fs / df));
    [s_full, f_full, t] = specgram(x, nfft, fs, win, noverlap);
    ix = round(requested_f / (fs / nfft)) + 1;
    ix = max(1, min(rows(s_full), ix));
    s = s_full(ix, :);
    f = f_full(ix);
  else
    nfft = nfft_or_f;
    [s, f, t] = specgram(x, nfft, fs, win, noverlap);
  end
  p = abs(s) .^ 2 ./ (fs * sum(win .^ 2));
end
