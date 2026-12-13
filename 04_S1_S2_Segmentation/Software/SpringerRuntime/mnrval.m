function probabilities = mnrval(coefficients, predictors)
  % Binary/multinomial prediction compatibility for Octave's mnrfit output.
  predictors = double(predictors);
  coefficients = double(coefficients);
  design = [ones(rows(predictors), 1), predictors];
  logits = design * coefficients;
  % MATLAB mnrfit uses the last response category as the reference:
  % each column is log(P(category j) / P(reference)).
  logits = [logits, zeros(rows(logits), 1)];
  logits = logits - max(logits, [], 2);
  probabilities = exp(logits);
  probabilities = probabilities ./ sum(probabilities, 2);
end
