import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';

const root = process.cwd();
const resultsDir = path.join(root, '03_Experiments', 'Results');
await fs.mkdir(resultsDir, { recursive: true });
const audioDir = path.join(root, '02_Dataset', 'HLS-CMDS', 'HS', 'HS');
const metadataPath = path.join(root, '02_Dataset', 'HLS-CMDS', 'HS.csv');
const OUT = path.join(resultsDir, 'step4_expanded_augmentation_results.json');
const PRED_OUT = path.join(resultsDir, 'step4_expanded_augmentation_predictions.csv');
const MODEL_PRED_OUT = path.join(resultsDir, 'step4_expanded_model_predictions.csv');
const STEP4_OUT = path.join(resultsDir, 'step4_expanded_augmentation_summary.json');

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines.shift().split(',');
  return lines.map(line => {
    const cols = line.split(',');
    return Object.fromEntries(headers.map((h, i) => [h, cols[i]]));
  });
}

function readPcm16Wav(buffer) {
  if (buffer.toString('ascii', 0, 4) !== 'RIFF' || buffer.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error('Not a RIFF/WAVE file');
  }
  let offset = 12;
  let format = null;
  let data = null;
  while (offset + 8 <= buffer.length) {
    const id = buffer.toString('ascii', offset, offset + 4);
    const size = buffer.readUInt32LE(offset + 4);
    const start = offset + 8;
    if (id === 'fmt ') {
      format = {
        code: buffer.readUInt16LE(start),
        channels: buffer.readUInt16LE(start + 2),
        sampleRate: buffer.readUInt32LE(start + 4),
        bits: buffer.readUInt16LE(start + 14),
      };
    } else if (id === 'data') {
      data = buffer.subarray(start, start + size);
      break;
    }
    offset = start + size + (size & 1);
  }
  if (!format || !data || format.code !== 1 || format.bits !== 16) {
    throw new Error('Expected integer PCM, 16-bit WAV');
  }
  const sampleCount = Math.floor(data.length / 2 / format.channels);
  const samples = new Float64Array(sampleCount);
  for (let i = 0; i < sampleCount; i++) {
    let value = 0;
    for (let ch = 0; ch < format.channels; ch++) {
      value += data.readInt16LE((i * format.channels + ch) * 2) / 32768;
    }
    samples[i] = value / format.channels;
  }
  return { ...format, samples };
}

function mean(values) {
  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0;
}

function std(values) {
  if (!values.length) return 0;
  const m = mean(values);
  return Math.sqrt(mean(values.map(x => (x - m) ** 2)));
}

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const angle = -2 * Math.PI / len;
    const wr0 = Math.cos(angle), wi0 = Math.sin(angle);
    for (let i = 0; i < n; i += len) {
      let wr = 1, wi = 0;
      for (let j = 0; j < len / 2; j++) {
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + len / 2] * wr - im[i + j + len / 2] * wi;
        const vIm = re[i + j + len / 2] * wi + im[i + j + len / 2] * wr;
        re[i + j] = uRe + vRe; im[i + j] = uIm + vIm;
        re[i + j + len / 2] = uRe - vRe; im[i + j + len / 2] = uIm - vIm;
        const nextWr = wr * wr0 - wi * wi0;
        wi = wr * wi0 + wi * wr0; wr = nextWr;
      }
    }
  }
}

function extractFeatures(signal, sampleRate) {
  const nfft = 1024;
  const hop = 512;
  const bands = [[0, 50], [50, 100], [100, 200], [200, 400], [400, 800], [800, 2000]];
  const frameRms = [], frameZcr = [];
  const spectral = Array.from({ length: 6 }, () => []);
  const centroids = [], rolloffs = [], flatnesses = [];
  let totalEnergy = 0;
  const signalRms = Math.sqrt(mean(Array.from(signal, x => x * x)));
  const signalPeak = Math.max(...Array.from(signal, Math.abs));
  const signalZcr = [];
  for (let i = 1; i < signal.length; i++) signalZcr.push((signal[i] >= 0) === (signal[i - 1] >= 0) ? 0 : 1);
  for (let start = 0; start + nfft <= signal.length; start += hop) {
    const re = new Float64Array(nfft), im = new Float64Array(nfft);
    let e = 0, z = 0;
    for (let j = 0; j < nfft; j++) {
      const x = signal[start + j];
      e += x * x;
      if (j && ((x >= 0) !== (signal[start + j - 1] >= 0))) z++;
      const win = 0.5 - 0.5 * Math.cos(2 * Math.PI * j / (nfft - 1));
      re[j] = x * win;
    }
    frameRms.push(Math.sqrt(e / nfft));
    frameZcr.push(z / (nfft - 1));
    fft(re, im);
    const power = new Float64Array(nfft / 2 + 1);
    let ptotal = 0, weighted = 0, logsum = 0, positiveCount = 0;
    for (let k = 0; k < power.length; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      power[k] = p; ptotal += p; weighted += p * (k * sampleRate / nfft);
      if (p > 1e-20) { logsum += Math.log(p); positiveCount++; }
    }
    totalEnergy += ptotal;
    centroids.push(ptotal ? weighted / ptotal : 0);
    let cumulative = 0, roll = 0;
    for (let k = 0; k < power.length; k++) {
      cumulative += power[k];
      if (ptotal && cumulative >= 0.85 * ptotal) { roll = k * sampleRate / nfft; break; }
    }
    rolloffs.push(roll);
    const arithmetic = ptotal / power.length;
    const geometric = positiveCount ? Math.exp(logsum / positiveCount) : 0;
    flatnesses.push(arithmetic ? geometric / arithmetic : 0);
    for (let b = 0; b < bands.length; b++) {
      let bp = 0;
      for (let k = 0; k < power.length; k++) {
        const f = k * sampleRate / nfft;
        if (f >= bands[b][0] && f < bands[b][1]) bp += power[k];
      }
      spectral[b].push(ptotal ? bp / ptotal : 0);
    }
  }
  const features = [signalRms, signalPeak, mean(signalZcr), std(signalZcr), mean(frameRms), std(frameRms), mean(frameZcr), std(frameZcr), mean(centroids), std(centroids), mean(rolloffs), std(rolloffs), mean(flatnesses), std(flatnesses), Math.log1p(totalEnergy)];
  for (const values of spectral) features.push(mean(values), std(values));
  return features;
}

function extractPseudoEventFeatures(signal, sampleRate) {
  const frameLength = Math.round(0.04 * sampleRate);
  const hop = Math.round(0.02 * sampleRate);
  const envelope = [];
  for (let start = 0; start + frameLength <= signal.length; start += hop) {
    let energy = 0;
    for (let i = start; i < start + frameLength; i++) energy += signal[i] * signal[i];
    envelope.push(Math.sqrt(energy / frameLength));
  }
  const sorted = [...envelope].sort((a, b) => a - b);
  const quantile = q => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] ?? 0;
  const median = quantile(0.50), p90 = quantile(0.90);
  const threshold = median + 0.60 * (p90 - median);
  let runs = [];
  let startFrame = -1;
  for (let i = 0; i <= envelope.length; i++) {
    const active = i < envelope.length && envelope[i] >= threshold && envelope[i] > 1e-6;
    if (active && startFrame < 0) startFrame = i;
    if (!active && startFrame >= 0) {
      const endFrame = i;
      if (endFrame - startFrame >= 1) runs.push({ startFrame, endFrame });
      startFrame = -1;
    }
  }
  const mergeGapFrames = Math.round(0.08 * sampleRate / hop);
  const merged = [];
  for (const run of runs) {
    const last = merged[merged.length - 1];
    if (last && run.startFrame - last.endFrame <= mergeGapFrames) last.endFrame = run.endFrame;
    else merged.push({ ...run });
  }
  const minInterEventFrames = Math.round(0.14 * sampleRate / hop);
  const events = [];
  for (const run of merged) {
    const last = events[events.length - 1];
    if (last && run.startFrame - last.endFrame < minInterEventFrames) last.endFrame = run.endFrame;
    else events.push({ ...run });
  }

  const eventFeatures = [];
  const eventDurations = [];
  for (const event of events) {
    const first = event.startFrame * hop;
    const last = Math.min(signal.length, event.endFrame * hop + frameLength);
    let peakFrame = event.startFrame;
    for (let i = event.startFrame + 1; i < event.endFrame; i++) if (envelope[i] > envelope[peakFrame]) peakFrame = i;
    const center = peakFrame * hop + Math.floor(frameLength / 2);
    const nfft = 1024;
    let cropStart = Math.max(0, center - nfft / 2);
    if (cropStart + nfft > signal.length) cropStart = Math.max(0, signal.length - nfft);
    const crop = new Float64Array(nfft);
    for (let i = 0; i < nfft && cropStart + i < signal.length; i++) crop[i] = signal[cropStart + i];
    let e = 0, peak = 0, z = 0;
    const re = new Float64Array(nfft), im = new Float64Array(nfft);
    for (let i = 0; i < nfft; i++) {
      const x = crop[i]; e += x * x; peak = Math.max(peak, Math.abs(x));
      if (i && ((x >= 0) !== (crop[i - 1] >= 0))) z++;
      re[i] = x * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (nfft - 1)));
    }
    fft(re, im);
    const power = new Float64Array(nfft / 2 + 1);
    let ptotal = 0, weighted = 0, logsum = 0, positives = 0;
    for (let k = 0; k < power.length; k++) {
      const p = re[k] * re[k] + im[k] * im[k]; power[k] = p; ptotal += p;
      weighted += p * (k * sampleRate / nfft);
      if (p > 1e-20) { logsum += Math.log(p); positives++; }
    }
    let cumulative = 0, rolloff = 0;
    for (let k = 0; k < power.length; k++) { cumulative += power[k]; if (ptotal && cumulative >= 0.85 * ptotal) { rolloff = k * sampleRate / nfft; break; } }
    const bands = [[0, 100], [100, 400], [400, 1000], [1000, 2000]];
    const bandFeatures = bands.map(([lo, hi]) => {
      let v = 0;
      for (let k = 0; k < power.length; k++) { const f = k * sampleRate / nfft; if (f >= lo && f < hi) v += power[k]; }
      return ptotal ? v / ptotal : 0;
    });
    eventFeatures.push([Math.sqrt(e / nfft), peak, z / (nfft - 1), ptotal ? weighted / ptotal : 0, rolloff,
      ptotal ? Math.exp(logsum / Math.max(positives, 1)) / (ptotal / power.length) : 0, ...bandFeatures]);
    eventDurations.push((last - first) / sampleRate);
  }

  const dimensions = eventFeatures[0]?.length ?? 10;
  const features = [];
  for (const parity of [0, 1]) {
    const subset = eventFeatures.filter((_, i) => i % 2 === parity);
    for (let j = 0; j < dimensions; j++) {
      const values = subset.map(x => x[j]);
      features.push(mean(values), std(values));
    }
    features.push(subset.length);
  }
  features.push(events.length, mean(eventDurations), std(eventDurations));
  return { features, eventCount: events.length, threshold, eventDurations };
}

function shuffle(values, rng) {
  const a = [...values];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function makeRng(seed) {
  let s = seed >>> 0;
  return () => { s = (1664525 * s + 1013904223) >>> 0; return s / 4294967296; };
}

function stratifiedFolds(rows, k, seed) {
  const rng = makeRng(seed);
  const byClass = new Map();
  for (const row of rows) {
    if (!byClass.has(row.y)) byClass.set(row.y, []);
    byClass.get(row.y).push(row);
  }
  const folds = Array.from({ length: k }, () => []);
  for (const group of byClass.values()) {
    shuffle(group, rng).forEach((row, i) => folds[i % k].push(row));
  }
  return folds;
}

function fitScaler(rows) {
  const d = rows[0].x.length;
  const mu = Array(d).fill(0), sd = Array(d).fill(0);
  for (const row of rows) for (let j = 0; j < d; j++) mu[j] += row.x[j] / rows.length;
  for (const row of rows) for (let j = 0; j < d; j++) sd[j] += (row.x[j] - mu[j]) ** 2 / rows.length;
  for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j]) || 1;
  return { mu, sd, apply: x => x.map((v, j) => (v - mu[j]) / sd[j]) };
}

function trainLogistic(rows, lambda = 1) {
  const d = rows[0].x.length;
  const weights = Array(d).fill(0);
  let bias = 0;
  const n0 = rows.filter(r => r.y === 0).length;
  const n1 = rows.length - n0;
  const classWeight = [rows.length / (2 * n0), rows.length / (2 * n1)];
  const sigmoid = z => z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  const lr = 0.025;
  for (let epoch = 0; epoch < 1800; epoch++) {
    const grad = Array(d).fill(0); let gb = 0;
    for (const row of rows) {
      let z = bias;
      for (let j = 0; j < d; j++) z += weights[j] * row.x[j];
      const err = (sigmoid(z) - row.y) * classWeight[row.y] / rows.length;
      gb += err;
      for (let j = 0; j < d; j++) grad[j] += err * row.x[j];
    }
    for (let j = 0; j < d; j++) {
      grad[j] += lambda * weights[j] / rows.length;
      weights[j] -= lr * grad[j];
    }
    bias -= lr * gb;
  }
  return x => sigmoid(bias + x.reduce((z, v, j) => z + v * weights[j], 0));
}

function trainRbfSvm(rows, C = 1) {
  const n = rows.length, gamma = 1 / rows[0].x.length;
  const y = rows.map(r => r.y ? 1 : -1), alpha = Array(n).fill(0);
  const classCounts = [rows.filter(r => r.y === 0).length, rows.filter(r => r.y === 1).length];
  const bounds = rows.map(r => C * n / (2 * classCounts[r.y]));
  const kernel = (a, b) => {
    let d = 0;
    for (let j = 0; j < a.length; j++) d += (a[j] - b[j]) ** 2;
    return Math.exp(-gamma * d);
  };
  const K = rows.map(a => rows.map(b => kernel(a.x, b.x)));
  let bias = 0, passes = 0, iterations = 0;
  while (passes < 8 && iterations < 120) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      const fi = bias + alpha.reduce((s, a, t) => s + a * y[t] * K[t][i], 0);
      const ei = fi - y[i];
      if (!((y[i] * ei < -1e-3 && alpha[i] < bounds[i] - 1e-6) || (y[i] * ei > 1e-3 && alpha[i] > 1e-6))) continue;
      let j = (i + 1 + ((iterations * 7 + i * 13) % (n - 1))) % n;
      if (j === i) j = (j + 1) % n;
      const fj = bias + alpha.reduce((s, a, t) => s + a * y[t] * K[t][j], 0), ej = fj - y[j];
      const oldI = alpha[i], oldJ = alpha[j];
      const [lo, hi] = y[i] !== y[j] ? [Math.max(0, oldJ - oldI), Math.min(bounds[j], bounds[i] + oldJ - oldI)] : [Math.max(0, oldI + oldJ - bounds[i]), Math.min(bounds[j], oldI + oldJ)];
      if (hi - lo < 1e-8) continue;
      const eta = 2 * K[i][j] - K[i][i] - K[j][j];
      if (eta >= 0) continue;
      alpha[j] = Math.max(lo, Math.min(hi, oldJ - y[j] * (ei - ej) / eta));
      if (Math.abs(alpha[j] - oldJ) < 1e-6) { alpha[j] = oldJ; continue; }
      alpha[i] = oldI + y[i] * y[j] * (oldJ - alpha[j]);
      const b1 = bias - ei - y[i] * (alpha[i] - oldI) * K[i][i] - y[j] * (alpha[j] - oldJ) * K[i][j];
      const b2 = bias - ej - y[i] * (alpha[i] - oldI) * K[i][j] - y[j] * (alpha[j] - oldJ) * K[j][j];
      bias = alpha[i] > 1e-6 && alpha[i] < bounds[i] - 1e-6 ? b1 : alpha[j] > 1e-6 && alpha[j] < bounds[j] - 1e-6 ? b2 : (b1 + b2) / 2;
      changed++;
    }
    passes = changed === 0 ? passes + 1 : 0;
    iterations++;
  }
  return x => {
    let margin = bias;
    for (let i = 0; i < n; i++) if (alpha[i] > 1e-7) margin += alpha[i] * y[i] * kernel(rows[i].x, x);
    return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, margin))));
  };
}

function trainRandomForest(rows, trees = 100, seed = 17) {
  const rng = makeRng(seed), d = rows[0].x.length;
  const build = (sample, depth) => {
    const positives = sample.filter(r => r.y === 1).length;
    if (depth >= 4 || sample.length < 4 || positives === 0 || positives === sample.length) return { p: positives / sample.length };
    const candidates = shuffle(Array.from({ length: d }, (_, j) => j), rng).slice(0, Math.max(2, Math.floor(Math.sqrt(d))));
    let best = null;
    for (const f of candidates) {
      const vals = [...new Set(sample.map(r => r.x[f]))].sort((a, b) => a - b);
      for (let q = 1; q < vals.length; q++) {
        const t = (vals[q - 1] + vals[q]) / 2;
        const left = sample.filter(r => r.x[f] <= t), right = sample.filter(r => r.x[f] > t);
        if (left.length < 2 || right.length < 2) continue;
        const gini = a => { const p = a.filter(r => r.y === 1).length / a.length; return 1 - p * p - (1 - p) ** 2; };
        const gain = (sample.length * gini(sample) - left.length * gini(left) - right.length * gini(right)) / sample.length;
        if (!best || gain > best.gain) best = { f, t, left, right, gain };
      }
    }
    return !best ? { p: positives / sample.length } : { f: best.f, t: best.t, l: build(best.left, depth + 1), r: build(best.right, depth + 1) };
  };
  const forest = [];
  for (let b = 0; b < trees; b++) {
    const boot = [];
    const groups = [rows.filter(r => r.y === 0), rows.filter(r => r.y === 1)];
    const perClass = Math.max(groups[0].length, groups[1].length);
    for (const cls of [0, 1]) {
      const group = groups[cls];
      for (let i = 0; i < perClass; i++) boot.push(group[Math.floor(rng() * group.length)]);
    }
    forest.push(build(boot, 0));
  }
  const predTree = (node, x) => node.p !== undefined ? node.p : predTree(x[node.f] <= node.t ? node.l : node.r, x);
  return x => forest.reduce((s, t) => s + predTree(t, x), 0) / forest.length;
}

const augmentationCache = new Map();
function augmentNormalTrainingRows(trainRows, seed, copiesPerNormal = 2) {
  if (augmentationCache.has(seed)) return augmentationCache.get(seed);
  const rng = makeRng(seed), out = [];
  for (const row of trainRows.filter(r => r.y === 0)) {
    const signal = row.samples;
    let rms = 0;
    for (const v of signal) rms += v * v;
    rms = Math.sqrt(rms / signal.length) || 1e-6;
    for (let c = 0; c < copiesPerNormal; c++) {
      const gain = 0.9 + 0.2 * rng();
      const shift = Math.floor((rng() * 2 - 1) * row.sampleRate * 0.25);
      const noiseScale = rms * 0.01;
      const augmented = new Float64Array(signal.length);
      for (let i = 0; i < signal.length; i++) {
        const src = i - shift;
        const u1 = Math.max(1e-12, rng()), u2 = rng();
        const noise = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * noiseScale;
        augmented[i] = (src >= 0 && src < signal.length ? signal[src] * gain : 0) + noise;
      }
      const pseudo = extractPseudoEventFeatures(augmented, row.sampleRate);
      out.push({ id: `synthetic_${row.id}_${c + 1}`, label: 'Normal (augmented)', y: 0, sampleRate: row.sampleRate, x: extractFeatures(augmented, row.sampleRate), xAlternating: pseudo.features });
    }
  }
  augmentationCache.set(seed, out);
  return out;
}

function smoteNormalTrainingRows(trainScaledRows, seed, neighbors = 3) {
  const rng = makeRng(seed), normal = trainScaledRows.filter(r => r.y === 0);
  const abnormalCount = trainScaledRows.filter(r => r.y === 1).length;
  const syntheticCount = Math.max(0, abnormalCount - normal.length), out = [];
  const distance = (a, b) => Math.sqrt(a.x.reduce((sum, v, j) => sum + (v - b.x[j]) ** 2, 0));
  for (let n = 0; n < syntheticCount; n++) {
    const base = normal[Math.floor(rng() * normal.length)];
    const nearest = normal.filter(r => r !== base).map(r => ({ row: r, d: distance(base, r) })).sort((a, b) => a.d - b.d).slice(0, neighbors);
    const neighbor = nearest.length ? nearest[Math.floor(rng() * nearest.length)].row : base;
    const alpha = rng();
    out.push({ y: 0, x: base.x.map((v, j) => v + alpha * (neighbor.x[j] - v)) });
  }
  return out;
}

function scoreRows(rows, predictions) {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  for (let i = 0; i < rows.length; i++) {
    const y = rows[i].y, p = predictions[i].pred;
    if (y === 1 && p === 1) tp++;
    else if (y === 0 && p === 0) tn++;
    else if (y === 0 && p === 1) fp++;
    else fn++;
  }
  const sensitivity = tp / (tp + fn || 1);
  const specificity = tn / (tn + fp || 1);
  const precisionAbnormal = tp / (tp + fp || 1);
  const precisionNormal = tn / (tn + fn || 1);
  const f1Abnormal = 2 * precisionAbnormal * sensitivity / (precisionAbnormal + sensitivity || 1);
  const f1Normal = 2 * precisionNormal * specificity / (precisionNormal + specificity || 1);
  const rankedNormal = rows.map((row, i) => ({ positive: row.y === 0, score: 1 - predictions[i].probabilityAbnormal }))
    .sort((a, b) => b.score - a.score);
  const totalNormal = rankedNormal.filter(x => x.positive).length;
  let seen = 0, truePositive = 0, apNormal = 0, index = 0;
  while (index < rankedNormal.length) {
    let end = index + 1;
    while (end < rankedNormal.length && rankedNormal[end].score === rankedNormal[index].score) end++;
    const groupPositives = rankedNormal.slice(index, end).filter(x => x.positive).length;
    seen += end - index; truePositive += groupPositives;
    if (groupPositives) apNormal += (groupPositives / totalNormal) * (truePositive / seen);
    index = end;
  }
  return {
    confusionMatrix: { actualNormal: { predictedNormal: tn, predictedAbnormal: fp }, actualAbnormal: { predictedNormal: fn, predictedAbnormal: tp } },
    accuracy: (tp + tn) / rows.length,
    sensitivityAbnormal: sensitivity,
    specificityNormal: specificity,
    balancedAccuracy: (sensitivity + specificity) / 2,
    macroF1: (f1Abnormal + f1Normal) / 2,
    averagePrecisionNormal: apNormal,
  };
}

function average(values) { return mean(values); }
function sampleSd(values) {
  if (values.length < 2) return 0;
  const m = average(values);
  return Math.sqrt(values.reduce((a, v) => a + (v - m) ** 2, 0) / (values.length - 1));
}

const standaloneMetadata = parseCsv(await fs.readFile(path.join(root, '02_Dataset', 'HLS-CMDS', 'HS.csv'), 'utf8'));
const mixedMetadata = parseCsv(await fs.readFile(path.join(root, '02_Dataset', 'HLS-CMDS', 'Mix.csv'), 'utf8'));
const candidates = [
  ...standaloneMetadata.map(r => ({ id: r['Heart Sound ID'], label: r['Heart Sound Type'], source: 'standalone_HS', file: path.join(root, '02_Dataset', 'HLS-CMDS', 'HS', 'HS', `${r['Heart Sound ID']}.wav`) })),
  ...mixedMetadata.map(r => ({ id: r['Heart Sound ID'], label: r['Heart Sound Type'], source: 'Mix_H_component', file: path.join(root, '02_Dataset', 'HLS-CMDS', 'Mix', 'Mix', `${r['Heart Sound ID']}.wav`) })),
];
const uniqueByHash = new Map(), duplicateRecords = [];
for (const candidate of candidates) {
  const bytes = await fs.readFile(candidate.file);
  const hash = crypto.createHash('sha256').update(bytes).digest('hex');
  if (uniqueByHash.has(hash)) {
    const original = uniqueByHash.get(hash);
    if (original.label !== candidate.label) throw new Error(`Exact duplicate waveforms have conflicting labels: ${original.id} (${original.label}) and ${candidate.id} (${candidate.label})`);
    duplicateRecords.push({ kept: original.id, duplicate: candidate.id, label: candidate.label, keptSource: original.source, duplicateSource: candidate.source, sha256: hash });
  } else uniqueByHash.set(hash, { ...candidate, sha256: hash });
}
const uniqueRecords = [...uniqueByHash.values()].sort((a, b) => a.id.localeCompare(b.id));
if (candidates.length !== 195 || uniqueRecords.length !== 107) throw new Error(`Expected 195 inputs and 107 exact-waveform uniques; found ${candidates.length} and ${uniqueRecords.length}`);
const rows = [];
const formats = new Set();
for (const record of uniqueRecords) {
  const { id, label, source } = record;
  const wav = readPcm16Wav(await fs.readFile(record.file));
  formats.add(`${wav.sampleRate} Hz, ${wav.channels} channel(s), PCM ${wav.bits}-bit, ${(wav.samples.length / wav.sampleRate).toFixed(2)} s`);
  if (wav.samples.length / wav.sampleRate < 10) throw new Error(`Unexpected short clip: ${id}`);
  const abnormal = label !== 'Normal';
  const pseudo = extractPseudoEventFeatures(wav.samples, wav.sampleRate);
  rows.push({ id, label, source, sha256: record.sha256, y: abnormal ? 1 : 0, sampleRate: wav.sampleRate, samples: wav.samples, x: extractFeatures(wav.samples, wav.sampleRate), xAlternating: pseudo.features, eventCount: pseudo.eventCount });
}

const repeats = 20, k = 5;
const allPredictions = [];
const repeatMetrics = [];
for (let repeat = 0; repeat < repeats; repeat++) {
  const folds = stratifiedFolds(rows, k, 101 + repeat);
  const repeatPredictions = [];
  for (let fold = 0; fold < k; fold++) {
    const test = folds[fold];
    const train = folds.filter((_, i) => i !== fold).flat();
    const scaler = fitScaler(train);
    const trainScaled = train.map(r => ({ ...r, x: scaler.apply(r.x) }));
    const predict = trainLogistic(trainScaled, 1);
    for (const row of test) {
      const probabilityAbnormal = predict(scaler.apply(row.x));
      const pred = probabilityAbnormal >= 0.5 ? 1 : 0;
      const record = { id: row.id, label: row.label, actual: row.y ? 'Abnormal' : 'Normal', probabilityAbnormal, predicted: pred ? 'Abnormal' : 'Normal', repeat: repeat + 1, fold: fold + 1 };
      repeatPredictions.push({ row, pred, probabilityAbnormal, record });
      allPredictions.push(record);
    }
  }
  repeatMetrics.push(scoreRows(repeatPredictions.map(x => x.row), repeatPredictions.map(x => ({ pred: x.pred, probabilityAbnormal: x.probabilityAbnormal }))));
}

const metricKeys = ['accuracy', 'sensitivityAbnormal', 'specificityNormal', 'balancedAccuracy', 'macroF1', 'averagePrecisionNormal'];
const summary = Object.fromEntries(metricKeys.map(key => [key, { mean: average(repeatMetrics.map(m => m[key])), sd: sampleSd(repeatMetrics.map(m => m[key])) }]));
const pooled = scoreRows(allPredictions.map(p => ({ y: p.actual === 'Abnormal' ? 1 : 0 })), allPredictions.map(p => ({ pred: p.predicted === 'Abnormal' ? 1 : 0, probabilityAbnormal: p.probabilityAbnormal })));

const altPredictions = [];
const altRepeatMetrics = [];
for (let repeat = 0; repeat < repeats; repeat++) {
  const folds = stratifiedFolds(rows, k, 101 + repeat);
  const repeatPredictions = [];
  for (let fold = 0; fold < k; fold++) {
    const test = folds[fold];
    const train = folds.filter((_, i) => i !== fold).flat();
    const scaler = fitScaler(train.map(r => ({ ...r, x: r.xAlternating })));
    const trainScaled = train.map(r => ({ ...r, x: scaler.apply(r.xAlternating) }));
    const predict = trainLogistic(trainScaled, 1);
    for (const row of test) {
      const probabilityAbnormal = predict(scaler.apply(row.xAlternating));
      const pred = probabilityAbnormal >= 0.5 ? 1 : 0;
      const record = { id: row.id, label: row.label, actual: row.y ? 'Abnormal' : 'Normal', probabilityAbnormal, predicted: pred ? 'Abnormal' : 'Normal', repeat: repeat + 1, fold: fold + 1 };
      repeatPredictions.push({ row, pred, probabilityAbnormal, record });
      altPredictions.push(record);
    }
  }
  altRepeatMetrics.push(scoreRows(repeatPredictions.map(x => x.row), repeatPredictions.map(x => ({ pred: x.pred, probabilityAbnormal: x.probabilityAbnormal }))));
}
const altSummary = Object.fromEntries(metricKeys.map(key => [key, { mean: average(altRepeatMetrics.map(m => m[key])), sd: sampleSd(altRepeatMetrics.map(m => m[key])) }]));
const altPooled = scoreRows(altPredictions.map(p => ({ y: p.actual === 'Abnormal' ? 1 : 0 })), altPredictions.map(p => ({ pred: p.predicted === 'Abnormal' ? 1 : 0, probabilityAbnormal: p.probabilityAbnormal })));

const comparisonSpecs = [
  { name: 'Logistic regression', train: train => trainLogistic(train, 1), description: 'L2 regularized, class weighted; threshold 0.5.' },
  { name: 'RBF SVM', train: train => trainRbfSvm(train, 1), description: 'RBF kernel SVM, C=1, gamma=1/feature_count, class-weighted penalties; sigmoid transformed margins for ranking only; threshold 0.5.' },
  { name: 'Random forest', train: (train, seed) => trainRandomForest(train, 100, seed), description: '100 shallow CART trees (maximum depth 4), equal-size class-balanced bootstrap samples drawn with replacement, sqrt(feature_count) candidate features; threshold 0.5.' },
];
const comparisonResults = {};
for (const featureSet of [
  { key: 'whole_recording', get: r => r.x },
  { key: 'fixed_alternation', get: r => r.xAlternating },
]) for (const spec of comparisonSpecs) {
  const predictions = [], byRepeat = [];
  for (let repeat = 0; repeat < repeats; repeat++) {
    const folds = stratifiedFolds(rows, k, 101 + repeat), repeatPreds = [];
    for (let fold = 0; fold < k; fold++) {
      const test = folds[fold], train = folds.filter((_, i) => i !== fold).flat();
      const rowsWithFeatures = train.map(r => ({ ...r, x: featureSet.get(r) }));
      const scaler = fitScaler(rowsWithFeatures), trainScaled = rowsWithFeatures.map(r => ({ ...r, x: scaler.apply(r.x) }));
      const predict = spec.train(trainScaled, 8901 + repeat * k + fold);
      for (const row of test) {
        const probabilityAbnormal = predict(scaler.apply(featureSet.get(row))), pred = probabilityAbnormal >= 0.5 ? 1 : 0;
        const out = { id: row.id, repeat: repeat + 1, fold: fold + 1, actual: row.y, pred, probabilityAbnormal };
        predictions.push(out); repeatPreds.push({ y: row.y }, { pred, probabilityAbnormal });
      }
    }
    const actual = [], scored = [];
    for (let i = 0; i < repeatPreds.length; i += 2) { actual.push(repeatPreds[i]); scored.push(repeatPreds[i + 1]); }
    byRepeat.push(scoreRows(actual, scored));
  }
  const pooledMetrics = scoreRows(predictions.map(p => ({ y: p.actual })), predictions.map(p => ({ pred: p.pred, probabilityAbnormal: p.probabilityAbnormal })));
  comparisonResults[`${featureSet.key} :: ${spec.name}`] = {
    model: spec.description,
    metricsAcrossRepeats: Object.fromEntries(metricKeys.map(key => [key, { mean: average(byRepeat.map(m => m[key])), sd: sampleSd(byRepeat.map(m => m[key])) }])),
    pooledRepeatedOutOfFold: pooledMetrics,
    predictions,
  };
}

const step4WaveformAugmentationResults = {};
for (const featureSet of [
  { key: 'whole_recording', get: r => r.x },
  { key: 'fixed_alternation', get: r => r.xAlternating },
]) for (const spec of comparisonSpecs) {
  const predictions = [], byRepeat = [], syntheticCounts = [];
  for (let repeat = 0; repeat < repeats; repeat++) {
    const folds = stratifiedFolds(rows, k, 101 + repeat), repeatPreds = [];
    for (let fold = 0; fold < k; fold++) {
      const test = folds[fold], train = folds.filter((_, i) => i !== fold).flat();
      const synthetic = augmentNormalTrainingRows(train, 74001 + repeat * k + fold, 2);
      syntheticCounts.push(synthetic.length);
      const augmented = [...train, ...synthetic];
      const rowsWithFeatures = augmented.map(r => ({ ...r, x: featureSet.get(r) }));
      const scaler = fitScaler(rowsWithFeatures), trainScaled = rowsWithFeatures.map(r => ({ ...r, x: scaler.apply(r.x) }));
      const predict = spec.train(trainScaled, 12001 + repeat * k + fold);
      for (const row of test) {
        const probabilityAbnormal = predict(scaler.apply(featureSet.get(row))), pred = probabilityAbnormal >= 0.5 ? 1 : 0;
        predictions.push({ id: row.id, repeat: repeat + 1, fold: fold + 1, actual: row.y, pred, probabilityAbnormal });
        repeatPreds.push({ y: row.y }, { pred, probabilityAbnormal });
      }
    }
    const actual = [], scored = [];
    for (let i = 0; i < repeatPreds.length; i += 2) { actual.push(repeatPreds[i]); scored.push(repeatPreds[i + 1]); }
    byRepeat.push(scoreRows(actual, scored));
  }
  const pooledMetrics = scoreRows(predictions.map(p => ({ y: p.actual })), predictions.map(p => ({ pred: p.pred, probabilityAbnormal: p.probabilityAbnormal })));
  step4WaveformAugmentationResults[`${featureSet.key} :: ${spec.name}`] = {
    augmentation: 'For each training-fold Normal recording, create 2 variants with gain 0.9–1.1, zero-padded time shift up to ±250 ms, and additive Gaussian noise with standard deviation 1% of source RMS. No held-out recording is used to create synthetic data.',
    metricsAcrossRepeats: Object.fromEntries(metricKeys.map(key => [key, { mean: average(byRepeat.map(m => m[key])), sd: sampleSd(byRepeat.map(m => m[key])) }])),
    pooledRepeatedOutOfFold: pooledMetrics,
    meanSyntheticNormalsPerFold: average(syntheticCounts),
    predictions,
  };
}

const step4SmoteResults = {};
for (const featureSet of [
  { key: 'whole_recording', get: r => r.x },
  { key: 'fixed_alternation', get: r => r.xAlternating },
]) for (const spec of comparisonSpecs) {
  const predictions = [], byRepeat = [], smoteCounts = [];
  for (let repeat = 0; repeat < repeats; repeat++) {
    const folds = stratifiedFolds(rows, k, 101 + repeat), repeatPreds = [];
    for (let fold = 0; fold < k; fold++) {
      const test = folds[fold], train = folds.filter((_, i) => i !== fold).flat();
      const rowsWithFeatures = train.map(r => ({ ...r, x: featureSet.get(r) }));
      const scaler = fitScaler(rowsWithFeatures), trainScaled = rowsWithFeatures.map(r => ({ ...r, x: scaler.apply(r.x) }));
      const synthetic = smoteNormalTrainingRows(trainScaled, 93001 + repeat * k + fold, 3);
      smoteCounts.push(synthetic.length);
      const predict = spec.train([...trainScaled, ...synthetic], 13001 + repeat * k + fold);
      for (const row of test) {
        const probabilityAbnormal = predict(scaler.apply(featureSet.get(row))), pred = probabilityAbnormal >= 0.5 ? 1 : 0;
        predictions.push({ id: row.id, repeat: repeat + 1, fold: fold + 1, actual: row.y, pred, probabilityAbnormal });
        repeatPreds.push({ y: row.y }, { pred, probabilityAbnormal });
      }
    }
    const actual = [], scored = [];
    for (let i = 0; i < repeatPreds.length; i += 2) { actual.push(repeatPreds[i]); scored.push(repeatPreds[i + 1]); }
    byRepeat.push(scoreRows(actual, scored));
  }
  const pooledMetrics = scoreRows(predictions.map(p => ({ y: p.actual })), predictions.map(p => ({ pred: p.pred, probabilityAbnormal: p.probabilityAbnormal })));
  step4SmoteResults[`${featureSet.key} :: ${spec.name}`] = {
    augmentation: 'Fold-local feature-space SMOTE: after training-fold-only standardization, interpolate each generated Normal feature vector between a Normal row and one of its three nearest Normal training neighbors. Generate enough vectors to equal the Abnormal training count. No audio is generated; held-out recordings are untouched.',
    metricsAcrossRepeats: Object.fromEntries(metricKeys.map(key => [key, { mean: average(byRepeat.map(m => m[key])), sd: sampleSd(byRepeat.map(m => m[key])) }])),
    pooledRepeatedOutOfFold: pooledMetrics,
    meanSyntheticNormalsPerFold: average(smoteCounts),
    predictions,
  };
}

const result = {
  experiment: 'Step 4: Normal augmentation on the 107-recording expanded heart-source dataset',
  model: 'L2-regularized class-weighted logistic regression',
  input: 'Unique standalone HS recordings plus unique isolated H components from Mix; full-recording and fixed-alternation pseudo-event features.',
  evaluation: `${repeats} repeats of stratified ${k}-fold cross-validation; scaler fit within each training fold; threshold 0.5; predictions from each recording are held out once per repeat.`,
  samples: { total: rows.length, normal: rows.filter(r => r.y === 0).length, abnormal: rows.filter(r => r.y === 1).length, rawCandidateFiles: candidates.length, exactDuplicateFilesRemoved: duplicateRecords.length, uniqueBySource: { standalone_HS: rows.filter(r => r.source === 'standalone_HS').length, Mix_H_component: rows.filter(r => r.source === 'Mix_H_component').length } },
  duplicateAudit: duplicateRecords,
  audioFormats: [...formats],
  modelComparison: {
    purpose: 'Classifier comparisons for both whole-recording features and fixed-alternation pseudo-event features on identical repeated stratified folds. This is exploratory; no external test set is available.',
    evaluation: `${repeats} repeats of stratified ${k}-fold cross-validation; identical splits per feature set and model; fold-wise standardization; no synthetic data in this comparison.`,
    models: comparisonResults,
  },
  step4WaveformPerturbation: {
    status: 'Exploratory conventional signal augmentation; not a generative AI model.',
    comparison: 'Same models, features, and folds as the no-augmentation comparison. Evaluation uses only real held-out recordings.',
    models: step4WaveformAugmentationResults,
  },
  step4FeatureSmote: {
    status: 'Exploratory fold-local feature-space interpolation; creates synthetic features, not audio.',
    comparison: 'Same models, features, and folds as the no-augmentation comparison. Evaluation uses only real held-out recordings.',
    models: step4SmoteResults,
  },
  metricsAcrossRepeats: summary,
  pooledOutOfFoldConfusionAndMetrics: pooled,
  majorityClassReference: {
    rule: 'Always predict Abnormal',
    accuracy: rows.filter(r => r.y === 1).length / rows.length,
    sensitivityAbnormal: 1,
    specificityNormal: 0,
    balancedAccuracy: 0.5,
    macroF1: (2 * (rows.filter(r => r.y === 1).length / rows.length) / (1 + rows.filter(r => r.y === 1).length / rows.length)) / 2,
  },
  limitations: [
    'Cross-validation repeats reuse the same recordings and are not independent external validation.',
    'Fixed-alternation features use an unverified burst detector and do not constitute true S1/S2 segmentation.',
    'HLS-CMDS is generated from a clinical manikin, not a patient cohort.'
  ],
  perRepeatMetrics: repeatMetrics,
  fixedAlternationHalf: {
    experiment: 'Step 1, half B: fixed-start pseudo-event alternation baseline',
    method: 'A 40 ms RMS envelope is thresholded at median + 0.60 × (90th percentile − median); gaps up to 80 ms are merged, candidates are separated by at least 140 ms, the first candidate is assigned S1, then events alternate S2/S1. Features from odd- and even-position candidates are summarized separately for each recording.',
    evaluation: `${repeats} repeats of the same stratified ${k}-fold splits as the whole-recording experiment; scaler fit within each training fold; threshold 0.5.`,
    meanPseudoEventsPerRecording: mean(rows.map(r => r.eventCount)),
    minPseudoEventsPerRecording: Math.min(...rows.map(r => r.eventCount)),
    maxPseudoEventsPerRecording: Math.max(...rows.map(r => r.eventCount)),
    metricsAcrossRepeats: altSummary,
    pooledOutOfFoldConfusionAndMetrics: altPooled,
    perRepeatMetrics: altRepeatMetrics,
    caveat: 'The RMS detector finds candidate sound bursts, not verified S1/S2 events. This is an intentionally crude fixed-start baseline; its output must not be described as true S1/S2 segmentation.'
  },
};
await fs.writeFile(OUT, JSON.stringify(result, null, 2) + '\n');
const predictionCsv = ['experiment,recording_id,label,actual,probability_abnormal,predicted,repeat,fold', ...allPredictions.map(p => ['whole_recording', p.id, p.label, p.actual, p.probabilityAbnormal.toFixed(6), p.predicted, p.repeat, p.fold].join(',')), ...altPredictions.map(p => ['fixed_alternation', p.id, p.label, p.actual, p.probabilityAbnormal.toFixed(6), p.predicted, p.repeat, p.fold].join(','))].join('\n') + '\n';
await fs.writeFile(PRED_OUT, predictionCsv);
const modelCsvRows = ['model,recording_id,repeat,fold,actual,probability_abnormal,predicted'];
for (const [name, model] of Object.entries(comparisonResults)) for (const p of model.predictions) modelCsvRows.push([name, p.id, p.repeat, p.fold, p.actual ? 'Abnormal' : 'Normal', p.probabilityAbnormal.toFixed(6), p.pred ? 'Abnormal' : 'Normal'].join(','));
await fs.writeFile(MODEL_PRED_OUT, modelCsvRows.join('\n') + '\n');
const step4MetricKeys = ['accuracy', 'sensitivityAbnormal', 'specificityNormal', 'balancedAccuracy', 'macroF1', 'averagePrecisionNormal'];
const step4Methods = [
  ...Object.entries(step4WaveformAugmentationResults).map(([key, model]) => [`waveform_perturbation :: ${key}`, model]),
  ...Object.entries(step4SmoteResults).map(([key, model]) => [`feature_SMOTE :: ${key}`, model]),
];
const step4Summary = {
  experiment: result.experiment,
  samples: result.samples,
  evaluation: result.modelComparison.evaluation,
  methods: result.step4WaveformPerturbation.status + ' ' + result.step4FeatureSmote.status,
  comparisonAgainstNoAugmentation: Object.fromEntries(step4Methods.map(([key, model]) => {
    const baseKey = key.slice(key.indexOf(' :: ') + 4), baseline = comparisonResults[baseKey];
    return [key, { augmented: model.metricsAcrossRepeats, baseline: baseline.metricsAcrossRepeats, deltaMean: Object.fromEntries(step4MetricKeys.map(metric => [metric, model.metricsAcrossRepeats[metric].mean - baseline.metricsAcrossRepeats[metric].mean])) }];
  })),
};
await fs.writeFile(STEP4_OUT, JSON.stringify(step4Summary, null, 2) + '\n');
const step4Csv = ['method,model,recording_id,repeat,fold,actual,probability_abnormal,predicted', ...step4Methods.flatMap(([key, model]) => model.predictions.map(p => [key.split(' :: ')[0], key.split(' :: ')[1], p.id, p.repeat, p.fold, p.actual ? 'Abnormal' : 'Normal', p.probabilityAbnormal.toFixed(6), p.pred ? 'Abnormal' : 'Normal'].join(',')))].join('\n') + '\n';
await fs.writeFile(path.join(resultsDir, 'step4_augmentation_predictions.csv'), step4Csv);
console.log(JSON.stringify({ resultPath: OUT, predictionsPath: PRED_OUT, modelPredictionsPath: MODEL_PRED_OUT, samples: result.samples, audioFormats: result.audioFormats }, null, 2));
