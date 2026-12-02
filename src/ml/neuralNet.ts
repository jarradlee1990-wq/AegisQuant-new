import type {
  BacktestPrediction,
  BaseModelMetrics,
  CalibrationBin,
  EnsemblePredictionDetail,
  EpochMetrics,
  FeatureImportanceItem,
  FeatureKey,
  HyperParameters,
  PredictionAttribution,
  TrainedModelSummary,
  TrainingSample,
} from '../types/dota';
import { DRAFT_EDGE_FEATURE_KEYS, FEATURE_DEFINITIONS, FEATURE_KEYS } from './featureEngine';

export const DEFAULT_HYPERPARAMS: HyperParameters = {
  hidden1: 10,
  hidden2: 5,
  learningRate: 0.008,
  epochs: 55,
  l2Lambda: 0.12,
  batchSize: 32,
  validationRatio: 0.2,
  ensembleSize: 5,
  gbdtTrees: 40,
  gbdtMaxDepth: 2,
  gbdtLearningRate: 0.06,
  cvFolds: 5,
  burnInRatio: 0.15,
};

const LEAKY_ALPHA = 0.05;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRandom(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function sigmoid(z: number): number {
  const clamped = Math.max(-22, Math.min(22, z));
  return 1 / (1 + Math.exp(-clamped));
}

function leakyRelu(x: number): number {
  return x > 0 ? x : LEAKY_ALPHA * x;
}

function leakyReluDeriv(x: number): number {
  return x > 0 ? 1 : LEAKY_ALPHA;
}

function binaryLogLoss(probs: number[], ys: number[]): number {
  const eps = 1e-7;
  let sum = 0;
  for (let i = 0; i < ys.length; i++) {
    const p = Math.max(eps, Math.min(1 - eps, probs[i]));
    sum += -(ys[i] * Math.log(p) + (1 - ys[i]) * Math.log(1 - p));
  }
  return sum / Math.max(1, ys.length);
}

function evaluateProbMetrics(probs: number[], ys: number[]) {
  const eps = 1e-7;
  let lossSum = 0;
  let brierSum = 0;
  let correct = 0;
  for (let i = 0; i < ys.length; i++) {
    const p = Math.max(eps, Math.min(1 - eps, probs[i]));
    const y = ys[i];
    lossSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    brierSum += (p - y) * (p - y);
    if ((p >= 0.5 ? 1 : 0) === y) correct++;
  }
  const n = Math.max(1, ys.length);
  return {
    loss: lossSum / n,
    brier: brierSum / n,
    acc: correct / n,
    rocAuc: computeRocAuc(probs, ys),
  };
}

function computeRocAuc(probs: number[], labels: number[]): number {
  const pairs = probs.map((p, i) => ({ p, y: labels[i] })).sort((a, b) => b.p - a.p);
  let posTotal = 0;
  let negTotal = 0;
  for (const item of pairs) {
    if (item.y === 1) posTotal++;
    else negTotal++;
  }
  if (posTotal === 0 || negTotal === 0) return 0.5;

  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let auc = 0;
  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;
    const isLastOrChanged = i === pairs.length - 1 || pairs[i + 1].p !== pairs[i].p;
    if (isLastOrChanged) {
      auc += ((fp - prevFp) / negTotal) * (((tp + prevTp) / 2) / posTotal);
      prevTp = tp;
      prevFp = fp;
    }
  }
  return auc;
}

function computeCalibration(probs: number[], labels: number[]): CalibrationBin[] {
  const ranges = [
    { label: '0–35%', min: 0, max: 0.35 },
    { label: '35–45%', min: 0.35, max: 0.45 },
    { label: '45–55%', min: 0.45, max: 0.55 },
    { label: '55–65%', min: 0.55, max: 0.65 },
    { label: '65–100%', min: 0.65, max: 1.01 },
  ];
  return ranges.map((r) => {
    let sumP = 0;
    let sumY = 0;
    let count = 0;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] >= r.min && probs[i] < r.max) {
        sumP += probs[i];
        sumY += labels[i];
        count++;
      }
    }
    return {
      bucketLabel: r.label,
      meanPredicted: count > 0 ? sumP / count : (r.min + Math.min(r.max, 1)) / 2,
      actualWinRate: count > 0 ? sumY / count : (r.min + Math.min(r.max, 1)) / 2,
      count,
    };
  });
}

// ============================================================================
// Standardizer (Strictly fit on training fold only)
// ============================================================================
interface FeatureScaler {
  means: Float64Array;
  stds: Float64Array;
}

function fitScaler(rawXs: number[][], dim: number): FeatureScaler {
  const means = new Float64Array(dim);
  const stds = new Float64Array(dim);
  const n = Math.max(1, rawXs.length);
  for (const row of rawXs) {
    for (let i = 0; i < dim; i++) means[i] += row[i];
  }
  for (let i = 0; i < dim; i++) means[i] /= n;
  for (const row of rawXs) {
    for (let i = 0; i < dim; i++) {
      const d = row[i] - means[i];
      stds[i] += d * d;
    }
  }
  for (let i = 0; i < dim; i++) {
    const sd = Math.sqrt(stds[i] / n);
    stds[i] = sd > 1e-6 ? sd : 1;
  }
  return { means, stds };
}

function applyScaler(raw: number[], scaler: FeatureScaler): Float64Array {
  const dim = scaler.means.length;
  const out = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    const z = (raw[i] - scaler.means[i]) / scaler.stds[i];
    out[i] = Math.max(-4.5, Math.min(4.5, Number.isFinite(z) ? z : 0));
  }
  return out;
}

// ============================================================================
// BASE MODEL 1: Exact Convex L2 Logistic Regression (Newton-Raphson IRLS)
// ============================================================================
interface LogisticModel {
  weights: Float64Array; // length dim
  bias: number;
}

function solveLinearSystem(A: Float64Array[], b: Float64Array): Float64Array {
  const n = b.length;
  const M = A.map((row) => new Float64Array(row));
  const x = new Float64Array(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmpRow = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmpRow;
      const tmpB = x[col];
      x[col] = x[pivotRow];
      x[pivotRow] = tmpB;
    }
    const diag = Math.abs(M[col][col]) > 1e-10 ? M[col][col] : 1e-10;
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / diag;
      if (factor === 0) continue;
      for (let c = col; c < n; c++) {
        M[r][c] -= factor * M[col][c];
      }
      x[r] -= factor * x[col];
    }
  }

  const sol = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = x[r];
    for (let c = r + 1; c < n; c++) {
      sum -= M[r][c] * sol[c];
    }
    const diag = Math.abs(M[r][r]) > 1e-10 ? M[r][r] : 1e-10;
    sol[r] = sum / diag;
  }
  return sol;
}

function computeRecencyPatchWeights(
  n: number,
  patches: Array<number | undefined> | undefined,
  minChrono: number,
  maxChrono: number,
  currentPatchBoost = 1.45,
  prevPatchWeight = 0.85
): Float64Array {
  const weights = new Float64Array(n);
  if (n === 0) return weights;

  let latestPatch: number | undefined;
  if (patches) {
    for (let i = 0; i < patches.length; i++) {
      const p = patches[i];
      if (p !== undefined && (latestPatch === undefined || p > latestPatch)) {
        latestPatch = p;
      }
    }
  }

  let sum = 0;
  for (let i = 0; i < n; i++) {
    const chrono = n > 1 ? minChrono + ((maxChrono - minChrono) * i) / (n - 1) : 1.0;
    let pMult = 1.0;
    if (latestPatch !== undefined && patches && patches[i] !== undefined) {
      const diff = latestPatch - patches[i]!;
      pMult = diff <= 0 ? currentPatchBoost : diff === 1 ? prevPatchWeight : 0.55;
    }
    const w = chrono * pMult;
    weights[i] = w;
    sum += w;
  }

  // Normalize mean weight to 1.0 so regularization penalties remain invariant to patch transitions
  const mean = sum / n;
  if (mean > 1e-8) {
    for (let i = 0; i < n; i++) weights[i] /= mean;
  }
  return weights;
}

function fitLogisticModel(
  xs: Float64Array[],
  ys: number[],
  l2Lambda: number,
  patches?: Array<number | undefined>
): LogisticModel {
  const dim = xs[0]?.length ?? FEATURE_KEYS.length;
  const n = Math.max(1, xs.length);
  const p = dim + 1; // index 0 = bias, 1..dim = feature weights
  const theta = new Float64Array(p);
  // Properly scaled L2 ridge penalty for correlated tabular features across expanding folds
  const regTotal = Math.max(0.02, l2Lambda) * n * 3.0;
  // Chronological recency × current-patch relevance weights (mean = 1.0)
  const sampleWeights = computeRecencyPatchWeights(n, patches, 0.65, 1.35, 1.25, 0.9);

  for (let iter = 0; iter < 12; iter++) {
    const grad = new Float64Array(p);
    const H: Float64Array[] = Array.from({ length: p }, () => new Float64Array(p));

    for (let i = 0; i < n; i++) {
      const x = xs[i];
      const sw = sampleWeights[i];
      let z = theta[0];
      for (let j = 0; j < dim; j++) z += theta[j + 1] * x[j];
      const prob = sigmoid(z);
      const diff = (prob - ys[i]) * sw;
      const w = Math.max(1e-4, prob * (1 - prob)) * sw;

      grad[0] += diff;
      H[0][0] += w;
      for (let j = 0; j < dim; j++) {
        const xj = x[j];
        grad[j + 1] += diff * xj;
        H[0][j + 1] += w * xj;
        H[j + 1][0] += w * xj;
        for (let k = j; k < dim; k++) {
          const val = w * xj * x[k];
          H[j + 1][k + 1] += val;
          if (k !== j) H[k + 1][j + 1] += val;
        }
      }
    }

    // Weak bias regularization + strong L2 weight shrinkage
    grad[0] += 0.1 * theta[0];
    H[0][0] += 0.1;
    for (let j = 1; j < p; j++) {
      grad[j] += regTotal * theta[j];
      H[j][j] += regTotal;
    }

    const step = solveLinearSystem(H, grad);
    let maxStep = 0;
    for (let j = 0; j < p; j++) {
      theta[j] -= step[j];
      if (Math.abs(step[j]) > maxStep) maxStep = Math.abs(step[j]);
    }
    if (maxStep < 1e-5) break;
  }

  return {
    bias: theta[0],
    weights: theta.slice(1),
  };
}

function predictLogisticLogit(model: LogisticModel, x: Float64Array): number {
  let z = model.bias;
  for (let i = 0; i < model.weights.length; i++) {
    z += model.weights[i] * x[i];
  }
  return z;
}

/**
 * Exact convex Non-Negative Empirical-Bayes MAP Logistic Regression for the 4 combinatorial
 * post-draft hero-interaction features (synergy, 25-pair counters, hard-counter tail, Pick-10 leverage).
 *
 * Enforces sign consistency (w_j >= 0) with a gentle positive prior (wPrior = 0.055) and chronological
 * recency weighting (0.4 -> 1.6) so early sparse pair-matrix rows never cause collinearity sign-flips.
 */
function fitDraftInteractionModel(
  rawDraftXs: number[][],
  ys: number[],
  regPerSample = 0.16,
  wPrior = 0.13,
  patches?: Array<number | undefined>
): { scaler: FeatureScaler; model: LogisticModel } {
  const dim = DRAFT_EDGE_FEATURE_KEYS.length;
  const scaler = fitScaler(rawDraftXs, dim);
  const n = rawDraftXs.length;
  if (n < 20) {
    return {
      scaler,
      model: { bias: 0, weights: new Float64Array(dim).fill(wPrior) },
    };
  }

  const xs = rawDraftXs.map((r) => applyScaler(r, scaler));
  const sw = computeRecencyPatchWeights(n, patches, 0.45, 1.55, 1.25, 0.9);

  let bias = 0;
  const w = new Float64Array(dim).fill(wPrior);
  const reg = regPerSample * n;

  for (let iter = 0; iter < 30; iter++) {
    let g0 = 0.1 * bias;
    let h0 = 0.1;
    for (let i = 0; i < n; i++) {
      let z = bias;
      for (let j = 0; j < dim; j++) z += w[j] * xs[i][j];
      const p = sigmoid(z);
      g0 += (p - ys[i]) * sw[i];
      h0 += Math.max(1e-4, p * (1 - p)) * sw[i];
    }
    bias -= g0 / h0;

    for (let j = 0; j < dim; j++) {
      let g = reg * (w[j] - wPrior);
      let h = reg;
      for (let i = 0; i < n; i++) {
        let z = bias;
        for (let k = 0; k < dim; k++) z += w[k] * xs[i][k];
        const p = sigmoid(z);
        const xij = xs[i][j];
        g += (p - ys[i]) * xij * sw[i];
        h += Math.max(1e-4, p * (1 - p)) * xij * xij * sw[i];
      }
      w[j] = Math.max(0.05, w[j] - g / Math.max(1e-6, h));
    }
  }

  return { scaler, model: { bias, weights: w } };
}

// ============================================================================
// BASE MODEL 2: Shallow Gradient-Boosted Decision Trees (XGBoost-Style Gain)
// ============================================================================
interface GbdtNode {
  isLeaf: boolean;
  leafValue: number;
  featureIdx: number;
  threshold: number;
  left?: GbdtNode;
  right?: GbdtNode;
}

interface GbdtModel {
  baseLogit: number;
  learningRate: number;
  trees: GbdtNode[];
  featureGains: Float64Array;
}

function buildGbdtTree(
  xs: Float64Array[],
  grads: Float64Array,
  hess: Float64Array,
  rowIndices: number[],
  candidateFeatures: number[],
  depth: number,
  maxDepth: number,
  regLambda: number,
  minChildHessian: number,
  gamma: number,
  featureGains: Float64Array
): GbdtNode {
  let G = 0;
  let H = 0;
  for (let i = 0; i < rowIndices.length; i++) {
    const idx = rowIndices[i];
    G += grads[idx];
    H += hess[idx];
  }
  const leafValue = Math.max(-1.8, Math.min(1.8, -G / (H + regLambda)));

  if (depth >= maxDepth || rowIndices.length < 16 || H < minChildHessian * 2) {
    return { isLeaf: true, leafValue, featureIdx: -1, threshold: 0 };
  }

  const parentScore = (G * G) / (H + regLambda);
  let bestGain = gamma;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (let fPos = 0; fPos < candidateFeatures.length; fPos++) {
    const f = candidateFeatures[fPos];
    // Sort subset indices by feature value for exact split scan
    const pairs = new Array<{ val: number; idx: number }>(rowIndices.length);
    for (let i = 0; i < rowIndices.length; i++) {
      const idx = rowIndices[i];
      pairs[i] = { val: xs[idx][f], idx };
    }
    pairs.sort((a, b) => a.val - b.val);

    let gL = 0;
    let hL = 0;
    for (let i = 0; i < pairs.length - 1; i++) {
      const idx = pairs[i].idx;
      gL += grads[idx];
      hL += hess[idx];
      if (pairs[i + 1].val - pairs[i].val < 1e-7) continue;
      const hR = H - hL;
      if (hL < minChildHessian || hR < minChildHessian) continue;

      const gR = G - gL;
      const gain =
        0.5 * ((gL * gL) / (hL + regLambda) + (gR * gR) / (hR + regLambda) - parentScore);
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = f;
        bestThreshold = 0.5 * (pairs[i].val + pairs[i + 1].val);
      }
    }
  }

  if (bestFeature === -1) {
    return { isLeaf: true, leafValue, featureIdx: -1, threshold: 0 };
  }

  featureGains[bestFeature] += bestGain;
  const leftRows: number[] = [];
  const rightRows: number[] = [];
  for (let i = 0; i < rowIndices.length; i++) {
    const idx = rowIndices[i];
    if (xs[idx][bestFeature] <= bestThreshold) leftRows.push(idx);
    else rightRows.push(idx);
  }

  return {
    isLeaf: false,
    leafValue,
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: buildGbdtTree(
      xs,
      grads,
      hess,
      leftRows,
      candidateFeatures,
      depth + 1,
      maxDepth,
      regLambda,
      minChildHessian,
      gamma,
      featureGains
    ),
    right: buildGbdtTree(
      xs,
      grads,
      hess,
      rightRows,
      candidateFeatures,
      depth + 1,
      maxDepth,
      regLambda,
      minChildHessian,
      gamma,
      featureGains
    ),
  };
}

function evalGbdtTree(node: GbdtNode, x: Float64Array): number {
  let cur = node;
  while (!cur.isLeaf) {
    cur = x[cur.featureIdx] <= cur.threshold ? cur.left! : cur.right!;
  }
  return cur.leafValue;
}

function fitGbdtModel(
  xs: Float64Array[],
  ys: number[],
  hp: HyperParameters,
  seed: number,
  patches?: Array<number | undefined>
): GbdtModel {
  const n = xs.length;
  const dim = xs[0]?.length ?? FEATURE_KEYS.length;
  const rng = mulberry32(seed);
  const sampleWeights = computeRecencyPatchWeights(n, patches, 0.7, 1.3, 1.25, 0.9);

  let pos = 0;
  let wSum = 0;
  for (let i = 0; i < n; i++) {
    pos += ys[i] * sampleWeights[i];
    wSum += sampleWeights[i];
  }
  const baseRate = Math.max(0.1, Math.min(0.9, pos / Math.max(1e-6, wSum)));
  const baseLogit = Math.log(baseRate / (1 - baseRate));

  const preds = new Float64Array(n).fill(baseLogit);
  const grads = new Float64Array(n);
  const hess = new Float64Array(n);
  const featureGains = new Float64Array(dim);

  const numTrees = Math.max(10, Math.min(80, hp.gbdtTrees || 40));
  const maxDepth = Math.max(1, Math.min(3, hp.gbdtMaxDepth || 2));
  const lr = Math.max(0.02, Math.min(0.15, hp.gbdtLearningRate || 0.06));
  const regLambda = 5.5 + hp.l2Lambda * 25;
  const minChildHessian = Math.max(4.0, n * 0.012);
  const gamma = 0.08;

  const trees: GbdtNode[] = [];

  for (let t = 0; t < numTrees; t++) {
    for (let i = 0; i < n; i++) {
      const p = sigmoid(preds[i]);
      const sw = sampleWeights[i];
      grads[i] = (p - ys[i]) * sw;
      hess[i] = Math.max(0.01, p * (1 - p)) * sw;
    }

    // Stochastic row subsampling (75%) + column subsampling (75%) to prevent tabular overfitting
    const subRows: number[] = [];
    for (let i = 0; i < n; i++) {
      if (rng() < 0.75) subRows.push(i);
    }
    if (subRows.length < 20) {
      for (let i = 0; i < n; i++) subRows.push(i);
    }

    const candFeats: number[] = [];
    for (let f = 0; f < dim; f++) {
      if (rng() < 0.75) candFeats.push(f);
    }
    if (candFeats.length < 4) {
      for (let f = 0; f < dim; f++) candFeats.push(f);
    }

    const tree = buildGbdtTree(
      xs,
      grads,
      hess,
      subRows,
      candFeats,
      0,
      maxDepth,
      regLambda,
      minChildHessian,
      gamma,
      featureGains
    );
    trees.push(tree);

    for (let i = 0; i < n; i++) {
      preds[i] += lr * evalGbdtTree(tree, xs[i]);
    }
  }

  return {
    baseLogit,
    learningRate: lr,
    trees,
    featureGains,
  };
}

function predictGbdtLogit(model: GbdtModel, x: Float64Array): number {
  let z = model.baseLogit;
  for (let i = 0; i < model.trees.length; i++) {
    z += model.learningRate * evalGbdtTree(model.trees[i], x);
  }
  return z;
}

// ============================================================================
// BASE MODEL 3: Bootstrap-Bagged Residual MLP (Early-Stopped strictly on OOB!)
// ============================================================================
interface DenseLayer {
  inDim: number;
  outDim: number;
  W: Float64Array;
  b: Float64Array;
  mW: Float64Array;
  vW: Float64Array;
  mb: Float64Array;
  vb: Float64Array;
}

interface ResidualMember {
  wLin: Float64Array;
  mLin: Float64Array;
  vLin: Float64Array;
  l1: DenseLayer;
  l2: DenseLayer;
  l3: DenseLayer;
  step: number;
}

interface MemberSnapshot {
  wLin: Float64Array;
  w1: Float64Array;
  b1: Float64Array;
  w2: Float64Array;
  b2: Float64Array;
  w3: Float64Array;
  b3: Float64Array;
}

function createLayer(inDim: number, outDim: number, rng: () => number, scale = 0.55): DenseLayer {
  const std = Math.sqrt(2 / inDim) * scale;
  const W = new Float64Array(outDim * inDim);
  for (let i = 0; i < W.length; i++) {
    W[i] = gaussianRandom(rng) * std;
  }
  return {
    inDim,
    outDim,
    W,
    b: new Float64Array(outDim),
    mW: new Float64Array(outDim * inDim),
    vW: new Float64Array(outDim * inDim),
    mb: new Float64Array(outDim),
    vb: new Float64Array(outDim),
  };
}

function createMember(inputDim: number, hp: HyperParameters, rng: () => number): ResidualMember {
  return {
    wLin: new Float64Array(inputDim),
    mLin: new Float64Array(inputDim),
    vLin: new Float64Array(inputDim),
    l1: createLayer(inputDim, hp.hidden1, rng, 0.5),
    l2: createLayer(hp.hidden1, hp.hidden2, rng, 0.5),
    l3: createLayer(hp.hidden2, 1, rng, 0.3),
    step: 0,
  };
}

function snapshotMember(m: ResidualMember): MemberSnapshot {
  return {
    wLin: new Float64Array(m.wLin),
    w1: new Float64Array(m.l1.W),
    b1: new Float64Array(m.l1.b),
    w2: new Float64Array(m.l2.W),
    b2: new Float64Array(m.l2.b),
    w3: new Float64Array(m.l3.W),
    b3: new Float64Array(m.l3.b),
  };
}

function restoreMember(m: ResidualMember, snap: MemberSnapshot): void {
  m.wLin.set(snap.wLin);
  m.l1.W.set(snap.w1);
  m.l1.b.set(snap.b1);
  m.l2.W.set(snap.w2);
  m.l2.b.set(snap.b2);
  m.l3.W.set(snap.w3);
  m.l3.b.set(snap.b3);
}

function forwardMember(m: ResidualMember, x: Float64Array) {
  const z1 = new Float64Array(m.l1.outDim);
  const a1 = new Float64Array(m.l1.outDim);
  for (let o = 0; o < m.l1.outDim; o++) {
    let sum = m.l1.b[o];
    const rowOffset = o * m.l1.inDim;
    for (let i = 0; i < m.l1.inDim; i++) sum += m.l1.W[rowOffset + i] * x[i];
    z1[o] = sum;
    a1[o] = leakyRelu(sum);
  }

  const z2 = new Float64Array(m.l2.outDim);
  const a2 = new Float64Array(m.l2.outDim);
  for (let o = 0; o < m.l2.outDim; o++) {
    let sum = m.l2.b[o];
    const rowOffset = o * m.l2.inDim;
    for (let i = 0; i < m.l2.inDim; i++) sum += m.l2.W[rowOffset + i] * a1[i];
    z2[o] = sum;
    a2[o] = leakyRelu(sum);
  }

  let z3 = m.l3.b[0];
  for (let k = 0; k < x.length; k++) z3 += m.wLin[k] * x[k];
  for (let i = 0; i < m.l3.inDim; i++) z3 += m.l3.W[i] * a2[i];

  return { z1, a1, z2, a2, z3, prob: sigmoid(z3) };
}

function applyAdamWLayer(
  layer: DenseLayer,
  step: number,
  gW: Float64Array,
  gb: Float64Array,
  lr: number,
  wd: number,
  batchLen: number
) {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const b1Corr = 1 - Math.pow(beta1, step);
  const b2Corr = 1 - Math.pow(beta2, step);

  for (let i = 0; i < layer.W.length; i++) {
    const grad = gW[i] / batchLen;
    layer.mW[i] = beta1 * layer.mW[i] + (1 - beta1) * grad;
    layer.vW[i] = beta2 * layer.vW[i] + (1 - beta2) * grad * grad;
    const mHat = layer.mW[i] / b1Corr;
    const vHat = layer.vW[i] / b2Corr;
    layer.W[i] = layer.W[i] * (1 - lr * wd) - (lr * mHat) / (Math.sqrt(vHat) + eps);
  }
  for (let i = 0; i < layer.b.length; i++) {
    const grad = gb[i] / batchLen;
    layer.mb[i] = beta1 * layer.mb[i] + (1 - beta1) * grad;
    layer.vb[i] = beta2 * layer.vb[i] + (1 - beta2) * grad * grad;
    const mHat = layer.mb[i] / b1Corr;
    const vHat = layer.vb[i] / b2Corr;
    layer.b[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
  }
}

function applyAdamWVector(
  W: Float64Array,
  mW: Float64Array,
  vW: Float64Array,
  step: number,
  gW: Float64Array,
  lr: number,
  wd: number,
  batchLen: number
) {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const b1Corr = 1 - Math.pow(beta1, step);
  const b2Corr = 1 - Math.pow(beta2, step);

  for (let i = 0; i < W.length; i++) {
    const grad = gW[i] / batchLen;
    mW[i] = beta1 * mW[i] + (1 - beta1) * grad;
    vW[i] = beta2 * vW[i] + (1 - beta2) * grad * grad;
    const mHat = mW[i] / b1Corr;
    const vHat = vW[i] / b2Corr;
    W[i] = W[i] * (1 - lr * wd) - (lr * mHat) / (Math.sqrt(vHat) + eps);
  }
}

function fitBaggedResidualMembers(
  xs: Float64Array[],
  ys: number[],
  hp: HyperParameters,
  seed: number,
  trackCurve = false,
  patches?: Array<number | undefined>
): { members: ResidualMember[]; history: EpochMetrics[] } {
  const n = xs.length;
  const dim = xs[0]?.length ?? FEATURE_KEYS.length;
  const ensembleSize = Math.max(1, Math.min(7, hp.ensembleSize || 5));
  const epochs = Math.max(20, Math.min(140, hp.epochs || 55));
  const sampleWeights = computeRecencyPatchWeights(n, patches, 0.7, 1.3, 1.25, 0.9);

  const members: ResidualMember[] = [];
  const inBagLists: number[][] = [];
  const oobLists: number[][] = [];
  const bestOobLoss = new Array(ensembleSize).fill(Infinity);
  const bestSnaps: MemberSnapshot[] = [];

  for (let mIdx = 0; mIdx < ensembleSize; mIdx++) {
    const rng = mulberry32(seed + mIdx * 9973 + hp.hidden1 * 31 + hp.hidden2 * 17);
    const m = createMember(dim, hp, rng);
    members.push(m);
    bestSnaps.push(snapshotMember(m));

    // True bootstrap resampling with replacement (~63.2% in-bag, ~36.8% OOB for leak-free early stopping)
    const seen = new Uint8Array(n);
    const inBag: number[] = [];
    for (let i = 0; i < n; i++) {
      const pick = Math.floor(rng() * n);
      inBag.push(pick);
      seen[pick] = 1;
    }
    const oob: number[] = [];
    for (let i = 0; i < n; i++) {
      if (!seen[i]) oob.push(i);
    }
    // Fallback if tiny sample produced empty OOB
    if (oob.length < 5) {
      for (let i = 0; i < Math.min(10, n); i++) oob.push(i);
    }
    inBagLists.push(inBag);
    oobLists.push(oob);
  }

  const shuffleRng = mulberry32(seed + 7717);
  const linearWD = hp.l2Lambda * 1.1;
  const mlpWD = hp.l2Lambda * 3.0;
  const history: EpochMetrics[] = [];

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const cosineFactor = 0.25 + 0.75 * (0.5 * (1 + Math.cos((Math.PI * (epoch - 1)) / epochs)));
    const lrNow = hp.learningRate * cosineFactor;

    for (let mIdx = 0; mIdx < ensembleSize; mIdx++) {
      const m = members[mIdx];
      const bag = inBagLists[mIdx];
      for (let i = bag.length - 1; i > 0; i--) {
        const j = Math.floor(shuffleRng() * (i + 1));
        const tmp = bag[i];
        bag[i] = bag[j];
        bag[j] = tmp;
      }

      for (let start = 0; start < bag.length; start += hp.batchSize) {
        const end = Math.min(bag.length, start + hp.batchSize);
        const batchLen = end - start;

        const gLin = new Float64Array(dim);
        const gW1 = new Float64Array(m.l1.W.length);
        const gb1 = new Float64Array(m.l1.b.length);
        const gW2 = new Float64Array(m.l2.W.length);
        const gb2 = new Float64Array(m.l2.b.length);
        const gW3 = new Float64Array(m.l3.W.length);
        const gb3 = new Float64Array(m.l3.b.length);

        for (let bIdx = start; bIdx < end; bIdx++) {
          const idx = bag[bIdx];
          const x = xs[idx];
          const y = ys[idx];
          const sw = sampleWeights[idx];
          const { z1, a1, z2, a2, prob } = forwardMember(m, x);

          const dZ3 = (prob - y) * sw;
          gb3[0] += dZ3;
          for (let k = 0; k < dim; k++) gLin[k] += dZ3 * x[k];
          for (let j = 0; j < m.l3.inDim; j++) gW3[j] += dZ3 * a2[j];

          const dZ2 = new Float64Array(m.l2.outDim);
          for (let j = 0; j < m.l2.outDim; j++) {
            dZ2[j] = dZ3 * m.l3.W[j] * leakyReluDeriv(z2[j]);
            gb2[j] += dZ2[j];
            const rowOffset = j * m.l2.inDim;
            for (let i = 0; i < m.l2.inDim; i++) gW2[rowOffset + i] += dZ2[j] * a1[i];
          }

          for (let i = 0; i < m.l1.outDim; i++) {
            let dA1 = 0;
            for (let j = 0; j < m.l2.outDim; j++) dA1 += dZ2[j] * m.l2.W[j * m.l2.inDim + i];
            const dZ1 = dA1 * leakyReluDeriv(z1[i]);
            gb1[i] += dZ1;
            const rowOffset = i * m.l1.inDim;
            for (let k = 0; k < m.l1.inDim; k++) gW1[rowOffset + k] += dZ1 * x[k];
          }
        }

        m.step++;
        applyAdamWVector(m.wLin, m.mLin, m.vLin, m.step, gLin, lrNow, linearWD, batchLen);
        applyAdamWLayer(m.l1, m.step, gW1, gb1, lrNow, mlpWD, batchLen);
        applyAdamWLayer(m.l2, m.step, gW2, gb2, lrNow, mlpWD, batchLen);
        applyAdamWLayer(m.l3, m.step, gW3, gb3, lrNow, mlpWD, batchLen);
      }

      // Leak-free early stopping strictly on Out-Of-Bag (OOB) rows!
      const oob = oobLists[mIdx];
      let oobLoss = 0;
      for (let i = 0; i < oob.length; i++) {
        const idx = oob[i];
        const p = forwardMember(m, xs[idx]).prob;
        const y = ys[idx];
        oobLoss += -(y * Math.log(Math.max(1e-7, p)) + (1 - y) * Math.log(Math.max(1e-7, 1 - p)));
      }
      oobLoss /= oob.length;
      if (oobLoss < bestOobLoss[mIdx]) {
        bestOobLoss[mIdx] = oobLoss;
        bestSnaps[mIdx] = snapshotMember(m);
      }
    }

    if (trackCurve) {
      let inBagLoss = 0;
      let inBagAcc = 0;
      let oobLossSum = 0;
      let oobAccSum = 0;
      let oobTotal = 0;
      for (let mIdx = 0; mIdx < ensembleSize; mIdx++) {
        const m = members[mIdx];
        for (const idx of oobLists[mIdx]) {
          const p = forwardMember(m, xs[idx]).prob;
          const y = ys[idx];
          oobLossSum += -(y * Math.log(Math.max(1e-7, p)) + (1 - y) * Math.log(Math.max(1e-7, 1 - p)));
          if ((p >= 0.5 ? 1 : 0) === y) oobAccSum++;
          oobTotal++;
        }
      }
      for (let i = 0; i < n; i++) {
        let z = 0;
        for (const m of members) z += forwardMember(m, xs[i]).z3;
        const p = sigmoid(z / ensembleSize);
        const y = ys[i];
        inBagLoss += -(y * Math.log(Math.max(1e-7, p)) + (1 - y) * Math.log(Math.max(1e-7, 1 - p)));
        if ((p >= 0.5 ? 1 : 0) === y) inBagAcc++;
      }
      history.push({
        epoch,
        trainLoss: inBagLoss / Math.max(1, n),
        valLoss: oobLossSum / Math.max(1, oobTotal),
        trainAcc: inBagAcc / Math.max(1, n),
        valAcc: oobAccSum / Math.max(1, oobTotal),
        stage: 'Bagged Residual Net (OOB)',
      });
    }
  }

  for (let mIdx = 0; mIdx < ensembleSize; mIdx++) {
    restoreMember(members[mIdx], bestSnaps[mIdx]);
  }
  return { members, history };
}

function predictNeuralLogits(members: ResidualMember[], x: Float64Array): { mean: number; stdProb: number } {
  if (members.length === 0) return { mean: 0, stdProb: 0 };
  let sumZ = 0;
  const probs = new Array<number>(members.length);
  for (let i = 0; i < members.length; i++) {
    const res = forwardMember(members[i], x);
    sumZ += res.z3;
    probs[i] = res.prob;
  }
  const meanP = probs.reduce((a, b) => a + b, 0) / probs.length;
  let v = 0;
  for (let i = 0; i < probs.length; i++) v += (probs[i] - meanP) ** 2;
  return {
    mean: sumZ / members.length,
    stdProb: Math.sqrt(v / probs.length),
  };
}

// ============================================================================
// META-STACKER & CALIBRATION (Non-negative convex logit stacker + Temp/Bias)
// ============================================================================
function fitStackWeights(
  zLR: number[],
  zGBDT: number[],
  zNN: number[],
  ys: number[]
): { logistic: number; gbdt: number; neural: number } {
  let bestObj = Infinity;
  let bestW = { logistic: 0.35, gbdt: 0.45, neural: 0.2 };
  const eps = 1e-7;

  // Exact simplex grid (step 0.05) with variance-stabilizing shrinkage prior across all 3 families
  for (let i = 0; i <= 20; i++) {
    const wL = i * 0.05;
    for (let j = 0; j <= 20 - i; j++) {
      const wG = j * 0.05;
      const wN = Math.max(0, 1 - wL - wG);
      let nll = 0;
      for (let k = 0; k < ys.length; k++) {
        const z = wL * zLR[k] + wG * zGBDT[k] + wN * zNN[k];
        const p = sigmoid(z);
        nll += -(ys[k] * Math.log(Math.max(eps, p)) + (1 - ys[k]) * Math.log(Math.max(eps, 1 - p)));
      }
      // Strong shrinkage prevents leave-one-fold-out anti-correlation across small 5-fold splits
      const priorPenalty =
        0.035 * ((wL - 0.35) ** 2 + (wG - 0.45) ** 2 + (wN - 0.2) ** 2);
      const obj = nll / Math.max(1, ys.length) + priorPenalty;
      if (obj < bestObj) {
        bestObj = obj;
        bestW = {
          logistic: Number(wL.toFixed(2)),
          gbdt: Number(wG.toFixed(2)),
          neural: Number(wN.toFixed(2)),
        };
      }
    }
  }
  return bestW;
}

function fitTempAndBias(logits: number[], ys: number[]): { temp: number; bias: number } {
  let bestT = 1.0;
  let bestObj = Infinity;
  const eps = 1e-7;

  // Single-parameter temperature calibration (each base model already fits its own Radiant intercept)
  for (let t = 0.85; t <= 1.601; t += 0.05) {
    let nll = 0;
    for (let i = 0; i < logits.length; i++) {
      const p = sigmoid(logits[i] / t);
      nll += -(ys[i] * Math.log(Math.max(eps, p)) + (1 - ys[i]) * Math.log(Math.max(eps, 1 - p)));
    }
    const reg = 0.08 * (t - 1.0) ** 2;
    const obj = nll / Math.max(1, logits.length) + reg;
    if (obj < bestObj) {
      bestObj = obj;
      bestT = t;
    }
  }
  return {
    temp: Number(bestT.toFixed(2)),
    bias: 0,
  };
}

/**
 * Stacked 3-Family Post-Draft Prediction Engine (exported as DotaMatchNeuralNet for seamless app integration):
 *  1) Convex L2 Logistic Regression (exact Newton-IRLS linear anchor)
 *  2) Shallow Depth-2 Gradient-Boosted Decision Trees (non-linear draft interactions)
 *  3) True Bootstrap-Bagged Residual MLP (early-stopped strictly on Out-Of-Bag rows)
 *
 * Evaluated via strict 5-fold expanding chronological OOF CV with nested leave-one-fold-out
 * meta-stacking & temperature calibration (zero validation triple-dipping), then refit on
 * 100% of post-burn-in matches so live predictions always reflect the latest week's meta.
 */
export class DotaMatchNeuralNet {
  private inputDim: number;
  private scaler: FeatureScaler;
  private logisticModel: LogisticModel;
  private gbdtModel: GbdtModel | null = null;
  private neuralMembers: ResidualMember[] = [];
  private draftScaler: FeatureScaler;
  private draftModel: LogisticModel;
  private stackWeights = { logistic: 0.35, gbdt: 0.45, neural: 0.2 };
  private calibrationTemp = 1.0;
  private calibrationBias = 0.0;
  private isTrained = false;

  constructor(inputDim = FEATURE_KEYS.length, hp: HyperParameters = DEFAULT_HYPERPARAMS, seed = 202607) {
    this.inputDim = inputDim;
    this.scaler = {
      means: new Float64Array(inputDim),
      stds: new Float64Array(inputDim).fill(1),
    };
    this.logisticModel = { weights: new Float64Array(inputDim), bias: 0 };
    const draftDim = DRAFT_EDGE_FEATURE_KEYS.length;
    this.draftScaler = {
      means: new Float64Array(draftDim),
      stds: new Float64Array(draftDim).fill(1),
    };
    this.draftModel = { weights: new Float64Array(draftDim), bias: 0 };
    const rng = mulberry32(seed);
    this.neuralMembers = [createMember(inputDim, hp, rng)];
  }

  private rawStackedLogitFromScaled(x: Float64Array): {
    zStacked: number;
    zLR: number;
    zGBDT: number;
    zNN: number;
    nnMemberStd: number;
  } {
    const zLR = predictLogisticLogit(this.logisticModel, x);
    const zGBDT = this.gbdtModel ? predictGbdtLogit(this.gbdtModel, x) : zLR;
    const nnOut = predictNeuralLogits(this.neuralMembers, x);
    const zNN = nnOut.mean;
    const zStacked =
      this.stackWeights.logistic * zLR +
      this.stackWeights.gbdt * zGBDT +
      this.stackWeights.neural * zNN;
    return { zStacked, zLR, zGBDT, zNN, nnMemberStd: nnOut.stdProb };
  }

  public predictDetail(rawFeatures: number[]): EnsemblePredictionDetail {
    if (!this.isTrained) {
      return {
        radiantProb: 0.5,
        logisticProb: 0.5,
        gbdtProb: 0.5,
        neuralProb: 0.5,
        ensembleStd: 0.04,
        draftResidualLogit: 0,
      };
    }

    const x = applyScaler(rawFeatures, this.scaler);
    const { zStacked, zLR, zGBDT, zNN, nnMemberStd } = this.rawStackedLogitFromScaled(x);
    const T = Math.max(0.5, this.calibrationTemp);
    const B = this.calibrationBias;

    const radiantProb = sigmoid((zStacked + B) / T);
    const logisticProb = sigmoid((zLR + B) / T);
    const gbdtProb = sigmoid((zGBDT + B) / T);
    const neuralProb = sigmoid((zNN + B) / T);

    // Epistemic disagreement across the 3 model families + bagged neural spread
    const meanFamily = (logisticProb + gbdtProb + neuralProb) / 3;
    const familyVar =
      ((logisticProb - meanFamily) ** 2 +
        (gbdtProb - meanFamily) ** 2 +
        (neuralProb - meanFamily) ** 2) /
      3;
    const ensembleStd = Math.sqrt(familyVar + 0.5 * nnMemberStd * nnMemberStd);

    // Pure combinatorial post-draft residual logit from the dedicated sign-consistent
    // Empirical-Bayes draft-interaction sub-model (zero collinearity sign-flips or tree jumps)
    const draftRaw = DRAFT_EDGE_FEATURE_KEYS.map((k) => {
      const idx = FEATURE_KEYS.indexOf(k);
      return idx >= 0 ? rawFeatures[idx] : 0;
    });
    const xDraft = applyScaler(draftRaw, this.draftScaler);
    let draftResidualLogit = 0;
    for (let j = 0; j < this.draftModel.weights.length; j++) {
      draftResidualLogit += this.draftModel.weights[j] * xDraft[j];
    }

    return {
      radiantProb,
      logisticProb,
      gbdtProb,
      neuralProb,
      ensembleStd,
      draftResidualLogit,
    };
  }

  public predictProbability(rawFeatures: number[]): number {
    return this.predictDetail(rawFeatures).radiantProb;
  }

  public computeDraftResidualLogit(rawFeatures: number[]): number {
    return this.predictDetail(rawFeatures).draftResidualLogit;
  }

  public async trainAsync(
    samples: TrainingSample[],
    hpInput: HyperParameters,
    onProgress?: (epochMetric: EpochMetrics, progressPct: number) => void
  ): Promise<TrainedModelSummary> {
    if (samples.length < 30) {
      throw new Error('At least 30 professional matches are required to train the stacked ensemble.');
    }

    const hp: HyperParameters = { ...DEFAULT_HYPERPARAMS, ...hpInput };
    const totalN = samples.length;

    // 1. Reserve chronological burn-in window so zero-history cold-start Glicko rows don't pollute weights
    const burnInRatio = Math.max(0, Math.min(0.25, hp.burnInRatio ?? 0.15));
    const maxBurnIn = Math.max(0, totalN - 100);
    const burnInCount = Math.min(maxBurnIn, Math.floor(totalN * burnInRatio));
    const usable = samples.slice(burnInCount);
    const usableN = usable.length;

    // 2. Strict Expanding-Window Chronological Out-of-Fold (OOF) Cross-Validation
    const cvFolds = Math.max(3, Math.min(6, hp.cvFolds || 5));
    const minInitTrain = Math.max(40, Math.floor(usableN * 0.45));
    const oofPoolSize = Math.max(20, usableN - minInitTrain);
    const foldSize = Math.max(8, Math.floor(oofPoolSize / cvFolds));

    const oofSampleIdx: number[] = [];
    const oofFoldIds: number[] = [];
    const oofZLR: number[] = [];
    const oofZGBDT: number[] = [];
    const oofZNN: number[] = [];
    const oofY: number[] = [];

    for (let f = 0; f < cvFolds; f++) {
      const splitStart = minInitTrain + f * foldSize;
      const splitEnd = f === cvFolds - 1 ? usableN : Math.min(usableN, splitStart + foldSize);
      if (splitStart >= usableN || splitEnd <= splitStart) continue;

      const trSlice = usable.slice(0, splitStart);
      const vaSlice = usable.slice(splitStart, splitEnd);

      const foldScaler = fitScaler(
        trSlice.map((s) => s.features),
        this.inputDim
      );
      const trX = trSlice.map((s) => applyScaler(s.features, foldScaler));
      const trY = trSlice.map((s) => s.radiant_win);
      const trPatches = trSlice.map((s) => s.patch);
      const vaX = vaSlice.map((s) => applyScaler(s.features, foldScaler));

      const foldLR = fitLogisticModel(trX, trY, hp.l2Lambda, trPatches);
      const foldGBDT = fitGbdtModel(trX, trY, hp, 3031 + f * 719, trPatches);
      const foldNN = fitBaggedResidualMembers(trX, trY, hp, 9091 + f * 1013, false, trPatches).members;

      for (let i = 0; i < vaX.length; i++) {
        oofSampleIdx.push(splitStart + i);
        oofFoldIds.push(f);
        oofZLR.push(predictLogisticLogit(foldLR, vaX[i]));
        oofZGBDT.push(predictGbdtLogit(foldGBDT, vaX[i]));
        oofZNN.push(predictNeuralLogits(foldNN, vaX[i]).mean);
        oofY.push(vaSlice[i].radiant_win);
      }

      if (onProgress) {
        const pct = Math.round(((f + 1) / (cvFolds + 1)) * 80);
        const foldRawProbs = vaX.map((x) => {
          const z =
            0.4 * predictLogisticLogit(foldLR, x) +
            0.35 * predictGbdtLogit(foldGBDT, x) +
            0.25 * predictNeuralLogits(foldNN, x).mean;
          return sigmoid(z);
        });
        const vaY = vaSlice.map((s) => s.radiant_win);
        const foldM = evaluateProbMetrics(foldRawProbs, vaY);
        onProgress(
          {
            epoch: f + 1,
            trainLoss: foldM.loss,
            valLoss: foldM.loss,
            trainAcc: foldM.acc,
            valAcc: foldM.acc,
            stage: `OOF Fold ${f + 1}/${cvFolds}`,
          },
          pct
        );
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }

    // 3. Nested Leave-One-Fold-Out Evaluation (Zero double-dipping on stacking weights or calibration!)
    const nestedCalibratedProbs = new Array<number>(oofY.length);
    const nestedRawStackedProbs = new Array<number>(oofY.length);
    const uniqueFolds = Array.from(new Set(oofFoldIds));

    for (const heldFold of uniqueFolds) {
      const trZLR: number[] = [];
      const trZGBDT: number[] = [];
      const trZNN: number[] = [];
      const trY: number[] = [];
      for (let i = 0; i < oofY.length; i++) {
        if (oofFoldIds[i] !== heldFold) {
          trZLR.push(oofZLR[i]);
          trZGBDT.push(oofZGBDT[i]);
          trZNN.push(oofZNN[i]);
          trY.push(oofY[i]);
        }
      }
      const wFold =
        trY.length >= 25
          ? fitStackWeights(trZLR, trZGBDT, trZNN, trY)
          : { logistic: 0.35, gbdt: 0.45, neural: 0.2 };
      const trStackLogits = trY.map(
        (_, k) => wFold.logistic * trZLR[k] + wFold.gbdt * trZGBDT[k] + wFold.neural * trZNN[k]
      );
      const calFold =
        trY.length >= 25 ? fitTempAndBias(trStackLogits, trY) : { temp: 1.0, bias: 0.0 };

      for (let i = 0; i < oofY.length; i++) {
        if (oofFoldIds[i] === heldFold) {
          const z =
            wFold.logistic * oofZLR[i] +
            wFold.gbdt * oofZGBDT[i] +
            wFold.neural * oofZNN[i];
          nestedRawStackedProbs[i] = sigmoid(z);
          nestedCalibratedProbs[i] = sigmoid((z + calFold.bias) / calFold.temp);
        }
      }
    }

    // Fit production stacking weights & single-parameter temperature calibration on all OOF predictions
    this.stackWeights = fitStackWeights(oofZLR, oofZGBDT, oofZNN, oofY);
    const allOofStackedLogits = oofY.map(
      (_, i) =>
        this.stackWeights.logistic * oofZLR[i] +
        this.stackWeights.gbdt * oofZGBDT[i] +
        this.stackWeights.neural * oofZNN[i]
    );
    const prodCal = fitTempAndBias(allOofStackedLogits, oofY);
    this.calibrationTemp = prodCal.temp;
    this.calibrationBias = prodCal.bias;

    // 4. 100% Fresh Production Refit across ALL post-burn-in matches (zero stale 20% holdout!)
    this.scaler = fitScaler(
      usable.map((s) => s.features),
      this.inputDim
    );
    const fullX = usable.map((s) => applyScaler(s.features, this.scaler));
    const fullY = usable.map((s) => s.radiant_win);
    const fullPatches = usable.map((s) => s.patch);

    this.logisticModel = fitLogisticModel(fullX, fullY, hp.l2Lambda, fullPatches);
    this.gbdtModel = fitGbdtModel(fullX, fullY, hp, 202651, fullPatches);
    const prodNN = fitBaggedResidualMembers(fullX, fullY, hp, 202611, true, fullPatches);
    this.neuralMembers = prodNN.members;

    // Fit dedicated leak-free combinatorial draft-interaction sub-model on post-25%-burn-in rows
    // so early sparse pair-matrix matches don't dilute hero synergy/counter/tail/pick-10 weights.
    const draftBurnIn = Math.min(Math.max(0, totalN - 80), Math.floor(totalN * 0.25));
    const draftUsable = samples.slice(draftBurnIn);
    const draftIndices = DRAFT_EDGE_FEATURE_KEYS.map((k) => FEATURE_KEYS.indexOf(k));
    const draftRawXs = draftUsable.map((s) => draftIndices.map((idx) => (idx >= 0 ? s.features[idx] : 0)));
    const draftYs = draftUsable.map((s) => s.radiant_win);
    const draftPatches = draftUsable.map((s) => s.patch);
    const fittedDraft = fitDraftInteractionModel(draftRawXs, draftYs, 0.16, 0.13, draftPatches);
    this.draftScaler = fittedDraft.scaler;
    this.draftModel = fittedDraft.model;

    this.isTrained = true;

    if (onProgress) {
      const lastH = prodNN.history[prodNN.history.length - 1];
      if (lastH) onProgress({ ...lastH, stage: 'Production 100% Refit Complete' }, 100);
    }

    // 5. Compute Honest OOF Metrics per Base Model + Stacked Ensemble
    const lrOOF = evaluateProbMetrics(oofZLR.map(sigmoid), oofY);
    const gbdtOOF = evaluateProbMetrics(oofZGBDT.map(sigmoid), oofY);
    const nnOOF = evaluateProbMetrics(oofZNN.map(sigmoid), oofY);
    const stackedOOF = evaluateProbMetrics(nestedCalibratedProbs, oofY);
    const rawStackedLoss = binaryLogLoss(nestedRawStackedProbs, oofY);

    const baseModels: BaseModelMetrics[] = [
      {
        key: 'logistic',
        label: 'L2 Logistic (Newton)',
        oofLogLoss: lrOOF.loss,
        oofBrier: lrOOF.brier,
        oofAcc: lrOOF.acc,
        oofRocAuc: lrOOF.rocAuc,
        stackWeight: this.stackWeights.logistic,
      },
      {
        key: 'gbdt',
        label: `Shallow GBDT (${hp.gbdtTrees}×d${hp.gbdtMaxDepth})`,
        oofLogLoss: gbdtOOF.loss,
        oofBrier: gbdtOOF.brier,
        oofAcc: gbdtOOF.acc,
        oofRocAuc: gbdtOOF.rocAuc,
        stackWeight: this.stackWeights.gbdt,
      },
      {
        key: 'neural',
        label: `Bagged Residual Net (×${hp.ensembleSize})`,
        oofLogLoss: nnOOF.loss,
        oofBrier: nnOOF.brier,
        oofAcc: nnOOF.acc,
        oofRocAuc: nnOOF.rocAuc,
        stackWeight: this.stackWeights.neural,
      },
      {
        key: 'stacked',
        label: 'Stacked Calibrated Ensemble',
        oofLogLoss: stackedOOF.loss,
        oofBrier: stackedOOF.brier,
        oofAcc: stackedOOF.acc,
        oofRocAuc: stackedOOF.rocAuc,
        stackWeight: 1.0,
      },
    ];

    // Production in-sample evaluation strictly for train-vs-OOF generalization diagnostics
    const prodProbs = fullX.map((x) => {
      const { zStacked } = this.rawStackedLogitFromScaled(x);
      return sigmoid((zStacked + this.calibrationBias) / this.calibrationTemp);
    });
    const prodTrainMetrics = evaluateProbMetrics(prodProbs, fullY);

    // 6. Blended Feature Importance (Stacked Permutation / Sensitivity across all 3 families)
    const oofXScaled = oofSampleIdx.map((idx) => applyScaler(usable[idx].features, this.scaler));
    const absImpact = new Float64Array(this.inputDim);
    const signedImpact = new Float64Array(this.inputDim);
    const stepEps = 0.5;
    for (let i = 0; i < oofXScaled.length; i++) {
      const baseX = oofXScaled[i];
      for (let f = 0; f < this.inputDim; f++) {
        const orig = baseX[f];
        baseX[f] = orig + stepEps;
        const zPlus = this.rawStackedLogitFromScaled(baseX).zStacked;
        baseX[f] = orig - stepEps;
        const zMinus = this.rawStackedLogitFromScaled(baseX).zStacked;
        baseX[f] = orig;
        const deriv = (zPlus - zMinus) / (2 * stepEps * Math.max(0.5, this.calibrationTemp));
        absImpact[f] += Math.abs(deriv);
        signedImpact[f] += deriv;
      }
    }
    let maxImp = 1e-6;
    for (let f = 0; f < this.inputDim; f++) {
      if (absImpact[f] > maxImp) maxImp = absImpact[f];
    }

    const featureImportances: FeatureImportanceItem[] = FEATURE_DEFINITIONS.map((def, i) => ({
      key: def.key,
      label: def.label,
      group: def.group,
      importance: (absImpact[i] / maxImp) * 100,
      direction: signedImpact[i] / Math.max(1, oofXScaled.length),
    })).sort((a, b) => b.importance - a.importance);

    // 7. Build Backtest Table (strictly OOF probabilities for val rows, production probs for early rows)
    const oofMap = new Map<number, number>();
    for (let i = 0; i < oofSampleIdx.length; i++) {
      oofMap.set(usable[oofSampleIdx[i]].match_id, nestedCalibratedProbs[i]);
    }

    const backtest: BacktestPrediction[] = [];
    for (let i = 0; i < usable.length; i++) {
      const s = usable[i];
      const oofP = oofMap.get(s.match_id);
      const isVal = oofP !== undefined;
      const p = isVal ? oofP : prodProbs[i];
      backtest.push({
        match_id: s.match_id,
        start_time: s.start_time,
        radiant_name: s.radiant_name,
        dire_name: s.dire_name,
        league_name: s.league_name,
        actualRadiantWin: s.radiant_win === 1,
        predictedRadiantProb: p,
        correct: (p >= 0.5 ? 1 : 0) === s.radiant_win,
        brierError: (p - s.radiant_win) ** 2,
        split: isVal ? 'val' : 'train',
      });
    }
    backtest.sort((a, b) => b.start_time - a.start_time);

    return {
      hyperParams: hp,
      trainCount: usableN - oofY.length,
      valCount: oofY.length,
      burnInCount,
      productionTrainCount: usableN,
      oofCount: oofY.length,
      cvFolds,
      finalTrainLoss: prodTrainMetrics.loss,
      finalValLoss: stackedOOF.loss,
      rawValLoss: rawStackedLoss,
      finalTrainAcc: prodTrainMetrics.acc,
      finalValAcc: stackedOOF.acc,
      brierScore: stackedOOF.brier,
      rocAuc: stackedOOF.rocAuc,
      calibrationTemp: this.calibrationTemp,
      calibrationBias: this.calibrationBias,
      ensembleSize: hp.ensembleSize,
      stackWeights: { ...this.stackWeights },
      baseModels,
      history: prodNN.history,
      calibration: computeCalibration(nestedCalibratedProbs, oofY),
      featureImportances,
      backtest,
      trainedAt: Date.now(),
    };
  }

  public explainPrediction(
    featureVector: number[],
    featureMap: Record<FeatureKey, number>
  ): {
    radiantWinProb: number;
    detail: EnsemblePredictionDetail;
    attributions: PredictionAttribution[];
  } {
    const detail = this.predictDetail(featureVector);
    const radiantWinProb = detail.radiantProb;

    const groups: Array<{
      group: PredictionAttribution['group'];
      keys: FeatureKey[];
      describe: () => string;
    }> = [
      {
        group: 'Team Glicko & Form',
        keys: ['teamEloDiff', 'playerEloDiff', 'oppAdjFormDiff', 'tournamentMomentumDiff', 'teamSideAffinityDiff'],
        describe: () => {
          const eloPts = Math.round(featureMap.teamEloDiff * 400);
          const pEloPts = Math.round(featureMap.playerEloDiff * 400);
          const sidePts = (featureMap.teamSideAffinityDiff * 100).toFixed(1);
          return `Team Glicko Δ ${eloPts >= 0 ? '+' : ''}${eloPts} · 5-Player Δ ${pEloPts >= 0 ? '+' : ''}${pEloPts} · Side Split ${Number(sidePts) >= 0 ? '+' : ''}${sidePts}%`;
        },
      },
      {
        group: 'Head-to-Head & Series',
        keys: ['h2hWinRateDiff', 'h2hMomentum', 'inSeriesMomentum'],
        describe: () => {
          const wr = ((0.5 + featureMap.h2hWinRateDiff) * 100).toFixed(1);
          const ser = featureMap.inSeriesMomentum;
          return `H2H Radiant ${wr}%${Math.abs(ser) > 0.01 ? ` · In-Series ${ser > 0 ? '+' : ''}${ser.toFixed(1)}` : ''}`;
        },
      },
      {
        group: 'Time-Decayed Counters & Synergy',
        keys: ['patchHeroWinDiff', 'synergyDiff', 'counterMatchupDiff', 'hardCounterTailDiff'],
        describe: () => {
          const cnt = (featureMap.counterMatchupDiff * 100).toFixed(1);
          const syn = (featureMap.synergyDiff * 100).toFixed(1);
          const tail = (featureMap.hardCounterTailDiff * 100).toFixed(1);
          return `25-Pair Δ ${Number(cnt) >= 0 ? '+' : ''}${cnt}% · Tail ${Number(tail) >= 0 ? '+' : ''}${tail}% · Syn ${Number(syn) >= 0 ? '+' : ''}${syn}%`;
        },
      },
      {
        group: 'Draft Order & Composition',
        keys: ['lastPickLeverageDiff', 'draftScalingDiff', 'draftControlDiff', 'draftRangeBalanceDiff'],
        describe: () => {
          const lp = featureMap.lastPickLeverageDiff;
          const lpText = lp > 0.05 ? 'Rad Last Pick' : lp < -0.05 ? 'Dire Last Pick' : 'Neutral Order';
          const sc = featureMap.draftScalingDiff;
          return `${lpText} · Scaling ${sc >= 0 ? '+' : ''}${sc.toFixed(2)} · Control ${featureMap.draftControlDiff >= 0 ? '+' : ''}${featureMap.draftControlDiff.toFixed(2)}`;
        },
      },
      {
        group: 'Player & Hero Alpha',
        keys: ['playerOverallWinDiff', 'playerHeroAlphaDiff', 'playerHeroExpDiff', 'playerFarmPaceDiff'],
        describe: () => {
          const alpha = (featureMap.playerHeroAlphaDiff * 100).toFixed(1);
          const exp = featureMap.playerHeroExpDiff.toFixed(2);
          return `Hero Alpha ${Number(alpha) >= 0 ? '+' : ''}${alpha}% · Comfort Δ ${Number(exp) >= 0 ? '+' : ''}${exp}`;
        },
      },
    ];

    const xFull = applyScaler(featureVector, this.scaler);
    const T = Math.max(0.5, this.calibrationTemp);
    const B = this.calibrationBias;

    const attributions: PredictionAttribution[] = groups.map((g) => {
      if (!this.isTrained) {
        return { group: g.group, deltaPct: 0, detail: g.describe() };
      }
      const xAblated = new Float64Array(xFull);
      for (const k of g.keys) {
        const idx = FEATURE_KEYS.indexOf(k);
        if (idx >= 0) xAblated[idx] = 0;
      }
      const ablatedZ = this.rawStackedLogitFromScaled(xAblated).zStacked;
      const probWithoutGroup = sigmoid((ablatedZ + B) / T);
      return {
        group: g.group,
        deltaPct: (radiantWinProb - probWithoutGroup) * 100,
        detail: g.describe(),
      };
    });

    return { radiantWinProb, detail, attributions };
  }
}
