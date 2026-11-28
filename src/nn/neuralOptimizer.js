/**
 * Neural Network Surrogate & Differentiable Engine Design Optimizer.
 *
 * Implements from scratch (pure Float64Array, zero dependencies):
 *  1. Seeded Mulberry32 PRNG + Latin Hypercube Sampling (LHS)
 *  2. Differentiable Multi-Layer Perceptron (MLP) with SiLU, Tanh, Sigmoid, Linear
 *     supporting full backprop to both weights AND inputs (dLoss/dInput)
 *  3. Adam optimizer for both weight training and latent design-space gradient ascent
 *  4. Physics-Informed Surrogate MLP S_phi(u) -> 8 physical KPIs & constraint predictions
 *  5. Neural Design Generator Policy G_theta(context) -> u* trained end-to-end
 *     through S_phi via backpropagation
 *  6. Active Neural Optimization Loop: LHS -> Train Surrogate -> Gradient Ascent +
 *     Generator Training -> Exact Physics Verification -> Active Refinement.
 */

import {
  NUM_DESIGN_PARAMS,
  decodeDesignVector,
  encodeDesignParams,
  evaluateEngine,
  getBaselineDesign,
  normalizeContext,
} from '../physics/engineModel.js';

export const SURROGATE_TARGETS = [
  'peakPowerNorm',
  'powerbandNorm',
  'meanTorqueNorm',
  'efficiencyNorm',
  'massNorm',
  'knockIndex',
  'pistonSpeedNorm',
  'runnerMach',
];

/**
 * Deterministic PRNG (Mulberry32) for reproducible neural training.
 */
export function createRng(seed = 42) {
  let state = seed >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

function logit(u) {
  const clipped = Math.max(1e-4, Math.min(1.0 - 1e-4, u));
  return Math.log(clipped / (1.0 - clipped));
}

function applyActivation(x, act) {
  if (act === 'silu') return x * sigmoid(x);
  if (act === 'tanh') return Math.tanh(x);
  if (act === 'sigmoid') return sigmoid(x);
  return x;
}

function applyActivationGrad(x, act) {
  if (act === 'silu') {
    const s = sigmoid(x);
    return s + x * s * (1.0 - s);
  }
  if (act === 'tanh') {
    const t = Math.tanh(x);
    return 1.0 - t * t;
  }
  if (act === 'sigmoid') {
    const s = sigmoid(x);
    return s * (1.0 - s);
  }
  return 1.0;
}

/**
 * Fully differentiable Multi-Layer Perceptron with Adam state.
 */
export class MLP {
  /**
   * @param {number[]} layerSizes - e.g. [14, 64, 64, 32, 8]
   * @param {string[]} activations - length = layerSizes.length - 1
   * @param {number} seed
   */
  constructor(layerSizes, activations, seed = 42) {
    this.layerSizes = layerSizes;
    this.activations = activations;
    this.numLayers = layerSizes.length - 1;
    const rng = createRng(seed);

    this.weights = [];
    this.biases = [];
    this.dWeights = [];
    this.dBiases = [];

    // Adam moment buffers
    this.mW = [];
    this.vW = [];
    this.mB = [];
    this.vB = [];
    this.adamStep = 0;

    for (let l = 0; l < this.numLayers; l++) {
      const fanIn = layerSizes[l];
      const fanOut = layerSizes[l + 1];
      const scale = activations[l] === 'linear' || activations[l] === 'sigmoid'
        ? Math.sqrt(1.0 / fanIn)
        : Math.sqrt(2.0 / fanIn);

      const W = new Float64Array(fanOut * fanIn);
      for (let i = 0; i < W.length; i++) {
        W[i] = randn(rng) * scale;
      }

      this.weights.push(W);
      this.biases.push(new Float64Array(fanOut));
      this.dWeights.push(new Float64Array(fanOut * fanIn));
      this.dBiases.push(new Float64Array(fanOut));

      this.mW.push(new Float64Array(fanOut * fanIn));
      this.vW.push(new Float64Array(fanOut * fanIn));
      this.mB.push(new Float64Array(fanOut));
      this.vB.push(new Float64Array(fanOut));
    }
  }

  /**
   * Forward pass for a single sample vector x.
   * Returns { output, cache } where cache stores pre/post activations for backprop.
   */
  forward(x) {
    const preActs = [];
    const postActs = [Float64Array.from(x)];

    let curr = postActs[0];
    for (let l = 0; l < this.numLayers; l++) {
      const fanIn = this.layerSizes[l];
      const fanOut = this.layerSizes[l + 1];
      const W = this.weights[l];
      const b = this.biases[l];
      const act = this.activations[l];

      const z = new Float64Array(fanOut);
      const a = new Float64Array(fanOut);
      for (let j = 0; j < fanOut; j++) {
        let sum = b[j];
        const rowOffset = j * fanIn;
        for (let i = 0; i < fanIn; i++) {
          sum += W[rowOffset + i] * curr[i];
        }
        z[j] = sum;
        a[j] = applyActivation(sum, act);
      }
      preActs.push(z);
      postActs.push(a);
      curr = a;
    }

    return { output: curr, preActs, postActs };
  }

  zeroGrad() {
    for (let l = 0; l < this.numLayers; l++) {
      this.dWeights[l].fill(0.0);
      this.dBiases[l].fill(0.0);
    }
  }

  /**
   * Backward pass given dLoss/dOutput and forward cache.
   * Accumulates weight/bias gradients (optionally if accumulateWeights=true)
   * and returns dLoss/dInput.
   */
  backward(dOut, cache, accumulateWeights = true) {
    let delta = Float64Array.from(dOut);

    for (let l = this.numLayers - 1; l >= 0; l--) {
      const fanIn = this.layerSizes[l];
      const fanOut = this.layerSizes[l + 1];
      const z = cache.preActs[l];
      const aPrev = cache.postActs[l];
      const act = this.activations[l];
      const W = this.weights[l];

      const dz = new Float64Array(fanOut);
      for (let j = 0; j < fanOut; j++) {
        dz[j] = delta[j] * applyActivationGrad(z[j], act);
      }

      if (accumulateWeights) {
        const dW = this.dWeights[l];
        const dB = this.dBiases[l];
        for (let j = 0; j < fanOut; j++) {
          dB[j] += dz[j];
          const rowOffset = j * fanIn;
          const dzj = dz[j];
          for (let i = 0; i < fanIn; i++) {
            dW[rowOffset + i] += dzj * aPrev[i];
          }
        }
      }

      const dPrev = new Float64Array(fanIn);
      for (let j = 0; j < fanOut; j++) {
        const rowOffset = j * fanIn;
        const dzj = dz[j];
        for (let i = 0; i < fanIn; i++) {
          dPrev[i] += W[rowOffset + i] * dzj;
        }
      }
      delta = dPrev;
    }

    return delta;
  }

  /**
   * Apply Adam update using accumulated gradients divided by batchSize.
   */
  stepAdam(lr = 3e-3, batchSize = 1, weightDecay = 1e-5, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
    this.adamStep += 1;
    const invBatch = 1.0 / Math.max(1, batchSize);
    const b1Corr = 1.0 - Math.pow(beta1, this.adamStep);
    const b2Corr = 1.0 - Math.pow(beta2, this.adamStep);

    for (let l = 0; l < this.numLayers; l++) {
      const W = this.weights[l];
      const dW = this.dWeights[l];
      const mW = this.mW[l];
      const vW = this.vW[l];

      for (let i = 0; i < W.length; i++) {
        const g = dW[i] * invBatch + weightDecay * W[i];
        mW[i] = beta1 * mW[i] + (1.0 - beta1) * g;
        vW[i] = beta2 * vW[i] + (1.0 - beta2) * g * g;
        const mHat = mW[i] / b1Corr;
        const vHat = vW[i] / b2Corr;
        W[i] -= lr * (mHat / (Math.sqrt(vHat) + eps));
      }

      const b = this.biases[l];
      const dB = this.dBiases[l];
      const mB = this.mB[l];
      const vB = this.vB[l];

      for (let j = 0; j < b.length; j++) {
        const g = dB[j] * invBatch;
        mB[j] = beta1 * mB[j] + (1.0 - beta1) * g;
        vB[j] = beta2 * vB[j] + (1.0 - beta2) * g * g;
        const mHat = mB[j] / b1Corr;
        const vHat = vB[j] / b2Corr;
        b[j] -= lr * (mHat / (Math.sqrt(vHat) + eps));
      }
    }
  }

  getParamCount() {
    let total = 0;
    for (let l = 0; l < this.numLayers; l++) {
      total += this.weights[l].length + this.biases[l].length;
    }
    return total;
  }
}

/**
 * Extract normalized 8D target vector from exact physics evaluation.
 */
export function extractSurrogateTargets(evalResult) {
  const m = evalResult.metrics;
  const g = evalResult.geometry;
  return Float64Array.from([
    m.peakPowerKw / 80.0,
    m.powerbandScoreKw / 70.0,
    m.meanTorqueNm / 80.0,
    320.0 / Math.max(200.0, m.avgBsfcGPerKwh),
    g.totalMassKg / 60.0,
    m.maxKnockIndex,
    m.maxPistonSpeedMs / 25.0,
    m.maxRunnerMach,
  ]);
}

/**
 * Differentiable objective loss L(yHat) and dL/dyHat computed on surrogate predictions.
 * Minimizing L maximizes the Formula Student objective while enforcing smooth hinge penalties
 * on knock, piston speed, and runner Mach limits.
 */
export function surrogateLossAndGrad(yHat, context) {
  const w = context.weights;
  // Convert normalized surrogate outputs back to objective scale
  const peakPowerScore = (yHat[0] * 80.0) / 65.0;
  const powerbandScore = (yHat[1] * 70.0) / 55.0;
  const effScore = yHat[3]; // 320 / avgBsfc
  const massNorm = Math.max(0.30, yHat[4]); // totalMassKg / 60
  const massScore = 36.0 / (massNorm * 60.0);

  const rawObj =
    w.powerband * powerbandScore +
    w.peakPower * peakPowerScore +
    w.efficiency * effScore +
    w.lightweight * massScore;

  // Smooth quadratic hinge penalties (matches engineModel.js limits)
  const knockEx = Math.max(0.0, yHat[5] - 0.98) / 0.08;
  const pistonEx = Math.max(0.0, (yHat[6] * 25.0 - 24.1) / 4.0);
  const machEx = Math.max(0.0, (yHat[7] - 0.59) / 0.10);

  const penalty = 1.40 * (knockEx * knockEx + pistonEx * pistonEx + machEx * machEx);
  const loss = -rawObj + penalty;

  const dLoss = new Float64Array(8);
  dLoss[0] = -w.peakPower * (80.0 / 65.0);
  dLoss[1] = -w.powerband * (70.0 / 55.0);
  dLoss[2] = 0.0;
  dLoss[3] = -w.efficiency;
  dLoss[4] = yHat[4] > 0.30 ? w.lightweight * (0.6 / (massNorm * massNorm)) : 0.0;
  dLoss[5] = yHat[5] > 0.98 ? 2.80 * knockEx * (1.0 / 0.08) : 0.0;
  dLoss[6] = yHat[6] * 25.0 > 24.1 ? 2.80 * pistonEx * (25.0 / 4.0) : 0.0;
  dLoss[7] = yHat[7] > 0.59 ? 2.80 * machEx * (1.0 / 0.10) : 0.0;

  return { loss, dLoss, predictedObj: -loss };
}

/**
 * Latin Hypercube Sampling in [0, 1]^dim.
 */
export function latinHypercubeSample(numSamples, dim, rng) {
  const samples = [];
  for (let i = 0; i < numSamples; i++) {
    samples.push(new Float64Array(dim));
  }
  for (let d = 0; d < dim; d++) {
    const perm = new Int32Array(numSamples);
    for (let i = 0; i < numSamples; i++) perm[i] = i;
    for (let i = numSamples - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }
    for (let i = 0; i < numSamples; i++) {
      samples[i][d] = (perm[i] + rng()) / numSamples;
    }
  }
  return samples;
}

/**
 * Train Surrogate MLP on dataset for a given number of epochs.
 */
function trainSurrogateEpochs(surrogate, dataset, epochs, batchSize, lr, rng) {
  const n = dataset.length;
  const indices = new Int32Array(n);
  for (let i = 0; i < n; i++) indices[i] = i;

  const losses = [];
  for (let epoch = 0; epoch < epochs; epoch++) {
    // Shuffle
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }

    let epochLoss = 0.0;
    for (let start = 0; start < n; start += batchSize) {
      const end = Math.min(n, start + batchSize);
      const bs = end - start;
      surrogate.zeroGrad();

      for (let idx = start; idx < end; idx++) {
        const sample = dataset[indices[idx]];
        const cache = surrogate.forward(sample.u);
        const yHat = cache.output;
        const yTrue = sample.y;

        const dOut = new Float64Array(8);
        let mse = 0.0;
        for (let k = 0; k < 8; k++) {
          const diff = yHat[k] - yTrue[k];
          mse += diff * diff;
          dOut[k] = (2.0 / 8.0) * diff;
        }
        epochLoss += mse / 8.0;
        surrogate.backward(dOut, cache, true);
      }

      surrogate.stepAdam(lr, bs, 1e-5);
    }
    losses.push(epochLoss / n);
  }
  return losses;
}

/**
 * Run Adam gradient ascent in latent design space z (u = sigmoid(z))
 * backpropagating directly through the trained neural surrogate S_phi.
 */
function optimizeViaSurrogateGradients(surrogate, initU, context, steps = 90, lr = 0.08) {
  const dim = NUM_DESIGN_PARAMS;
  const z = new Float64Array(dim);
  const m = new Float64Array(dim);
  const v = new Float64Array(dim);

  for (let i = 0; i < dim; i++) {
    z[i] = logit(initU[i]);
  }

  let bestU = Float64Array.from(initU);
  let bestPredObj = -Infinity;

  for (let t = 1; t <= steps; t++) {
    const u = new Float64Array(dim);
    for (let i = 0; i < dim; i++) u[i] = sigmoid(z[i]);

    const cache = surrogate.forward(u);
    const { dLoss, predictedObj } = surrogateLossAndGrad(cache.output, context);

    if (predictedObj > bestPredObj) {
      bestPredObj = predictedObj;
      bestU = Float64Array.from(u);
    }

    // Backprop through surrogate WITHOUT accumulating surrogate weight grads
    const dU = surrogate.backward(dLoss, cache, false);

    const b1 = 0.9;
    const b2 = 0.999;
    const b1c = 1.0 - Math.pow(b1, t);
    const b2c = 1.0 - Math.pow(b2, t);

    for (let i = 0; i < dim; i++) {
      // Chain rule: du/dz = u * (1 - u)
      const gz = dU[i] * u[i] * (1.0 - u[i]);
      m[i] = b1 * m[i] + (1.0 - b1) * gz;
      v[i] = b2 * v[i] + (1.0 - b2) * gz * gz;
      const mHat = m[i] / b1c;
      const vHat = v[i] / b2c;
      z[i] -= lr * (mHat / (Math.sqrt(vHat) + 1e-8));
      z[i] = Math.max(-7.0, Math.min(7.0, z[i]));
    }
  }

  return { u: bestU, predictedObj: bestPredObj };
}

/**
 * Build conditioning vector c in R^6 for the Neural Design Generator G_theta(c) -> u*.
 */
export function encodeConditioningVector(context) {
  const ctx = normalizeContext(context);
  const w = ctx.weights;
  return Float64Array.from([
    ctx.restrictorMm / 25.0,
    ctx.fuelId === 'e85' ? 1.0 : 0.0,
    ctx.cylinders / 4.0,
    w.powerband,
    w.peakPower,
    w.efficiency,
  ]);
}

/**
 * Train the Neural Policy/Generator Network G_theta(c) -> u* end-to-end
 * by backpropagating surrogate objective gradients through frozen S_phi into G_theta.
 */
function trainGeneratorPolicy(generator, surrogate, context, steps = 80, lr = 4e-3, rng) {
  const baseCond = encodeConditioningVector(context);
  const losses = [];

  for (let step = 0; step < steps; step++) {
    generator.zeroGrad();
    const batch = 6;
    let avgLoss = 0.0;

    for (let b = 0; b < batch; b++) {
      // Perturb objective weights slightly around target context so policy generalizes smoothly
      const cond = Float64Array.from(baseCond);
      const localWeights = { ...context.weights };
      if (b > 0) {
        const j0 = (rng() - 0.5) * 0.14;
        const j1 = (rng() - 0.5) * 0.14;
        const j2 = (rng() - 0.5) * 0.14;
        localWeights.powerband = Math.max(0.05, context.weights.powerband + j0);
        localWeights.peakPower = Math.max(0.05, context.weights.peakPower + j1);
        localWeights.efficiency = Math.max(0.05, context.weights.efficiency + j2);
        const sum = localWeights.powerband + localWeights.peakPower + localWeights.efficiency + localWeights.lightweight;
        localWeights.powerband /= sum;
        localWeights.peakPower /= sum;
        localWeights.efficiency /= sum;
        localWeights.lightweight /= sum;
        cond[3] = localWeights.powerband;
        cond[4] = localWeights.peakPower;
        cond[5] = localWeights.efficiency;
      }

      const genCache = generator.forward(cond);
      const uPred = genCache.output;

      const surCache = surrogate.forward(uPred);
      const { loss, dLoss } = surrogateLossAndGrad(surCache.output, {
        ...context,
        weights: localWeights,
      });
      avgLoss += loss;

      const dU = surrogate.backward(dLoss, surCache, false);
      generator.backward(dU, genCache, true);
    }

    generator.stepAdam(lr, batch, 1e-5);
    losses.push(avgLoss / batch);
  }

  const finalOut = generator.forward(baseCond).output;
  return { u: finalOut, losses };
}

/**
 * Feasibility-first comparison: feasible designs strictly dominate infeasible ones;
 * ties are broken by higher objectiveScore (or lower totalPenalty when both infeasible).
 */
export function isBetterEvaluation(cand, best) {
  if (!best) return true;
  const cm = cand.metrics;
  const bm = best.metrics;
  if (cm.feasible && !bm.feasible) return true;
  if (!cm.feasible && bm.feasible) return false;
  if (!cm.feasible && !bm.feasible) {
    return cm.totalPenalty !== bm.totalPenalty
      ? cm.totalPenalty < bm.totalPenalty
      : cm.objectiveScore > bm.objectiveScore;
  }
  return cm.objectiveScore > bm.objectiveScore;
}

/**
 * Initialize a stateful Active Neural Engine Optimization session so callers
 * can step round-by-round (sync or async with live UI progress updates).
 */
export function createOptimizationSession(rawContext = {}, options = {}) {
  const context = normalizeContext(rawContext);
  const seed = options.seed ?? 2026;
  const initialSamples = options.initialSamples ?? 160;
  const activeRounds = options.activeRounds ?? 5;
  const surrogateEpochsInit = options.surrogateEpochsInit ?? 75;
  const surrogateEpochsRefine = options.surrogateEpochsRefine ?? 35;
  const multiStarts = options.multiStarts ?? 10;

  const rng = createRng(seed);
  const tStart = Date.now();

  const baselineDesign = getBaselineDesign(context);
  const baselineEval = evaluateEngine(baselineDesign, context);
  const baselineU = encodeDesignParams(baselineDesign);

  const dataset = [];
  const lhsSamples = latinHypercubeSample(initialSamples, NUM_DESIGN_PARAMS, rng);
  lhsSamples[0] = Float64Array.from(baselineU);

  let bestEval = baselineEval;
  let bestU = Float64Array.from(baselineU);

  for (let i = 0; i < lhsSamples.length; i++) {
    const u = lhsSamples[i];
    const design = decodeDesignVector(u);
    const ev = evaluateEngine(design, context, { rpmPoints: 17 });
    dataset.push({ u, y: extractSurrogateTargets(ev), evalResult: ev });
    if (isBetterEvaluation(ev, bestEval)) {
      bestEval = ev;
      bestU = Float64Array.from(u);
    }
  }

  const surrogate = new MLP(
    [NUM_DESIGN_PARAMS, 64, 64, 32, 8],
    ['silu', 'silu', 'silu', 'linear'],
    seed + 1
  );
  const generator = new MLP(
    [6, 48, 48, NUM_DESIGN_PARAMS],
    ['silu', 'silu', 'sigmoid'],
    seed + 2
  );

  const surrogateLosses = trainSurrogateEpochs(
    surrogate,
    dataset,
    surrogateEpochsInit,
    24,
    3.5e-3,
    rng
  );

  const history = [
    {
      round: 0,
      phase: 'LHS Exploration + Initial Surrogate Fit',
      datasetSize: dataset.length,
      surrogateMse: surrogateLosses[surrogateLosses.length - 1],
      generatorLoss: null,
      bestScore: bestEval.metrics.objectiveScore,
      peakPowerKw: bestEval.metrics.peakPowerKw,
      powerbandScoreKw: bestEval.metrics.powerbandScoreKw,
      avgBsfcGPerKwh: bestEval.metrics.avgBsfcGPerKwh,
      totalMassKg: bestEval.geometry.totalMassKg,
      feasible: bestEval.metrics.feasible,
    },
  ];

  return {
    context,
    options: { activeRounds, surrogateEpochsRefine, multiStarts },
    rng,
    tStart,
    baselineDesign,
    dataset,
    surrogate,
    generator,
    bestEval,
    bestU,
    history,
    currentRound: 0,
  };
}

/**
 * Advance one Active Neural Surrogate + Generator Policy optimization round.
 */
export function stepOptimizationRound(session) {
  session.currentRound += 1;
  const r = session.currentRound;
  const { context, dataset, surrogate, generator, rng, options } = session;

  const candidatesU = [];
  const genRes = trainGeneratorPolicy(generator, surrogate, context, 65, 3.5e-3, rng);
  candidatesU.push(genRes.u);

  const sorted = [...dataset].sort(
    (a, b) => b.evalResult.metrics.objectiveScore - a.evalResult.metrics.objectiveScore
  );

  for (let s = 0; s < options.multiStarts; s++) {
    let startU;
    if (s === 0) {
      startU = session.bestU;
    } else if (s === 1) {
      startU = genRes.u;
    } else if (s < 5 && s < sorted.length) {
      startU = new Float64Array(NUM_DESIGN_PARAMS);
      for (let d = 0; d < NUM_DESIGN_PARAMS; d++) {
        startU[d] = Math.max(0.02, Math.min(0.98, sorted[s].u[d] + (rng() - 0.5) * 0.12));
      }
    } else {
      startU = new Float64Array(NUM_DESIGN_PARAMS);
      for (let d = 0; d < NUM_DESIGN_PARAMS; d++) {
        startU[d] = 0.1 + 0.8 * rng();
      }
    }
    const opt = optimizeViaSurrogateGradients(surrogate, startU, context, 95, 0.075);
    candidatesU.push(opt.u);
  }

  for (let p = 0; p < 8; p++) {
    const pert = new Float64Array(NUM_DESIGN_PARAMS);
    const scale = 0.08 * Math.pow(0.72, r - 1);
    for (let d = 0; d < NUM_DESIGN_PARAMS; d++) {
      pert[d] = Math.max(0.0, Math.min(1.0, session.bestU[d] + randn(rng) * scale));
    }
    candidatesU.push(pert);
  }

  for (const cu of candidatesU) {
    const design = decodeDesignVector(cu);
    const ev = evaluateEngine(design, context, { rpmPoints: 25 });
    dataset.push({ u: Float64Array.from(cu), y: extractSurrogateTargets(ev), evalResult: ev });
    if (isBetterEvaluation(ev, session.bestEval)) {
      session.bestEval = ev;
      session.bestU = Float64Array.from(cu);
    }
  }

  const refineLosses = trainSurrogateEpochs(
    surrogate,
    dataset,
    options.surrogateEpochsRefine,
    24,
    2.2e-3,
    rng
  );

  const entry = {
    round: r,
    phase: `Active Neural Round ${r}`,
    datasetSize: dataset.length,
    surrogateMse: refineLosses[refineLosses.length - 1],
    generatorLoss: genRes.losses[genRes.losses.length - 1],
    bestScore: session.bestEval.metrics.objectiveScore,
    peakPowerKw: session.bestEval.metrics.peakPowerKw,
    powerbandScoreKw: session.bestEval.metrics.powerbandScoreKw,
    avgBsfcGPerKwh: session.bestEval.metrics.avgBsfcGPerKwh,
    totalMassKg: session.bestEval.geometry.totalMassKg,
    feasible: session.bestEval.metrics.feasible,
  };
  session.history.push(entry);
  return entry;
}

/**
 * Finalize session with 29-point high-res RPM sweep and surrogate accuracy metrics.
 */
export function finalizeOptimizationSession(session) {
  const { context, baselineDesign, bestEval, bestU, history, dataset, surrogate, generator, tStart } = session;
  const finalBaseline = evaluateEngine(baselineDesign, context, { rpmPoints: 29 });
  const finalBest = evaluateEngine(bestEval.design, context, { rpmPoints: 29 });

  let mseCheck = 0.0;
  const checkCount = Math.min(40, dataset.length);
  for (let i = dataset.length - checkCount; i < dataset.length; i++) {
    const pred = surrogate.forward(dataset[i].u).output;
    for (let k = 0; k < 8; k++) {
      const diff = pred[k] - dataset[i].y[k];
      mseCheck += diff * diff;
    }
  }
  const surrogateRmse = Math.sqrt(mseCheck / (checkCount * 8));

  return {
    context,
    baseline: finalBaseline,
    best: finalBest,
    bestU,
    history,
    modelStats: {
      surrogateParams: surrogate.getParamCount(),
      generatorParams: generator.getParamCount(),
      totalParams: surrogate.getParamCount() + generator.getParamCount(),
      datasetSize: dataset.length,
      surrogateRmse,
      elapsedMs: Date.now() - tStart,
    },
    surrogate,
    generator,
  };
}

/**
 * Synchronous Active Neural Engine Optimization Pipeline.
 */
export function runNeuralEngineOptimization(rawContext = {}, options = {}) {
  const session = createOptimizationSession(rawContext, options);
  if (options.onProgress) {
    options.onProgress(session.history[0], session.bestEval);
  }
  for (let r = 1; r <= session.options.activeRounds; r++) {
    const entry = stepOptimizationRound(session);
    if (options.onProgress) {
      options.onProgress(entry, session.bestEval);
    }
  }
  return finalizeOptimizationSession(session);
}

/**
 * Non-blocking async pipeline yielding to the browser event loop between rounds
 * so charts and CAD schematics animate smoothly in real time.
 */
export async function runNeuralEngineOptimizationAsync(rawContext = {}, options = {}) {
  const yieldFrame = () => new Promise((resolve) => setTimeout(resolve, 16));
  const session = createOptimizationSession(rawContext, options);
  if (options.onProgress) {
    options.onProgress(session.history[0], session.bestEval, session);
  }
  await yieldFrame();

  for (let r = 1; r <= session.options.activeRounds; r++) {
    const entry = stepOptimizationRound(session);
    if (options.onProgress) {
      options.onProgress(entry, session.bestEval, session);
    }
    await yieldFrame();
  }
  return finalizeOptimizationSession(session);
}
