import test from 'node:test';
import assert from 'node:assert/strict';

import {
  computeRestrictorCharacteristics,
  evaluateEngine,
  getBaselineDesign,
  normalizeContext,
} from '../src/physics/engineModel.js';
import {
  MLP,
  runNeuralEngineOptimization,
} from '../src/nn/neuralOptimizer.js';

test('Restrictor choked flow matches 1D isentropic theory and scales with area', () => {
  const ctx20 = normalizeContext({ restrictorMm: 20.0, fuelId: 'gasoline', cylinders: 4 });
  const ctx19 = normalizeContext({ restrictorMm: 19.0, fuelId: 'e85', cylinders: 4 });
  const design = getBaselineDesign(ctx20);

  const r20 = computeRestrictorCharacteristics(design, ctx20);
  const r19 = computeRestrictorCharacteristics(design, ctx19);

  // Ideal isentropic choked mass flow at 20 mm, 101.325 kPa, 298.15 K is ~74.5 g/s
  assert.ok(r20.mDotIdeal * 1000 > 74.0 && r20.mDotIdeal * 1000 < 75.0);
  assert.ok(r20.mDotChoked < r20.mDotIdeal);
  assert.ok(r20.cdEffective > 0.90 && r20.cdEffective < 0.98);

  const areaRatio = (19 * 19) / (20 * 20);
  assert.ok(Math.abs(r19.mDotIdeal / r20.mDotIdeal - areaRatio) < 1e-6);
});

test('Venturi diffuser stall degrades pressure recovery & plenum damps 1-cyl pulses', () => {
  const ctx1 = normalizeContext({ restrictorMm: 20.0, cylinders: 1 });
  const base1 = getBaselineDesign(ctx1);

  const goodDiff = computeRestrictorCharacteristics({ ...base1, diffuserAngleDeg: 3.6 }, ctx1);
  const stalledDiff = computeRestrictorCharacteristics({ ...base1, diffuserAngleDeg: 7.5 }, ctx1);
  assert.ok(goodDiff.cpr > stalledDiff.cpr + 0.15);

  const smallPlenum = computeRestrictorCharacteristics({ ...base1, plenumVolumeRatio: 1.2 }, ctx1);
  const largePlenum = computeRestrictorCharacteristics({ ...base1, plenumVolumeRatio: 4.5 }, ctx1);
  assert.ok(largePlenum.cdEffective > smallPlenum.cdEffective);
});

test('E85 provides greater knock resistance than 98 RON gasoline at high CR', () => {
  const gasCtx = normalizeContext({ fuelId: 'gasoline', restrictorMm: 20.0, cylinders: 4 });
  const e85Ctx = normalizeContext({ fuelId: 'e85', restrictorMm: 19.0, cylinders: 4 });
  const highCrDesign = { ...getBaselineDesign(gasCtx), compressionRatio: 14.2 };

  const gasEval = evaluateEngine(highCrDesign, gasCtx);
  const e85Eval = evaluateEngine(highCrDesign, e85Ctx);

  assert.ok(e85Eval.metrics.maxKnockIndex < gasEval.metrics.maxKnockIndex);
});

test('MLP backward pass matches central finite differences for both weights and inputs', () => {
  const mlp = new MLP([4, 6, 3], ['silu', 'linear'], 123);
  const x = Float64Array.from([0.3, -0.7, 0.55, 0.12]);
  const dOut = Float64Array.from([0.8, -1.2, 0.4]);

  const cache = mlp.forward(x);
  mlp.zeroGrad();
  const dX = mlp.backward(dOut, cache, true);

  const eps = 1e-6;
  const evalScalar = (xin) => {
    const y = mlp.forward(xin).output;
    return y[0] * dOut[0] + y[1] * dOut[1] + y[2] * dOut[2];
  };

  // Input gradient check
  for (let i = 0; i < x.length; i++) {
    const xp = Float64Array.from(x);
    const xm = Float64Array.from(x);
    xp[i] += eps;
    xm[i] -= eps;
    const fd = (evalScalar(xp) - evalScalar(xm)) / (2 * eps);
    assert.ok(Math.abs(dX[i] - fd) < 1e-7, `Input grad mismatch at ${i}: ${dX[i]} vs ${fd}`);
  }

  // Weight gradient check (layer 0)
  for (let i = 0; i < mlp.weights[0].length; i++) {
    const orig = mlp.weights[0][i];
    mlp.weights[0][i] = orig + eps;
    const fp = evalScalar(x);
    mlp.weights[0][i] = orig - eps;
    const fm = evalScalar(x);
    mlp.weights[0][i] = orig;
    const fd = (fp - fm) / (2 * eps);
    assert.ok(Math.abs(mlp.dWeights[0][i] - fd) < 1e-7, `Weight grad mismatch at ${i}`);
  }
});

test('Neural optimizer improves verified feasible objective over baseline (4-cyl & 1-cyl)', () => {
  const res4 = runNeuralEngineOptimization(
    { fuelId: 'gasoline', cylinders: 4, restrictorMm: 20.0 },
    { initialSamples: 100, activeRounds: 3, surrogateEpochsInit: 50, surrogateEpochsRefine: 25, multiStarts: 6 }
  );
  assert.ok(res4.best.metrics.feasible);
  assert.ok(res4.best.metrics.objectiveScore > res4.baseline.metrics.objectiveScore);
  assert.ok(res4.modelStats.surrogateRmse < 0.05);

  const res1 = runNeuralEngineOptimization(
    { fuelId: 'gasoline', cylinders: 1, restrictorMm: 20.0 },
    { initialSamples: 100, activeRounds: 3, surrogateEpochsInit: 50, surrogateEpochsRefine: 25, multiStarts: 6 }
  );
  assert.ok(res1.best.metrics.feasible);
  assert.ok(res1.best.metrics.objectiveScore > res1.baseline.metrics.objectiveScore);
  // Single-cylinder neural optimizer should discover a larger plenum ratio than 4-cylinder
  assert.ok(res1.best.design.plenumVolumeRatio > res4.best.design.plenumVolumeRatio);
});
