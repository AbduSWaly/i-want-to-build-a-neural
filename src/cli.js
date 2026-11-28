/**
 * CLI runner for Formula Student Neural Engine Optimizer.
 * Usage: node src/cli.js [--fuel gasoline|e85] [--cyl 1|2|3|4] [--restrictor 20]
 */

import { FUELS, normalizeContext } from './physics/engineModel.js';
import { runNeuralEngineOptimization } from './nn/neuralOptimizer.js';

function parseArgs(argv) {
  const args = { fuelId: 'gasoline', cylinders: 4, restrictorMm: null };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--fuel' && argv[i + 1]) args.fuelId = argv[++i];
    else if (argv[i] === '--cyl' && argv[i + 1]) args.cylinders = Number(argv[++i]);
    else if (argv[i] === '--restrictor' && argv[i + 1]) args.restrictorMm = Number(argv[++i]);
  }
  const fuel = FUELS[args.fuelId] || FUELS.gasoline;
  if (args.restrictorMm == null) args.restrictorMm = fuel.defaultRestrictorMm;
  return normalizeContext(args);
}

const context = parseArgs(process.argv);
console.log(`Optimizing ${context.cylinders}-cyl ${context.fuelId.toUpperCase()} FSAE engine (${context.restrictorMm} mm restrictor)...`);

const result = runNeuralEngineOptimization(context, {
  onProgress: (entry) => {
    console.log(
      `  [Round ${entry.round}] samples=${entry.datasetSize} mse=${entry.surrogateMse.toFixed(5)} score=${entry.bestScore.toFixed(3)} power=${entry.peakPowerKw.toFixed(1)} kW`
    );
  },
});

const b = result.best;
console.log('\n--- Neural-Optimized Engine Summary ---');
console.log(`Peak Power:      ${b.metrics.peakPowerKw.toFixed(2)} kW (${b.metrics.peakPowerHp.toFixed(1)} HP) @ ${b.metrics.peakPowerRpm} RPM`);
console.log(`Powerband Score: ${b.metrics.powerbandScoreKw.toFixed(2)} kW (vs baseline ${result.baseline.metrics.powerbandScoreKw.toFixed(2)} kW)`);
console.log(`Peak Torque:     ${b.metrics.peakTorqueNm.toFixed(2)} N·m @ ${b.metrics.peakTorqueRpm} RPM`);
console.log(`Choked Air:      ${(b.restrictor.mDotChoked * 1000).toFixed(2)} g/s (Cd=${b.restrictor.cdEffective.toFixed(3)}, Cpr=${b.restrictor.cpr.toFixed(3)})`);
console.log(`Geometry:        ${b.geometry.displacementCc.toFixed(0)} cc, Bore=${b.geometry.boreMm.toFixed(1)} mm, Stroke=${b.geometry.strokeMm.toFixed(1)} mm, CR=${b.design.compressionRatio.toFixed(2)}:1`);
console.log(`Intake/Exhaust:  Plenum=${b.geometry.plenumVolumeLiters.toFixed(2)} L, Runner=${b.design.runnerLengthMm.toFixed(0)}x${b.design.runnerDiameterMm.toFixed(1)} mm, IVC=${b.design.ivcDegAbdc.toFixed(1)} deg, Exh=${b.design.exhaustLengthMm.toFixed(0)}x${b.design.exhaustDiameterMm.toFixed(1)} mm`);
console.log(`BSFC / Mass:     ${b.metrics.avgBsfcGPerKwh.toFixed(1)} g/kWh, Mass=${b.geometry.totalMassKg.toFixed(1)} kg, Feasible=${b.metrics.feasible}`);
console.log(`Neural Model:    ${result.modelStats.totalParams} params, Surrogate RMSE=${result.modelStats.surrogateRmse.toFixed(4)}, Time=${result.modelStats.elapsedMs} ms`);
