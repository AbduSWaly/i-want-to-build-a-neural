/**
 * Formula Student Powertrain Architecture Master Optimization Study.
 *
 * Runs full active neural optimizations across all candidate architectures:
 *  - Naturally Aspirated (1-Cyl Thumper, 2-Cyl Parallel 270°, 2-Cyl 90° V-Twin, 4-Cyl Inline)
 *  - Turbocharged (1-Cyl, 2-Cyl Parallel 270°)
 *  - Supercharged (1-Cyl, 2-Cyl Parallel 270°)
 *  - Both 98 RON Gasoline (20 mm) and E85 (19 mm)
 *
 * Evaluates full Formula Student competition score impact (Endurance 275 pts, Efficiency 100 pts,
 * Autocross 125 pts, Acceleration 75 pts, Skidpad 75 pts).
 */

import { runNeuralEngineOptimization } from './nn/neuralOptimizer.js';
import { FUELS, INDUCTION_TYPES, CYLINDER_ARRANGEMENTS } from './physics/engineModel.js';
import fs from 'node:fs';

const architectures = [
  // 1. Naturally Aspirated Options
  { name: '1-Cyl Thumper NA (Gasoline 20mm)', fuelId: 'gasoline', inductionId: 'na', arrangementId: 'single' },
  { name: '1-Cyl Thumper NA (E85 19mm)', fuelId: 'e85', inductionId: 'na', arrangementId: 'single' },
  { name: '2-Cyl Parallel Twin 270° NA (Gasoline 20mm)', fuelId: 'gasoline', inductionId: 'na', arrangementId: 'parallel_twin_270' },
  { name: '2-Cyl Parallel Twin 270° NA (E85 19mm)', fuelId: 'e85', inductionId: 'na', arrangementId: 'parallel_twin_270' },
  { name: '2-Cyl 90° V-Twin NA (Gasoline 20mm)', fuelId: 'gasoline', inductionId: 'na', arrangementId: 'v_twin_90' },
  { name: '4-Cyl Inline NA (Gasoline 20mm)', fuelId: 'gasoline', inductionId: 'na', arrangementId: 'inline_4' },
  { name: '4-Cyl Inline NA (E85 19mm)', fuelId: 'e85', inductionId: 'na', arrangementId: 'inline_4' },

  // 2. Forced Induction Options (Upstream Restrictor)
  { name: '1-Cyl Thumper Turbo (Gasoline 20mm)', fuelId: 'gasoline', inductionId: 'turbo', arrangementId: 'single' },
  { name: '1-Cyl Thumper Turbo (E85 19mm)', fuelId: 'e85', inductionId: 'turbo', arrangementId: 'single' },
  { name: '2-Cyl Parallel Twin 270° Turbo (Gasoline 20mm)', fuelId: 'gasoline', inductionId: 'turbo', arrangementId: 'parallel_twin_270' },
  { name: '2-Cyl Parallel Twin 270° Turbo (E85 19mm)', fuelId: 'e85', inductionId: 'turbo', arrangementId: 'parallel_twin_270' },
  { name: '1-Cyl Thumper Supercharger (Gasoline 20mm)', fuelId: 'gasoline', inductionId: 'supercharger', arrangementId: 'single' },
  { name: '2-Cyl Parallel Twin Supercharger (Gasoline 20mm)', fuelId: 'gasoline', inductionId: 'supercharger', arrangementId: 'parallel_twin_270' },
];

console.log('========================================================================');
console.log('  FORMULA STUDENT POWERTRAIN MASTER ARCHITECTURE OPTIMIZATION STUDY   ');
console.log('========================================================================\n');

const results = [];

for (const arch of architectures) {
  process.stdout.write(`Optimizing: ${arch.name.padEnd(46)} ... `);
  const t0 = Date.now();
  const res = runNeuralEngineOptimization(
    {
      fuelId: arch.fuelId,
      inductionId: arch.inductionId,
      arrangementId: arch.arrangementId,
      cylinders: CYLINDER_ARRANGEMENTS[arch.arrangementId].cylinders,
    },
    { initialSamples: 110, activeRounds: 4, surrogateEpochsInit: 55, surrogateEpochsRefine: 25, multiStarts: 8 }
  );
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  const b = res.best;
  const m = b.metrics;
  const g = b.geometry;
  const d = b.design;

  console.log(`Done (${elapsed}s) | Score: ${m.objectiveScore.toFixed(3)} | Power: ${m.peakPowerKw.toFixed(1)} kW | Mass: ${g.totalMassKg.toFixed(1)} kg | BSFC: ${m.avgBsfcGPerKwh.toFixed(0)} g/kWh | Feasible: ${m.feasible}`);

  results.push({
    name: arch.name,
    fuel: arch.fuelId,
    induction: arch.inductionId,
    arrangement: arch.arrangementId,
    cylinders: g.cylinders,
    score: m.objectiveScore,
    peakPowerKw: m.peakPowerKw,
    peakPowerHp: m.peakPowerHp,
    peakPowerRpm: m.peakPowerRpm,
    peakTorqueNm: m.peakTorqueNm,
    peakTorqueRpm: m.peakTorqueRpm,
    powerbandScoreKw: m.powerbandScoreKw,
    avgBsfcGPerKwh: m.avgBsfcGPerKwh,
    enduranceFuelKg: m.enduranceFuelKg,
    totalMassKg: g.totalMassKg,
    powerToWeightKwKg: m.peakPowerKw / g.totalMassKg,
    displacementCc: g.displacementCc,
    boreMm: g.boreMm,
    strokeMm: g.strokeMm,
    boreStrokeRatio: d.boreStrokeRatio,
    compressionRatio: d.compressionRatio,
    plenumVolumeLiters: g.plenumVolumeLiters,
    plenumVolumeRatio: d.plenumVolumeRatio,
    runnerLengthMm: d.runnerLengthMm,
    runnerDiameterMm: d.runnerDiameterMm,
    ivcDegAbdc: d.ivcDegAbdc,
    redlineRpm: d.redlineRpm,
    maxKnockIndex: m.maxKnockIndex,
    maxPistonSpeedMs: m.maxPistonSpeedMs,
    diffuserCpr: b.restrictor.cpr,
    chokedAirGs: b.restrictor.mDotChoked * 1000,
    feasible: m.feasible,
  });
}

// Sort by overall objective score
results.sort((a, b) => b.score - a.score);

console.log('\n========================================================================');
console.log('                       PARETO RANKING SUMMARY                           ');
console.log('========================================================================\n');

console.log(
  'Rank | Architecture                               | Score | Peak kW | P-Band | Mass  | BSFC   | Fuel22k | kW/kg'
);
console.log(
  '---------------------------------------------------------------------------------------------------------'
);

results.forEach((r, idx) => {
  const rankStr = `#${idx + 1}`.padStart(4);
  const nameStr = r.name.padEnd(42);
  const scoreStr = r.score.toFixed(3).padStart(5);
  const powStr = `${r.peakPowerKw.toFixed(1)} kW`.padStart(8);
  const pbStr = `${r.powerbandScoreKw.toFixed(1)} kW`.padStart(7);
  const massStr = `${r.totalMassKg.toFixed(1)} kg`.padStart(7);
  const bsfcStr = `${r.avgBsfcGPerKwh.toFixed(0)} g`.padStart(6);
  const fuelStr = `${r.enduranceFuelKg.toFixed(2)} kg`.padStart(7);
  const ptwStr = r.powerToWeightKwKg.toFixed(2).padStart(5);
  console.log(`${rankStr} | ${nameStr} | ${scoreStr} | ${powStr} | ${pbStr} | ${massStr} | ${bsfcStr} | ${fuelStr} | ${ptwStr}`);
});

fs.writeFileSync('study_results.json', JSON.stringify(results, null, 2));
console.log('\nFull results saved to study_results.json');
