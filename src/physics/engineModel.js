/**
 * Formula Student 1D Restrictor-First Engine Physics Solver.
 *
 * Models the complete thermodynamic and gas-dynamic chain starting at the
 * mandatory intake restrictor:
 *   Ambient -> Venturi Restrictor (choked flow & diffuser pressure recovery)
 *   -> Plenum (pulsation damping & Helmholtz volume)
 *   -> Intake Runners (acoustic quarter-wave ram tuning & port Mach losses)
 *   -> Valvetrain & Cylinder (IVC effective CR, Otto/Wiebe combustion, knock, heat loss)
 *   -> Exhaust Primary (scavenging wave tuning & backpressure)
 *   -> Friction MEP (Chen-Flynn) -> Brake Torque, Power, BSFC, and Mass.
 */

export const GAS_R = 287.058; // J/(kg*K) dry air
export const GAMMA_AIR = 1.4;

export const FUELS = {
  gasoline: {
    id: 'gasoline',
    label: 'Gasoline (98 RON)',
    defaultRestrictorMm: 20.0,
    lhv: 44.0e6, // J/kg
    afrStoich: 14.7,
    ron: 98.0,
    hVap: 350.0e3, // J/kg
    cpMix: 1030.0, // J/(kg*K)
    gammaComb: 1.275,
    flameSpeedFactor: 1.0,
  },
  e85: {
    id: 'e85',
    label: 'E85 (105 RON)',
    defaultRestrictorMm: 19.0,
    lhv: 29.2e6, // J/kg
    afrStoich: 9.76,
    ron: 105.0,
    hVap: 840.0e3, // J/kg
    cpMix: 1120.0,
    gammaComb: 1.29,
    flameSpeedFactor: 1.12,
  },
};

export const INDUCTION_TYPES = {
  na: {
    id: 'na',
    label: 'Naturally Aspirated',
    addedMassKg: 0.0,
    intercoolerEffectiveness: 0.0,
    maxBoostBar: 0.0,
    parasiticFraction: 0.0,
    exhBackpressureMult: 1.0,
    reliabilityScore: 0.96,
    throttleLagMs: 25,
  },
  turbo: {
    id: 'turbo',
    label: 'Turbocharged (Upstream Restrictor)',
    addedMassKg: 7.2, // Turbo, manifold, wastegate, intercooler, piping, lines
    intercoolerEffectiveness: 0.72,
    maxBoostBar: 0.75, // 1.75 bar absolute manifold pressure
    parasiticFraction: 0.0,
    exhBackpressureMult: 2.1, // Exhaust backpressure from turbine restriction
    reliabilityScore: 0.82, // Higher heat rejection & thermal fatigue risk
    throttleLagMs: 140,
  },
  supercharger: {
    id: 'supercharger',
    label: 'Supercharged (Roots/Twin-Screw)',
    addedMassKg: 8.5, // Blower, drive pulley, belt, tensioner, manifold
    intercoolerEffectiveness: 0.65,
    maxBoostBar: 0.60, // 1.60 bar absolute manifold pressure
    parasiticFraction: 0.075, // Crank drive parasitic loss
    exhBackpressureMult: 1.05,
    reliabilityScore: 0.86,
    throttleLagMs: 30,
  },
};

export const CYLINDER_ARRANGEMENTS = {
  single: {
    id: 'single',
    label: '1-Cyl Thumper',
    cylinders: 1,
    firingIntervalDeg: 720,
    vibrationFatiguePenalty: 0.08,
    aeroPackagingScore: 0.95,
    pulseSeverity: 1.0,
    minPlenumRatio: 3.2,
    baseBlockMassKg: 16.5,
  },
  parallel_twin_270: {
    id: 'parallel_twin_270',
    label: '2-Cyl Parallel Twin (270°)',
    cylinders: 2,
    firingIntervalDeg: 270,
    vibrationFatiguePenalty: 0.03,
    aeroPackagingScore: 0.88,
    pulseSeverity: 0.52,
    minPlenumRatio: 2.2,
    baseBlockMassKg: 21.0,
  },
  v_twin_90: {
    id: 'v_twin_90',
    label: '2-Cyl 90° V-Twin',
    cylinders: 2,
    firingIntervalDeg: 270,
    vibrationFatiguePenalty: 0.015, // Inherent 100% primary balance
    aeroPackagingScore: 0.82, // Rear cylinder exhaust heat & length
    pulseSeverity: 0.54,
    minPlenumRatio: 2.3,
    baseBlockMassKg: 23.5,
  },
  inline_3: {
    id: 'inline_3',
    label: '3-Cyl Inline (240°)',
    cylinders: 3,
    firingIntervalDeg: 240,
    vibrationFatiguePenalty: 0.025,
    aeroPackagingScore: 0.80,
    pulseSeverity: 0.30,
    minPlenumRatio: 1.8,
    baseBlockMassKg: 25.5,
  },
  inline_4: {
    id: 'inline_4',
    label: '4-Cyl Inline (180°)',
    cylinders: 4,
    firingIntervalDeg: 180,
    vibrationFatiguePenalty: 0.02,
    aeroPackagingScore: 0.68, // Wide block limits aerodynamic diffuser tunnels
    pulseSeverity: 0.16,
    minPlenumRatio: 1.6,
    baseBlockMassKg: 30.5,
  },
};

/**
 * Design parameter specification (14 continuous variables starting from restrictor).
 * Every parameter has physically grounded engineering bounds.
 */
export const DESIGN_PARAMS = [
  { key: 'convergentAngleDeg', label: 'Restrictor Convergent Angle', unit: 'deg', min: 8.0, max: 26.0, group: 'Restrictor' },
  { key: 'diffuserAngleDeg', label: 'Restrictor Diffuser Half-Angle', unit: 'deg', min: 2.0, max: 8.0, group: 'Restrictor' },
  { key: 'throatLengthRatio', label: 'Restrictor Throat L/D', unit: 'L/D', min: 0.05, max: 0.80, group: 'Restrictor' },
  { key: 'displacementCc', label: 'Total Displacement', unit: 'cc', min: 250.0, max: 710.0, group: 'Cylinder' },
  { key: 'boreStrokeRatio', label: 'Bore / Stroke Ratio', unit: 'B/S', min: 0.90, max: 1.55, group: 'Cylinder' },
  { key: 'compressionRatio', label: 'Compression Ratio', unit: ':1', min: 9.5, max: 15.8, group: 'Cylinder' },
  { key: 'plenumVolumeRatio', label: 'Plenum / Displacement Ratio', unit: 'Vp/Vd', min: 1.0, max: 6.5, group: 'Intake' },
  { key: 'runnerLengthMm', label: 'Intake Runner Length', unit: 'mm', min: 120.0, max: 460.0, group: 'Intake' },
  { key: 'runnerDiameterMm', label: 'Intake Runner Diameter', unit: 'mm', min: 22.0, max: 54.0, group: 'Intake' },
  { key: 'ivcDegAbdc', label: 'Intake Valve Closing (ABDC)', unit: 'deg', min: 25.0, max: 75.0, group: 'Valvetrain' },
  { key: 'exhaustLengthMm', label: 'Exhaust Primary Length', unit: 'mm', min: 250.0, max: 850.0, group: 'Exhaust' },
  { key: 'exhaustDiameterMm', label: 'Exhaust Primary Diameter', unit: 'mm', min: 22.0, max: 48.0, group: 'Exhaust' },
  { key: 'equivalenceRatio', label: 'Fuel Equivalence Ratio (phi)', unit: 'phi', min: 0.92, max: 1.22, group: 'Combustion' },
  { key: 'redlineRpm', label: 'Target Redline RPM', unit: 'RPM', min: 7500.0, max: 14500.0, group: 'Operating' },
];

export const NUM_DESIGN_PARAMS = DESIGN_PARAMS.length;

export const DEFAULT_CONTEXT = {
  restrictorMm: 20.0,
  fuelId: 'gasoline',
  cylinders: 4,
  ambientPressurePa: 101325.0,
  ambientTempK: 298.15,
  weights: {
    powerband: 0.45,
    peakPower: 0.25,
    efficiency: 0.20,
    lightweight: 0.10,
  },
};

/**
 * Clamp a value into [min, max].
 */
export function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

/**
 * Map normalized design vector u in [0, 1]^14 to physical parameter dictionary.
 */
export function decodeDesignVector(u) {
  const out = {};
  for (let i = 0; i < DESIGN_PARAMS.length; i++) {
    const p = DESIGN_PARAMS[i];
    const ui = clamp(u[i], 0.0, 1.0);
    out[p.key] = p.min + ui * (p.max - p.min);
  }
  return out;
}

/**
 * Map physical parameter dictionary to normalized design vector u in [0, 1]^14.
 */
export function encodeDesignParams(params) {
  const u = new Float64Array(DESIGN_PARAMS.length);
  for (let i = 0; i < DESIGN_PARAMS.length; i++) {
    const p = DESIGN_PARAMS[i];
    u[i] = clamp((params[p.key] - p.min) / (p.max - p.min), 0.0, 1.0);
  }
  return u;
}

export function normalizeContext(context = {}) {
  const fuelId = context.fuelId || DEFAULT_CONTEXT.fuelId;
  const fuel = FUELS[fuelId] || FUELS.gasoline;
  const cylinders = context.cylinders ?? DEFAULT_CONTEXT.cylinders;
  const inductionId = context.inductionId || 'na';
  const induction = INDUCTION_TYPES[inductionId] || INDUCTION_TYPES.na;

  let arrangementId = context.arrangementId;
  if (!arrangementId) {
    if (cylinders === 1) arrangementId = 'single';
    else if (cylinders === 2) arrangementId = 'parallel_twin_270';
    else if (cylinders === 3) arrangementId = 'inline_3';
    else arrangementId = 'inline_4';
  }
  const arrangement = CYLINDER_ARRANGEMENTS[arrangementId] || CYLINDER_ARRANGEMENTS.inline_4;

  return {
    restrictorMm: context.restrictorMm ?? fuel.defaultRestrictorMm,
    fuelId: fuel.id,
    cylinders: arrangement.cylinders,
    inductionId: induction.id,
    induction,
    arrangementId: arrangement.id,
    arrangement,
    ambientPressurePa: context.ambientPressurePa ?? DEFAULT_CONTEXT.ambientPressurePa,
    ambientTempK: context.ambientTempK ?? DEFAULT_CONTEXT.ambientTempK,
    weights: {
      ...DEFAULT_CONTEXT.weights,
      ...(context.weights || {}),
    },
  };
}

/**
 * Baseline reference engine design for comparison (unoptimized FSAE 600cc-style setup).
 */
export function getBaselineDesign(context = DEFAULT_CONTEXT) {
  const ctx = normalizeContext(context);
  const cyl = ctx.cylinders;
  return {
    convergentAngleDeg: 18.0,
    diffuserAngleDeg: 5.5,
    throatLengthRatio: 0.40,
    displacementCc: cyl === 1 ? 450.0 : cyl === 2 ? 550.0 : 599.0,
    boreStrokeRatio: cyl === 1 ? 1.32 : 1.40,
    compressionRatio: ctx.fuelId === 'e85' ? 12.8 : 11.4,
    plenumVolumeRatio: 2.2,
    runnerLengthMm: 270.0,
    runnerDiameterMm: cyl === 1 ? 42.0 : 34.0,
    ivcDegAbdc: 48.0,
    exhaustLengthMm: 540.0,
    exhaustDiameterMm: cyl === 1 ? 38.0 : 32.0,
    equivalenceRatio: 1.08,
    redlineRpm: cyl === 1 ? 9500.0 : 12500.0,
  };
}

/**
 * Compute restrictor aerodynamic characteristics:
 * - discharge coefficient Cd
 * - diffuser pressure recovery effectiveness Cpr
 * - pulsation attenuation factor (multi-cylinder / plenum smoothing)
 * - theoretical & effective choked mass flow ceiling (kg/s)
 */
export function computeRestrictorCharacteristics(design, context = DEFAULT_CONTEXT) {
  const ctx = normalizeContext(context);
  const drM = ctx.restrictorMm * 1e-3;
  const areaThroat = 0.25 * Math.PI * drM * drM;

  // Convergent angle optimum ~14-16 deg: sharp angle causes vena contracta,
  // shallow angle increases boundary layer friction.
  const alphaC = design.convergentAngleDeg;
  const cdConvPenalty = 0.00028 * Math.pow(alphaC - 15.0, 2);

  // Throat length ratio L/D optimum ~0.18-0.28: long throat thickens boundary layer,
  // ultra-short throat increases curvature separation.
  const ld = design.throatLengthRatio;
  const cdThroatPenalty = 0.025 * Math.pow(ld - 0.22, 2) + (ld < 0.10 ? 0.015 * (0.10 - ld) / 0.10 : 0.0);

  // Diffuser half-angle optimum ~3.4-3.8 deg (7 deg included angle):
  // > 4.2 deg causes boundary layer stall & poor pressure recovery + throat backpressure instability;
  // < 2.8 deg increases wall friction & length.
  const alphaD = design.diffuserAngleDeg;
  const stallExcess = Math.max(0.0, alphaD - 3.7);
  const frictionExcess = Math.max(0.0, 3.2 - alphaD);
  const cpr = clamp(
    0.86 - 0.042 * stallExcess * stallExcess - 0.025 * frictionExcess * frictionExcess,
    0.35,
    0.88
  );

  // Severe diffuser separation creates unsteady vortex shedding right downstream of the throat
  const cdDiffuserStallPenalty = 0.0028 * stallExcess * stallExcess;
  const cdSteady = clamp(0.968 - cdConvPenalty - cdThroatPenalty - cdDiffuserStallPenalty, 0.76, 0.975);

  // Plenum pulsation attenuation: unsteady suction pulls throat to choke early
  // when plenum/cylinder volume ratio is small (especially 1-cyl engines).
  const cyl = ctx.cylinders;
  const vdM3 = design.displacementCc * 1e-6;
  const vCylM3 = vdM3 / cyl;
  const vPlenumM3 = design.plenumVolumeRatio * vdM3;
  const vpOverVcyl = vPlenumM3 / vCylM3; // equals plenumVolumeRatio * cyl

  // Firing overlap factor: uses arrangement pulseSeverity
  const pulseSeverity = ctx.arrangement ? ctx.arrangement.pulseSeverity : (cyl === 1 ? 1.0 : cyl === 2 ? 0.65 : cyl === 3 ? 0.32 : 0.18);
  const pulseLoss = pulseSeverity * 0.14 * Math.exp(-0.28 * vpOverVcyl);
  const cdEffective = clamp(cdSteady * (1.0 - pulseLoss), 0.72, 0.985);

  // Compressible isentropic choke constant
  const psiMax =
    Math.sqrt(GAMMA_AIR / GAS_R) *
    Math.pow(2.0 / (GAMMA_AIR + 1.0), (GAMMA_AIR + 1.0) / (2.0 * (GAMMA_AIR - 1.0)));

  const mDotIdeal = areaThroat * (ctx.ambientPressurePa / Math.sqrt(ctx.ambientTempK)) * psiMax;
  const mDotChoked = cdEffective * mDotIdeal;

  // Approximate Venturi exit diameter (to match plenum inlet) and diffuser length
  const exitDiamMm = Math.max(ctx.restrictorMm * 2.2, Math.min(60.0, design.runnerDiameterMm * 1.25));
  const radDiff = (alphaD * Math.PI) / 180.0;
  const diffuserLengthMm = (0.5 * (exitDiamMm - ctx.restrictorMm)) / Math.max(0.02, Math.tan(radDiff));

  return {
    throatAreaMm2: areaThroat * 1e6,
    cdSteady,
    cdEffective,
    cpr,
    pulseLoss,
    mDotIdeal,
    mDotChoked,
    diffuserLengthMm,
    exitDiamMm,
  };
}

/**
 * Isentropic compressible mass flow ratio f(M) / f(1) for throat Mach number M in [0, 1].
 */
function compressibleFlowRatio(M) {
  const m = clamp(M, 0.0, 1.0);
  const exponent = (GAMMA_AIR + 1.0) / (2.0 * (GAMMA_AIR - 1.0)); // 3.0 for air
  const denom = 1.0 + 0.5 * (GAMMA_AIR - 1.0) * m * m;
  const atSonic = 1.0 + 0.5 * (GAMMA_AIR - 1.0); // 1.2
  return m * Math.pow(atSonic / denom, exponent);
}

/**
 * Invert f(M)/f(1) = targetRatio in [0, 1] using monotone bisection to get throat Mach.
 */
function solveThroatMach(flowRatio) {
  if (flowRatio >= 0.9999) return 1.0;
  if (flowRatio <= 0.0001) return 0.0;
  let lo = 0.0;
  let hi = 1.0;
  for (let iter = 0; iter < 18; iter++) {
    const mid = 0.5 * (lo + hi);
    if (compressibleFlowRatio(mid) < flowRatio) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

/**
 * Evaluate full engine geometry, RPM sweep (3,000 .. redline), and scalar KPIs.
 *
 * @param {object} design - Physical design parameters
 * @param {object} context - Restrictor rule, fuel, cylinder count, ambient, weights
 * @param {object} [options] - Optional settings (e.g. rpmPoints)
 */
export function evaluateEngine(design, context = DEFAULT_CONTEXT, options = {}) {
  const ctx = normalizeContext(context);
  const fuel = FUELS[ctx.fuelId];
  const cyl = ctx.cylinders;
  const p0 = ctx.ambientPressurePa;
  const t0 = ctx.ambientTempK;

  // 1. Restrictor first!
  const restrictor = computeRestrictorCharacteristics(design, ctx);

  // 2. Cylinder geometry from displacement & bore/stroke
  const vdM3 = design.displacementCc * 1e-6;
  const vCylM3 = vdM3 / cyl;
  // V_cyl = (pi/4) * B^2 * S = (pi/4) * B^3 / (B/S)
  const bs = design.boreStrokeRatio;
  const boreM = Math.cbrt((4.0 * vCylM3 * bs) / Math.PI);
  const strokeM = boreM / bs;
  const boreMm = boreM * 1e3;
  const strokeMm = strokeM * 1e3;

  // Intake & exhaust valve sizing constrained by bore
  // Typical 4-valve pent-roof geometry: 2 intake valves of ~0.37*B, max lift ~0.30*Dv
  const intakeValveDiamM = 0.37 * boreM;
  const maxValveLiftM = 0.31 * intakeValveDiamM;
  const intakeValveCurtainM2 = 2.0 * Math.PI * intakeValveDiamM * maxValveLiftM;

  // 3. Intake & Exhaust acoustic tuning frequencies
  const plenumVolM3 = design.plenumVolumeRatio * vdM3;
  const runnerLenM = design.runnerLengthMm * 1e-3;
  const runnerDiamM = design.runnerDiameterMm * 1e-3;
  const runnerAreaM2 = 0.25 * Math.PI * runnerDiamM * runnerDiamM;

  // Evaporative cooling lowers intake port/charge temperature
  const phi = design.equivalenceRatio;
  const fuelAirRatio = phi / fuel.afrStoich;
  const evapCoolingK = clamp((fuelAirRatio * fuel.hVap) / fuel.cpMix, 0.0, 42.0);
  const tChargeBaseK = t0 + 12.0 - 0.65 * evapCoolingK; // mild manifold heat soak minus evap cooling
  const speedOfSoundIn = Math.sqrt(GAMMA_AIR * GAS_R * tChargeBaseK);

  // Effective acoustic runner length includes end correction
  const lEffIn = runnerLenM + 0.35 * runnerDiamM + 0.045;
  const ivcRad = (design.ivcDegAbdc * Math.PI) / 180.0;
  const intakeDurationDeg = 185.0 + design.ivcDegAbdc;

  // Primary quarter-wave ram tuning RPM (2nd/3rd reflection aligned with intake open time)
  const rpmTunePrimary =
    ((intakeDurationDeg / 360.0) * 60.0 * speedOfSoundIn) / (4.0 * lEffIn);
  const rpmTuneHarmonic = rpmTunePrimary * 0.56;

  // Exhaust primary tuning (hot exhaust gas speed of sound ~ 580 m/s)
  const speedOfSoundExh = 575.0;
  const exhLenM = design.exhaustLengthMm * 1e-3;
  const exhDiamM = design.exhaustDiameterMm * 1e-3;
  const exhAreaM2 = 0.25 * Math.PI * exhDiamM * exhDiamM;
  const rpmExhTune = ((220.0 / 360.0) * 60.0 * speedOfSoundExh) / (4.0 * (exhLenM + 0.08));

  // Effective compression ratio due to IVC (Miller/Atkinson late-closing effect)
  const rc = design.compressionRatio;
  const rcEff = 1.0 + (rc - 1.0) * 0.5 * (1.0 + Math.cos(ivcRad));

  // Transient throttle response penalty if plenum is excessively large
  const plenumFillDelayScore = Math.max(0.0, (design.plenumVolumeRatio - 4.0) * 0.04);

  // RPM sweep
  const rpmStart = 3000.0;
  const rpmEnd = design.redlineRpm;
  const numSteps = options.rpmPoints || 25;
  const sweep = [];

  let peakPowerKw = 0.0;
  let peakPowerRpm = rpmStart;
  let peakTorqueNm = 0.0;
  let peakTorqueRpm = rpmStart;
  let powerSum = 0.0;
  let torqueSum = 0.0;
  let bsfcWeightSum = 0.0;
  let bsfcValSum = 0.0;
  let maxKnockIndex = 0.0;
  let maxRunnerMach = 0.0;
  let maxChokeFraction = 0.0;
  let minPlenumRatio = 1.0;

  for (let k = 0; k < numSteps; k++) {
    const frac = k / (numSteps - 1);
    const rpm = rpmStart + frac * (rpmEnd - rpmStart);
    const meanPistonSpeed = (2.0 * strokeM * rpm) / 60.0;

    // --- Volumetric efficiency (unrestricted acoustic & port breathing) ---
    // Acoustic intake ram boost (Gaussian peaks around primary & harmonic tune RPMs)
    const sigmaP = 0.24 * rpmTunePrimary;
    const ramPrimary = 0.20 * Math.exp(-0.5 * Math.pow((rpm - rpmTunePrimary) / sigmaP, 2));
    const sigmaH = 0.26 * rpmTuneHarmonic;
    const ramHarmonic = 0.11 * Math.exp(-0.5 * Math.pow((rpm - rpmTuneHarmonic) / sigmaH, 2));

    // Exhaust scavenging boost
    const sigmaE = 0.30 * rpmExhTune;
    const exhScavenge = 0.08 * Math.exp(-0.5 * Math.pow((rpm - rpmExhTune) / sigmaE, 2));

    // Early/late IVC pumping impact across RPM
    // Early IVC helps low RPM trapping; excessively late IVC (>55 deg) loses low/mid-range charge via backflow
    const rpmNorm = rpm / 10000.0;
    const ivcShift = (design.ivcDegAbdc - 45.0) / 30.0; // -0.67 .. +1.0
    const lateBackflow = Math.max(0.0, design.ivcDegAbdc - 52.0) * 0.0042 * Math.max(0.0, 1.0 - rpmNorm * 0.85);
    const ivcEffect = ivcShift * 0.09 * (rpmNorm - 0.72) - lateBackflow;

    // Runner & valve Mach flow-restriction loss (peak instantaneous intake velocity ~ 1.85 * meanPistonSpeed)
    const areaRatioRunner = (0.25 * Math.PI * boreM * boreM) / runnerAreaM2;
    const machRunner = (1.85 * meanPistonSpeed * areaRatioRunner) / speedOfSoundIn;
    const areaRatioValve = (0.25 * Math.PI * boreM * boreM) / (intakeValveCurtainM2 * 0.62);
    const machValve = (1.85 * meanPistonSpeed * areaRatioValve) / speedOfSoundIn;

    const runnerChokeLoss = 0.36 * Math.pow(Math.max(0.0, machRunner - 0.48), 2);
    const valveChokeLoss = 0.28 * Math.pow(Math.max(0.0, machValve - 0.56), 2);
    // Oversized runners have sluggish gas velocity -> weak tumble/swirl & ram wave energy
    const lowVelPenalty = 0.55 * Math.pow(Math.max(0.0, 0.16 - machRunner), 2);

    // Friction along long narrow intake runner
    const runnerFrictionLoss = 0.005 * (runnerLenM / runnerDiamM) * Math.pow(machRunner, 1.5);

    const veUnrestricted = clamp(
      0.86 + ramPrimary + ramHarmonic + exhScavenge + ivcEffect - runnerChokeLoss - valveChokeLoss - runnerFrictionLoss - lowVelPenalty,
      0.45,
      1.22
    );

    // --- Forced Induction Boost & Manifold State ---
    let prBoost = 1.0;
    let tManifoldK = tChargeBaseK;
    let parasiticPowerKw = 0.0;
    const exhBackpressureMult = ctx.induction ? ctx.induction.exhBackpressureMult : 1.0;

    if (ctx.induction && ctx.induction.id === 'turbo') {
      const spool = clamp((rpm - 3200.0) / 2200.0, 0.0, 1.0);
      prBoost = 1.0 + ctx.induction.maxBoostBar * spool;
      const tCompOut = tChargeBaseK * (1.0 + (Math.pow(prBoost, (GAMMA_AIR - 1.0) / GAMMA_AIR) - 1.0) / 0.72);
      tManifoldK = tCompOut - ctx.induction.intercoolerEffectiveness * (tCompOut - t0);
    } else if (ctx.induction && ctx.induction.id === 'supercharger') {
      const blowerEff = clamp((rpm - 2500.0) / 3000.0, 0.65, 1.0);
      prBoost = 1.0 + ctx.induction.maxBoostBar * blowerEff;
      const tBlowerOut = tChargeBaseK * (1.0 + (Math.pow(prBoost, (GAMMA_AIR - 1.0) / GAMMA_AIR) - 1.0) / 0.65);
      tManifoldK = tBlowerOut - ctx.induction.intercoolerEffectiveness * (tBlowerOut - t0);
    }

    // --- Coupled Restrictor <-> Engine Mass Flow Balance ---
    const rhoPlenumBase = (p0 * prBoost) / (GAS_R * tManifoldK);
    const mDotDemandFree = veUnrestricted * rhoPlenumBase * vdM3 * (rpm / 120.0);

    // Fixed-point coupling with Venturi diffuser pressure recovery:
    // As mass flow approaches mDotChoked, throat Mach -> 1 and diffuser recovery degrades.
    const ratioRaw = mDotDemandFree / restrictor.mDotChoked;
    let mDotAir;
    let pPlenum;
    let machThroat;

    if (ratioRaw <= 0.995) {
      // Sub-choked regime: solve pPlenum/p0 iteratively
      let rp = 0.98;
      for (let it = 0; it < 6; it++) {
        mDotAir = mDotDemandFree * rp;
        const flowFrac = clamp(mDotAir / restrictor.mDotChoked, 0.0, 0.9999);
        machThroat = solveThroatMach(flowFrac);
        // Dynamic pressure head at throat (as fraction of p0)
        const pStaticOverP0 = Math.pow(1.0 + 0.5 * (GAMMA_AIR - 1.0) * machThroat * machThroat, -GAMMA_AIR / (GAMMA_AIR - 1.0));
        const qDynamicRatio = 1.0 - pStaticOverP0;
        // Total pressure drop across Venturi = unrecovered dynamic head
        const rpNext = clamp(1.0 - (1.0 - restrictor.cpr) * qDynamicRatio, 0.25, 1.0);
        rp = 0.5 * rp + 0.5 * rpNext;
      }
      mDotAir = Math.min(restrictor.mDotChoked, mDotDemandFree * rp);
      machThroat = solveThroatMach(mDotAir / restrictor.mDotChoked);
      pPlenum = p0 * rp;
    } else {
      // Choked regime: mass flow locked at mDotChoked; normal shock / drop lowers pPlenum
      mDotAir = restrictor.mDotChoked;
      machThroat = 1.0;
      const pStaticSonicOverP0 = Math.pow(2.0 / (GAMMA_AIR + 1.0), GAMMA_AIR / (GAMMA_AIR - 1.0)); // 0.5283
      const rpMaxDiffuser = 1.0 - (1.0 - restrictor.cpr) * (1.0 - pStaticSonicOverP0);
      const rpRequired = 1.0 / ratioRaw;
      pPlenum = p0 * Math.min(rpMaxDiffuser, rpRequired);
    }

    const chokeFraction = mDotAir / restrictor.mDotChoked;
    const pPlenumRatio = pPlenum / p0;

    // --- Combustion & Indicated Work ---
    const mDotFuel = mDotAir * fuelAirRatio;
    // Combustion efficiency drops off when rich (phi > 1) or overly lean (phi < 0.97)
    let etaComb;
    if (phi <= 1.0) {
      etaComb = 0.975 - 0.18 * Math.pow(1.0 - phi, 2);
    } else {
      // Rich mixture leaves unburned CO/H2 (only utilizes air up to stoch)
      etaComb = clamp(0.975 / Math.pow(phi, 0.88), 0.70, 0.975);
    }

    // Ideal Otto thermal efficiency with finite burn & wall heat loss
    const etaOtto = 1.0 - Math.pow(rc, -(fuel.gammaComb - 1.0));
    // Wall heat loss decreases at higher RPM, increases with high CR (tight quench S/V ratio)
    const surfaceToVolPenalty = 0.045 * (0.075 / boreM) + 0.014 * Math.max(0.0, rc - 11.8);
    const rpmHeatLossFactor = 0.145 * Math.pow(6000.0 / rpm, 0.28) + surfaceToVolPenalty;
    const burnDurationPenalty = 0.03 + 0.025 * Math.pow(boreM / 0.085, 1.2) / fuel.flameSpeedFactor;
    const etaIndicated = etaOtto * (1.0 - clamp(rpmHeatLossFactor + burnDurationPenalty, 0.10, 0.42));

    // Pumping work (intake vacuum loss + exhaust backpressure)
    const pExhaustBack = p0 + 18000.0 * Math.pow((mDotAir * (1.0 + fuelAirRatio)) / 0.070, 2) * Math.pow(0.032 / exhDiamM, 4) * exhBackpressureMult;
    const pmepBar = (pExhaustBack - pPlenum) / 1e5; // positive means pumping loss

    // Indicated power & IMEP
    const qDotChemicalW = mDotFuel * fuel.lhv * etaComb;
    const indicatedPowerW = qDotChemicalW * etaIndicated;
    const imepGrossBar = (indicatedPowerW * 120.0) / (vdM3 * rpm * 1e5);
    const imepNetBar = imepGrossBar - pmepBar;

    // --- Friction MEP (Chen-Flynn style) ---
    const pPeakBar = clamp(imepGrossBar * 4.8 * (rc / 11.0), 20.0, 125.0);
    // Multi-cylinder has slightly higher ring/bearing count baseline friction
    const cylFrictionBase = 0.34 + 0.045 * cyl;
    const fmepBar =
      cylFrictionBase +
      0.0048 * pPeakBar +
      0.068 * meanPistonSpeed +
      0.0014 * meanPistonSpeed * meanPistonSpeed;

    const bmepBar = imepNetBar - fmepBar;
    if (ctx.induction && ctx.induction.id === 'supercharger') {
      parasiticPowerKw = (ctx.induction.parasiticFraction * indicatedPowerW) / 1000.0;
    }
    const rawBrakePowerKw = (bmepBar * 1e5 * vdM3 * rpm * 2.0 * Math.PI) / (4.0 * Math.PI * 60000.0);
    const brakePowerKw = Math.max(0.0, rawBrakePowerKw - parasiticPowerKw);
    const brakeTorqueNm = rpm > 0 ? (brakePowerKw * 60000.0) / (rpm * 2.0 * Math.PI) : 0.0;

    // BSFC in g/kWh
    const bsfcGPerKwh = brakePowerKw > 0.5 ? (mDotFuel * 3.6e6) / brakePowerKw : 999.0;

    // --- Knock Index (auto-ignition risk at this RPM) ---
    // Increases with effective compression temperature, bore flame path, intake pressure,
    // low RPM residence time; decreases with RON, charge cooling, and slight enrichment.
    const tEndComp = tManifoldK * Math.pow(rcEff, 0.33);
    const octaneMargin = (fuel.ron - 95.0) * 14.0; // E85 gives +140 K margin vs 95 RON
    const richKnockCool = Math.max(0.0, phi - 1.0) * 110.0;
    const rpmKnockRelief = 26.0 * Math.log(rpm / 3500.0);
    const boreKnockPenalty = 160.0 * (boreM - 0.065);
    const pressureKnockPenalty = 45.0 * (pPlenumRatio - 0.85);
    const knockTempThreshold = 685.0 + octaneMargin + richKnockCool + rpmKnockRelief - boreKnockPenalty - pressureKnockPenalty;
    const knockIndex = tEndComp / knockTempThreshold;

    if (brakePowerKw > peakPowerKw) {
      peakPowerKw = brakePowerKw;
      peakPowerRpm = rpm;
    }
    if (brakeTorqueNm > peakTorqueNm) {
      peakTorqueNm = brakeTorqueNm;
      peakTorqueRpm = rpm;
    }

    powerSum += Math.max(0.0, brakePowerKw);
    torqueSum += Math.max(0.0, brakeTorqueNm);
    if (brakePowerKw > 5.0) {
      bsfcWeightSum += brakePowerKw;
      bsfcValSum += brakePowerKw * bsfcGPerKwh;
    }

    maxKnockIndex = Math.max(maxKnockIndex, knockIndex);
    maxRunnerMach = Math.max(maxRunnerMach, machRunner);
    maxChokeFraction = Math.max(maxChokeFraction, chokeFraction);
    minPlenumRatio = Math.min(minPlenumRatio, pPlenumRatio);

    sweep.push({
      rpm: Math.round(rpm),
      torqueNm: brakeTorqueNm,
      powerKw: brakePowerKw,
      powerHp: brakePowerKw * 1.34102,
      mDotAirGs: mDotAir * 1000.0,
      chokeFraction,
      machThroat,
      pPlenumBar: pPlenum / 1e5,
      pPlenumRatio,
      veEffective: veUnrestricted * pPlenumRatio,
      veUnrestricted,
      bmepBar,
      fmepBar,
      bsfcGPerKwh,
      knockIndex,
      machRunner,
      meanPistonSpeed,
    });
  }

  const meanPowerKw = powerSum / numSteps;
  const meanTorqueNm = torqueSum / numSteps;
  // Geared Formula Student Powerband Score: weights the track shift window [0.58*redline, redline]
  // heavily alongside low-end launch/corner-exit response [3000, 0.58*redline]
  const shiftFloorRpm = 0.58 * rpmEnd;
  let upperPowSum = 0.0;
  let upperCount = 0;
  let lowerPowSum = 0.0;
  let lowerCount = 0;
  for (const pt of sweep) {
    if (pt.rpm >= shiftFloorRpm) {
      upperPowSum += Math.max(0.0, pt.powerKw);
      upperCount++;
    } else {
      lowerPowSum += Math.max(0.0, pt.powerKw);
      lowerCount++;
    }
  }
  const upperMeanPow = upperCount > 0 ? upperPowSum / upperCount : meanPowerKw;
  const lowerMeanPow = lowerCount > 0 ? lowerPowSum / lowerCount : meanPowerKw;
  const powerbandScoreKw = 0.72 * upperMeanPow + 0.28 * lowerMeanPow;
  const avgBsfcGPerKwh = bsfcWeightSum > 0 ? bsfcValSum / bsfcWeightSum : 600.0;

  // Estimated 22 km Endurance fuel mass (average ~22 kW wheel-equivalent load over ~24 min)
  const enduranceAvgPowerKw = Math.min(24.0, 0.42 * peakPowerKw);
  const enduranceHours = 0.40;
  const enduranceFuelKg = (avgBsfcGPerKwh * enduranceAvgPowerKw * enduranceHours) / 1000.0;

  // Engine mass estimate (kg)
  const baseBlock = ctx.arrangement ? ctx.arrangement.baseBlockMassKg : (11.5 + 4.8 * cyl);
  const blockMassKg = baseBlock + 0.020 * design.displacementCc;
  const intakeMassKg = 0.45 + 0.42 * design.plenumVolumeRatio * (design.displacementCc / 600.0) + 0.0022 * cyl * design.runnerLengthMm;
  const exhaustMassKg = 0.8 + 0.0035 * cyl * design.exhaustLengthMm * (design.exhaustDiameterMm / 34.0);
  const addedInductionMass = ctx.induction ? ctx.induction.addedMassKg : 0.0;
  const totalMassKg = blockMassKg + intakeMassKg + exhaustMassKg + addedInductionMass;

  const maxPistonSpeedMs = (2.0 * strokeM * rpmEnd) / 60.0;

  // --- Physical Constraint Penalties (0 = feasible, >0 = violated) ---
  const pistonSpeedViolation = Math.max(0.0, maxPistonSpeedMs - 24.5) / 4.0;
  const knockViolation = Math.max(0.0, maxKnockIndex - 1.0) / 0.08;
  const machViolation = Math.max(0.0, maxRunnerMach - 0.62) / 0.10;
  const boreMinViolation = Math.max(0.0, 48.0 - boreMm) / 10.0;
  const boreMaxViolation = Math.max(0.0, boreMm - 104.0) / 15.0;
  const hardViolationLinear = pistonSpeedViolation + knockViolation + machViolation + boreMinViolation + boreMaxViolation;
  const reliabilityPenalty = (ctx.induction ? (1.0 - ctx.induction.reliabilityScore) : 0.0) * 0.40
    + (ctx.arrangement ? ctx.arrangement.vibrationFatiguePenalty : (cyl === 1 ? 0.08 : 0.02));
  const totalPenalty =
    pistonSpeedViolation * pistonSpeedViolation +
    knockViolation * knockViolation +
    machViolation * machViolation +
    boreMinViolation * boreMinViolation +
    boreMaxViolation * boreMaxViolation +
    0.20 * hardViolationLinear +
    plenumFillDelayScore +
    reliabilityPenalty;

  // Multi-objective Formula Student scalar score (higher is better)
  const w = ctx.weights;
  const normPowerband = powerbandScoreKw / 55.0;
  const normPeakPower = peakPowerKw / 65.0;
  const normEff = 320.0 / Math.max(200.0, avgBsfcGPerKwh);
  const normMass = 36.0 / Math.max(18.0, totalMassKg);

  const rawObjective =
    w.powerband * normPowerband +
    w.peakPower * normPeakPower +
    w.efficiency * normEff +
    w.lightweight * normMass;

  const objectiveScore = rawObjective - 1.25 * totalPenalty;

  return {
    design: { ...design },
    geometry: {
      cylinders: cyl,
      arrangement: ctx.arrangement ? ctx.arrangement.label : `${cyl}-Cylinder`,
      induction: ctx.induction ? ctx.induction.label : 'Naturally Aspirated',
      boreMm,
      strokeMm,
      displacementCc: design.displacementCc,
      intakeValveDiamMm: intakeValveDiamM * 1e3,
      plenumVolumeLiters: plenumVolM3 * 1e3,
      rpmTunePrimary: Math.round(rpmTunePrimary),
      rpmTuneHarmonic: Math.round(rpmTuneHarmonic),
      rpmExhTune: Math.round(rpmExhTune),
      effectiveCR: rcEff,
      totalMassKg,
      reliabilityScore: clamp(1.0 - reliabilityPenalty, 0.50, 0.99),
    },
    restrictor,
    metrics: {
      peakPowerKw,
      peakPowerHp: peakPowerKw * 1.34102,
      peakPowerRpm: Math.round(peakPowerRpm),
      peakTorqueNm,
      peakTorqueRpm: Math.round(peakTorqueRpm),
      meanPowerKw,
      meanTorqueNm,
      powerbandScoreKw,
      avgBsfcGPerKwh,
      enduranceFuelKg,
      maxKnockIndex,
      maxRunnerMach,
      maxPistonSpeedMs,
      maxChokeFraction,
      minPlenumRatio,
      totalPenalty,
      feasible: pistonSpeedViolation === 0 && knockViolation === 0 && machViolation === 0 && boreMinViolation === 0 && boreMaxViolation === 0,
      objectiveScore,
    },
    sweep,
  };
}
