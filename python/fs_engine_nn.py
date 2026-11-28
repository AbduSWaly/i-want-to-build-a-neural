"""Pure-Python Formula Student Restrictor-First Neural Engine Optimizer.

Zero external dependencies (Python 3.11+ standard library only).
Provides:
  - 1D compressible Venturi restrictor + Helmholtz/acoustic intake + Otto cycle solver
  - Differentiable MLP Surrogate S_phi(u) with exact input & weight gradients + Adam
  - Active neural surrogate gradient-ascent optimizer starting from the restrictor rule.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

GAS_R = 287.058
GAMMA_AIR = 1.4

FUELS = {
    "gasoline": {
        "id": "gasoline",
        "default_restrictor_mm": 20.0,
        "lhv": 44.0e6,
        "afr_stoich": 14.7,
        "ron": 98.0,
        "h_vap": 350.0e3,
        "cp_mix": 1030.0,
        "gamma_comb": 1.275,
        "flame_speed_factor": 1.0,
    },
    "e85": {
        "id": "e85",
        "default_restrictor_mm": 19.0,
        "lhv": 29.2e6,
        "afr_stoich": 9.76,
        "ron": 105.0,
        "h_vap": 840.0e3,
        "cp_mix": 1120.0,
        "gamma_comb": 1.29,
        "flame_speed_factor": 1.12,
    },
}

DESIGN_PARAMS = [
    ("convergent_angle_deg", 8.0, 26.0),
    ("diffuser_angle_deg", 2.0, 8.0),
    ("throat_length_ratio", 0.05, 0.80),
    ("displacement_cc", 250.0, 710.0),
    ("bore_stroke_ratio", 0.90, 1.55),
    ("compression_ratio", 9.5, 15.8),
    ("plenum_volume_ratio", 1.0, 6.5),
    ("runner_length_mm", 120.0, 460.0),
    ("runner_diameter_mm", 22.0, 54.0),
    ("ivc_deg_abdc", 25.0, 75.0),
    ("exhaust_length_mm", 250.0, 850.0),
    ("exhaust_diameter_mm", 22.0, 48.0),
    ("equivalence_ratio", 0.92, 1.22),
    ("redline_rpm", 7500.0, 14500.0),
]

NUM_PARAMS = len(DESIGN_PARAMS)


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(u: float) -> float:
    c = clamp(u, 1e-4, 1.0 - 1e-4)
    return math.log(c / (1.0 - c))


def decode_design(u: List[float]) -> Dict[str, float]:
    return {
        name: lo + clamp(u[i], 0.0, 1.0) * (hi - lo)
        for i, (name, lo, hi) in enumerate(DESIGN_PARAMS)
    }


def encode_design(design: Dict[str, float]) -> List[float]:
    return [
        clamp((design[name] - lo) / (hi - lo), 0.0, 1.0)
        for name, lo, hi in DESIGN_PARAMS
    ]


@dataclass
class EngineContext:
    fuel_id: str = "gasoline"
    cylinders: int = 4
    restrictor_mm: Optional[float] = None
    ambient_pressure_pa: float = 101325.0
    ambient_temp_k: float = 298.15
    w_powerband: float = 0.45
    w_peak_power: float = 0.25
    w_efficiency: float = 0.20
    w_lightweight: float = 0.10

    def __post_init__(self) -> None:
        if self.restrictor_mm is None:
            self.restrictor_mm = FUELS[self.fuel_id]["default_restrictor_mm"]


def get_baseline_design(ctx: EngineContext) -> Dict[str, float]:
    cyl = ctx.cylinders
    return {
        "convergent_angle_deg": 18.0,
        "diffuser_angle_deg": 5.5,
        "throat_length_ratio": 0.40,
        "displacement_cc": 450.0 if cyl == 1 else (550.0 if cyl == 2 else 599.0),
        "bore_stroke_ratio": 1.32 if cyl == 1 else 1.40,
        "compression_ratio": 12.8 if ctx.fuel_id == "e85" else 11.4,
        "plenum_volume_ratio": 2.2,
        "runner_length_mm": 270.0,
        "runner_diameter_mm": 42.0 if cyl == 1 else 34.0,
        "ivc_deg_abdc": 48.0,
        "exhaust_length_mm": 540.0,
        "exhaust_diameter_mm": 38.0 if cyl == 1 else 32.0,
        "equivalence_ratio": 1.08,
        "redline_rpm": 9500.0 if cyl == 1 else 12500.0,
    }


def _compressible_flow_ratio(mach: float) -> float:
    m = clamp(mach, 0.0, 1.0)
    exp = (GAMMA_AIR + 1.0) / (2.0 * (GAMMA_AIR - 1.0))
    return m * ((1.2 / (1.0 + 0.2 * m * m)) ** exp)


def _solve_throat_mach(flow_ratio: float) -> float:
    if flow_ratio >= 0.9999:
        return 1.0
    if flow_ratio <= 0.0001:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _compressible_flow_ratio(mid) < flow_ratio:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_restrictor(design: Dict[str, float], ctx: EngineContext) -> Dict[str, float]:
    assert ctx.restrictor_mm is not None
    dr_m = ctx.restrictor_mm * 1e-3
    area_throat = 0.25 * math.pi * dr_m * dr_m

    cd_conv = 0.00028 * (design["convergent_angle_deg"] - 15.0) ** 2
    ld = design["throat_length_ratio"]
    cd_throat = 0.025 * (ld - 0.22) ** 2 + (0.015 * (0.10 - ld) / 0.10 if ld < 0.10 else 0.0)

    alpha_d = design["diffuser_angle_deg"]
    stall_excess = max(0.0, alpha_d - 3.7)
    friction_excess = max(0.0, 3.2 - alpha_d)
    cpr = clamp(0.86 - 0.042 * stall_excess ** 2 - 0.025 * friction_excess ** 2, 0.35, 0.88)
    cd_steady = clamp(0.968 - cd_conv - cd_throat - 0.0028 * stall_excess ** 2, 0.76, 0.975)

    cyl = ctx.cylinders
    vp_over_vcyl = design["plenum_volume_ratio"] * cyl
    pulse_sev = 1.0 if cyl == 1 else (0.65 if cyl == 2 else (0.32 if cyl == 3 else 0.18))
    pulse_loss = pulse_sev * 0.14 * math.exp(-0.28 * vp_over_vcyl)
    cd_eff = clamp(cd_steady * (1.0 - pulse_loss), 0.72, 0.985)

    psi_max = math.sqrt(GAMMA_AIR / GAS_R) * (2.0 / (GAMMA_AIR + 1.0)) ** (
        (GAMMA_AIR + 1.0) / (2.0 * (GAMMA_AIR - 1.0))
    )
    m_dot_ideal = area_throat * (ctx.ambient_pressure_pa / math.sqrt(ctx.ambient_temp_k)) * psi_max
    return {
        "cd_steady": cd_steady,
        "cd_effective": cd_eff,
        "cpr": cpr,
        "m_dot_ideal": m_dot_ideal,
        "m_dot_choked": cd_eff * m_dot_ideal,
    }


def evaluate_engine(design: Dict[str, float], ctx: EngineContext, rpm_points: int = 25) -> Dict[str, object]:
    fuel = FUELS[ctx.fuel_id]
    cyl = ctx.cylinders
    p0 = ctx.ambient_pressure_pa
    t0 = ctx.ambient_temp_k
    restrictor = compute_restrictor(design, ctx)

    vd_m3 = design["displacement_cc"] * 1e-6
    v_cyl_m3 = vd_m3 / cyl
    bs = design["bore_stroke_ratio"]
    bore_m = ((4.0 * v_cyl_m3 * bs) / math.pi) ** (1.0 / 3.0)
    stroke_m = bore_m / bs
    bore_mm = bore_m * 1e3
    stroke_mm = stroke_m * 1e3

    iv_diam_m = 0.37 * bore_m
    iv_curtain_m2 = 2.0 * math.pi * iv_diam_m * (0.31 * iv_diam_m)

    run_len_m = design["runner_length_mm"] * 1e-3
    run_diam_m = design["runner_diameter_mm"] * 1e-3
    run_area_m2 = 0.25 * math.pi * run_diam_m * run_diam_m

    phi = design["equivalence_ratio"]
    far = phi / fuel["afr_stoich"]
    evap_cool = clamp((far * fuel["h_vap"]) / fuel["cp_mix"], 0.0, 42.0)
    t_charge_k = t0 + 12.0 - 0.65 * evap_cool
    c_in = math.sqrt(GAMMA_AIR * GAS_R * t_charge_k)

    l_eff_in = run_len_m + 0.35 * run_diam_m + 0.045
    ivc_rad = math.radians(design["ivc_deg_abdc"])
    rpm_tune_primary = ((185.0 + design["ivc_deg_abdc"]) / 360.0) * 60.0 * c_in / (4.0 * l_eff_in)
    rpm_tune_harmonic = rpm_tune_primary * 0.56

    exh_len_m = design["exhaust_length_mm"] * 1e-3
    exh_diam_m = design["exhaust_diameter_mm"] * 1e-3
    rpm_exh_tune = (220.0 / 360.0) * 60.0 * 575.0 / (4.0 * (exh_len_m + 0.08))

    rc = design["compression_ratio"]
    rc_eff = 1.0 + (rc - 1.0) * 0.5 * (1.0 + math.cos(ivc_rad))
    plenum_delay = max(0.0, (design["plenum_volume_ratio"] - 4.0) * 0.04)

    rpm_start = 3000.0
    rpm_end = design["redline_rpm"]
    shift_floor = 0.58 * rpm_end

    peak_power_kw = 0.0
    peak_power_rpm = rpm_start
    peak_torque_nm = 0.0
    peak_torque_rpm = rpm_start
    upper_sum = 0.0
    upper_n = 0
    lower_sum = 0.0
    lower_n = 0
    torque_sum = 0.0
    bsfc_w_sum = 0.0
    bsfc_val_sum = 0.0
    max_knock = 0.0
    max_mach = 0.0

    for k in range(rpm_points):
        rpm = rpm_start + (k / (rpm_points - 1)) * (rpm_end - rpm_start)
        up = (2.0 * stroke_m * rpm) / 60.0

        ram_p = 0.20 * math.exp(-0.5 * ((rpm - rpm_tune_primary) / (0.24 * rpm_tune_primary)) ** 2)
        ram_h = 0.11 * math.exp(-0.5 * ((rpm - rpm_tune_harmonic) / (0.26 * rpm_tune_harmonic)) ** 2)
        exh_s = 0.08 * math.exp(-0.5 * ((rpm - rpm_exh_tune) / (0.30 * rpm_exh_tune)) ** 2)

        rpm_norm = rpm / 10000.0
        ivc_shift = (design["ivc_deg_abdc"] - 45.0) / 30.0
        late_backflow = max(0.0, design["ivc_deg_abdc"] - 52.0) * 0.0042 * max(0.0, 1.0 - rpm_norm * 0.85)
        ivc_eff = ivc_shift * 0.09 * (rpm_norm - 0.72) - late_backflow

        area_ratio_run = (0.25 * math.pi * bore_m * bore_m) / run_area_m2
        mach_run = (1.85 * up * area_ratio_run) / c_in
        area_ratio_val = (0.25 * math.pi * bore_m * bore_m) / (iv_curtain_m2 * 0.62)
        mach_val = (1.85 * up * area_ratio_val) / c_in

        run_choke = 0.36 * max(0.0, mach_run - 0.48) ** 2
        val_choke = 0.28 * max(0.0, mach_val - 0.56) ** 2
        low_vel = 0.55 * max(0.0, 0.16 - mach_run) ** 2
        run_fric = 0.005 * (run_len_m / run_diam_m) * (mach_run ** 1.5)

        ve_unres = clamp(0.86 + ram_p + ram_h + exh_s + ivc_eff - run_choke - val_choke - run_fric - low_vel, 0.45, 1.22)
        rho_base = p0 / (GAS_R * t_charge_k)
        m_dot_free = ve_unres * rho_base * vd_m3 * (rpm / 120.0)
        ratio_raw = m_dot_free / restrictor["m_dot_choked"]

        if ratio_raw <= 0.995:
            rp = 0.98
            for _ in range(6):
                m_dot_air = m_dot_free * rp
                mt = _solve_throat_mach(clamp(m_dot_air / restrictor["m_dot_choked"], 0.0, 0.9999))
                p_st_ratio = (1.0 + 0.2 * mt * mt) ** (-3.5)
                rp_next = clamp(1.0 - (1.0 - restrictor["cpr"]) * (1.0 - p_st_ratio), 0.25, 1.0)
                rp = 0.5 * rp + 0.5 * rp_next
            m_dot_air = min(restrictor["m_dot_choked"], m_dot_free * rp)
            p_plenum = p0 * rp
        else:
            m_dot_air = restrictor["m_dot_choked"]
            rp_max = 1.0 - (1.0 - restrictor["cpr"]) * (1.0 - 0.5282817877)
            p_plenum = p0 * min(rp_max, 1.0 / ratio_raw)

        rp_ratio = p_plenum / p0
        m_dot_fuel = m_dot_air * far
        eta_comb = 0.975 - 0.18 * (1.0 - phi) ** 2 if phi <= 1.0 else clamp(0.975 / (phi ** 0.88), 0.70, 0.975)

        eta_otto = 1.0 - rc ** (-(fuel["gamma_comb"] - 1.0))
        sv_pen = 0.045 * (0.075 / bore_m) + 0.014 * max(0.0, rc - 11.8)
        hl_fac = 0.145 * ((6000.0 / rpm) ** 0.28) + sv_pen
        burn_pen = 0.03 + 0.025 * ((bore_m / 0.085) ** 1.2) / fuel["flame_speed_factor"]
        eta_ind = eta_otto * (1.0 - clamp(hl_fac + burn_pen, 0.10, 0.42))

        p_exh_back = p0 + 18000.0 * (((m_dot_air * (1.0 + far)) / 0.070) ** 2) * ((0.032 / exh_diam_m) ** 4)
        pmep_bar = (p_exh_back - p_plenum) / 1e5

        ind_pow_w = m_dot_fuel * fuel["lhv"] * eta_comb * eta_ind
        imep_gross = (ind_pow_w * 120.0) / (vd_m3 * rpm * 1e5)
        p_peak_bar = clamp(imep_gross * 4.8 * (rc / 11.0), 20.0, 125.0)
        fmep_bar = (0.34 + 0.045 * cyl) + 0.0048 * p_peak_bar + 0.068 * up + 0.0014 * up * up

        bmep_bar = (imep_gross - pmep_bar) - fmep_bar
        tq_nm = (bmep_bar * 1e5 * vd_m3) / (4.0 * math.pi)
        pow_kw = (tq_nm * rpm * 2.0 * math.pi) / 60000.0
        bsfc = (m_dot_fuel * 3.6e6) / pow_kw if pow_kw > 0.5 else 999.0

        t_end_comp = t_charge_k * (rc_eff ** 0.33)
        k_thresh = (
            685.0
            + (fuel["ron"] - 95.0) * 14.0
            + max(0.0, phi - 1.0) * 110.0
            + 26.0 * math.log(rpm / 3500.0)
            - 160.0 * (bore_m - 0.065)
            - 45.0 * (rp_ratio - 0.85)
        )
        knock_idx = t_end_comp / k_thresh

        if pow_kw > peak_power_kw:
            peak_power_kw = pow_kw
            peak_power_rpm = rpm
        if tq_nm > peak_torque_nm:
            peak_torque_nm = tq_nm
            peak_torque_rpm = rpm

        if rpm >= shift_floor:
            upper_sum += max(0.0, pow_kw)
            upper_n += 1
        else:
            lower_sum += max(0.0, pow_kw)
            lower_n += 1

        torque_sum += max(0.0, tq_nm)
        if pow_kw > 5.0:
            bsfc_w_sum += pow_kw
            bsfc_val_sum += pow_kw * bsfc

        max_knock = max(max_knock, knock_idx)
        max_mach = max(max_mach, mach_run)

    upper_mean = upper_sum / upper_n if upper_n else 0.0
    lower_mean = lower_sum / lower_n if lower_n else upper_mean
    powerband_kw = 0.72 * upper_mean + 0.28 * lower_mean
    avg_bsfc = bsfc_val_sum / bsfc_w_sum if bsfc_w_sum > 0 else 600.0

    total_mass_kg = (
        11.5
        + 4.8 * cyl
        + 0.022 * design["displacement_cc"]
        + 0.45
        + 0.42 * design["plenum_volume_ratio"] * (design["displacement_cc"] / 600.0)
        + 0.0022 * cyl * design["runner_length_mm"]
        + 0.8
        + 0.0035 * cyl * design["exhaust_length_mm"] * (design["exhaust_diameter_mm"] / 34.0)
    )
    max_up = (2.0 * stroke_m * rpm_end) / 60.0

    v_up = max(0.0, max_up - 24.5) / 4.0
    v_knock = max(0.0, max_knock - 1.0) / 0.08
    v_mach = max(0.0, max_mach - 0.62) / 0.10
    v_bmin = max(0.0, 48.0 - bore_mm) / 10.0
    v_bmax = max(0.0, bore_mm - 104.0) / 15.0
    penalty = v_up ** 2 + v_knock ** 2 + v_mach ** 2 + v_bmin ** 2 + v_bmax ** 2 + 0.20 * (v_up + v_knock + v_mach + v_bmin + v_bmax) + plenum_delay

    raw_obj = (
        ctx.w_powerband * (powerband_kw / 55.0)
        + ctx.w_peak_power * (peak_power_kw / 65.0)
        + ctx.w_efficiency * (320.0 / max(200.0, avg_bsfc))
        + ctx.w_lightweight * (36.0 / max(18.0, total_mass_kg))
    )
    score = raw_obj - 1.25 * penalty

    return {
        "design": dict(design),
        "restrictor": restrictor,
        "geometry": {
            "cylinders": cyl,
            "bore_mm": bore_mm,
            "stroke_mm": stroke_mm,
            "total_mass_kg": total_mass_kg,
            "rpm_tune_primary": round(rpm_tune_primary),
        },
        "metrics": {
            "peak_power_kw": peak_power_kw,
            "peak_power_rpm": round(peak_power_rpm),
            "peak_torque_nm": peak_torque_nm,
            "peak_torque_rpm": round(peak_torque_rpm),
            "powerband_score_kw": powerband_kw,
            "avg_bsfc_g_kwh": avg_bsfc,
            "max_knock_index": max_knock,
            "max_piston_speed_ms": max_up,
            "max_runner_mach": max_mach,
            "total_penalty": penalty,
            "feasible": v_up == 0 and v_knock == 0 and v_mach == 0 and v_bmin == 0 and v_bmax == 0,
            "objective_score": score,
        },
    }


class MLP:
    """Pure-Python Multi-Layer Perceptron with exact input backprop and Adam."""

    def __init__(self, layer_sizes: List[int], activations: List[str], seed: int = 42) -> None:
        self.layer_sizes = layer_sizes
        self.activations = activations
        self.num_layers = len(layer_sizes) - 1
        rng = random.Random(seed)

        self.weights: List[List[float]] = []
        self.biases: List[List[float]] = []
        self.d_weights: List[List[float]] = []
        self.d_biases: List[List[float]] = []
        self.m_w: List[List[float]] = []
        self.v_w: List[List[float]] = []
        self.m_b: List[List[float]] = []
        self.v_b: List[List[float]] = []
        self.adam_step = 0

        for l in range(self.num_layers):
            fan_in, fan_out = layer_sizes[l], layer_sizes[l + 1]
            scale = math.sqrt(1.0 / fan_in) if activations[l] in ("linear", "sigmoid") else math.sqrt(2.0 / fan_in)
            self.weights.append([rng.gauss(0.0, scale) for _ in range(fan_out * fan_in)])
            self.biases.append([0.0] * fan_out)
            self.d_weights.append([0.0] * (fan_out * fan_in))
            self.d_biases.append([0.0] * fan_out)
            self.m_w.append([0.0] * (fan_out * fan_in))
            self.v_w.append([0.0] * (fan_out * fan_in))
            self.m_b.append([0.0] * fan_out)
            self.v_b.append([0.0] * fan_out)

    @staticmethod
    def _act(x: float, kind: str) -> float:
        if kind == "silu":
            return x * sigmoid(x)
        if kind == "sigmoid":
            return sigmoid(x)
        return x

    @staticmethod
    def _act_grad(x: float, kind: str) -> float:
        if kind == "silu":
            s = sigmoid(x)
            return s + x * s * (1.0 - s)
        if kind == "sigmoid":
            s = sigmoid(x)
            return s * (1.0 - s)
        return 1.0

    def forward(self, x: List[float]) -> Tuple[List[float], List[List[float]], List[List[float]]]:
        pre_acts: List[List[float]] = []
        post_acts: List[List[float]] = [list(x)]
        curr = post_acts[0]
        for l in range(self.num_layers):
            fan_in, fan_out = self.layer_sizes[l], self.layer_sizes[l + 1]
            w_l = self.weights[l]
            b_l = self.biases[l]
            act = self.activations[l]
            z = [0.0] * fan_out
            a = [0.0] * fan_out
            for j in range(fan_out):
                s = b_l[j]
                row = j * fan_in
                for i in range(fan_in):
                    s += w_l[row + i] * curr[i]
                z[j] = s
                a[j] = self._act(s, act)
            pre_acts.append(z)
            post_acts.append(a)
            curr = a
        return curr, pre_acts, post_acts

    def zero_grad(self) -> None:
        for l in range(self.num_layers):
            self.d_weights[l] = [0.0] * len(self.d_weights[l])
            self.d_biases[l] = [0.0] * len(self.d_biases[l])

    def backward(
        self,
        d_out: List[float],
        pre_acts: List[List[float]],
        post_acts: List[List[float]],
        accumulate_weights: bool = True,
    ) -> List[float]:
        delta = list(d_out)
        for l in range(self.num_layers - 1, -1, -1):
            fan_in, fan_out = self.layer_sizes[l], self.layer_sizes[l + 1]
            z = pre_acts[l]
            a_prev = post_acts[l]
            act = self.activations[l]
            w_l = self.weights[l]

            dz = [delta[j] * self._act_grad(z[j], act) for j in range(fan_out)]
            if accumulate_weights:
                dw_l = self.d_weights[l]
                db_l = self.d_biases[l]
                for j in range(fan_out):
                    db_l[j] += dz[j]
                    row = j * fan_in
                    dzj = dz[j]
                    for i in range(fan_in):
                        dw_l[row + i] += dzj * a_prev[i]

            d_prev = [0.0] * fan_in
            for j in range(fan_out):
                row = j * fan_in
                dzj = dz[j]
                for i in range(fan_in):
                    d_prev[i] += w_l[row + i] * dzj
            delta = d_prev
        return delta

    def step_adam(self, lr: float = 3e-3, batch_size: int = 1) -> None:
        self.adam_step += 1
        inv_b = 1.0 / max(1, batch_size)
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1c = 1.0 - b1 ** self.adam_step
        b2c = 1.0 - b2 ** self.adam_step
        for l in range(self.num_layers):
            w_l, dw_l, mw_l, vw_l = self.weights[l], self.d_weights[l], self.m_w[l], self.v_w[l]
            for i in range(len(w_l)):
                g = dw_l[i] * inv_b + 1e-5 * w_l[i]
                mw_l[i] = b1 * mw_l[i] + (1.0 - b1) * g
                vw_l[i] = b2 * vw_l[i] + (1.0 - b2) * g * g
                w_l[i] -= lr * ((mw_l[i] / b1c) / (math.sqrt(vw_l[i] / b2c) + eps))
            b_l, db_l, mb_l, vb_l = self.biases[l], self.d_biases[l], self.m_b[l], self.v_b[l]
            for j in range(len(b_l)):
                g = db_l[j] * inv_b
                mb_l[j] = b1 * mb_l[j] + (1.0 - b1) * g
                vb_l[j] = b2 * vb_l[j] + (1.0 - b2) * g * g
                b_l[j] -= lr * ((mb_l[j] / b1c) / (math.sqrt(vb_l[j] / b2c) + eps))


def _extract_targets(ev: Dict[str, object]) -> List[float]:
    m = ev["metrics"]
    g = ev["geometry"]
    return [
        m["peak_power_kw"] / 80.0,
        m["powerband_score_kw"] / 70.0,
        m["avg_bsfc_g_kwh"] / 400.0,
        320.0 / max(200.0, m["avg_bsfc_g_kwh"]),
        g["total_mass_kg"] / 60.0,
        m["max_knock_index"],
        m["max_piston_speed_ms"] / 25.0,
        m["max_runner_mach"],
    ]


def _surrogate_loss_grad(y_hat: List[float], ctx: EngineContext) -> Tuple[float, List[float]]:
    mass_norm = max(0.30, y_hat[4])
    raw_obj = (
        ctx.w_powerband * (y_hat[1] * 70.0 / 55.0)
        + ctx.w_peak_power * (y_hat[0] * 80.0 / 65.0)
        + ctx.w_efficiency * y_hat[3]
        + ctx.w_lightweight * (36.0 / (mass_norm * 60.0))
    )
    k_ex = max(0.0, y_hat[5] - 0.98) / 0.08
    p_ex = max(0.0, (y_hat[6] * 25.0 - 24.1) / 4.0)
    m_ex = max(0.0, (y_hat[7] - 0.59) / 0.10)
    loss = -raw_obj + 1.40 * (k_ex ** 2 + p_ex ** 2 + m_ex ** 2)

    d_loss = [
        -ctx.w_peak_power * (80.0 / 65.0),
        -ctx.w_powerband * (70.0 / 55.0),
        0.0,
        -ctx.w_efficiency,
        ctx.w_lightweight * (0.6 / (mass_norm * mass_norm)) if y_hat[4] > 0.30 else 0.0,
        2.80 * k_ex / 0.08 if y_hat[5] > 0.98 else 0.0,
        2.80 * p_ex * (25.0 / 4.0) if y_hat[6] * 25.0 > 24.1 else 0.0,
        2.80 * m_ex / 0.10 if y_hat[7] > 0.59 else 0.0,
    ]
    return loss, d_loss


def _is_better(cand: Dict[str, object], best: Dict[str, object]) -> bool:
    cm = cand["metrics"]
    bm = best["metrics"]
    if cm["feasible"] and not bm["feasible"]:
        return True
    if not cm["feasible"] and bm["feasible"]:
        return False
    if not cm["feasible"] and not bm["feasible"]:
        return cm["total_penalty"] < bm["total_penalty"]
    return cm["objective_score"] > bm["objective_score"]


def optimize_engine_nn(
    ctx: EngineContext,
    initial_samples: int = 120,
    active_rounds: int = 4,
    seed: int = 2026,
) -> Dict[str, object]:
    """Run active neural surrogate optimization in pure Python."""
    rng = random.Random(seed)
    t0 = time.time()
    base_design = get_baseline_design(ctx)
    base_eval = evaluate_engine(base_design, ctx)
    base_u = encode_design(base_design)

    # Latin Hypercube Sampling
    samples = [[0.0] * NUM_PARAMS for _ in range(initial_samples)]
    for d in range(NUM_PARAMS):
        perm = list(range(initial_samples))
        rng.shuffle(perm)
        for i in range(initial_samples):
            samples[i][d] = (perm[i] + rng.random()) / initial_samples
    samples[0] = list(base_u)

    dataset = []
    best_eval = base_eval
    best_u = list(base_u)

    for u in samples:
        ev = evaluate_engine(decode_design(u), ctx, rpm_points=17)
        dataset.append((u, _extract_targets(ev), ev))
        if ev["metrics"]["objective_score"] > best_eval["metrics"]["objective_score"]:
            best_eval = ev
            best_u = list(u)

    surrogate = MLP([NUM_PARAMS, 48, 48, 24, 8], ["silu", "silu", "silu", "linear"], seed=seed + 1)

    def train_surrogate(epochs: int, lr: float) -> float:
        last_loss = 0.0
        idxs = list(range(len(dataset)))
        for _ in range(epochs):
            rng.shuffle(idxs)
            ep_loss = 0.0
            for start in range(0, len(idxs), 24):
                batch = idxs[start : start + 24]
                surrogate.zero_grad()
                for idx in batch:
                    u_i, y_i, _ = dataset[idx]
                    y_hat, pre, post = surrogate.forward(u_i)
                    d_out = [0.0] * 8
                    for k in range(8):
                        diff = y_hat[k] - y_i[k]
                        ep_loss += (diff * diff) / 8.0
                        d_out[k] = 0.25 * diff
                    surrogate.backward(d_out, pre, post, True)
                surrogate.step_adam(lr, len(batch))
            last_loss = ep_loss / len(dataset)
        return last_loss

    mse = train_surrogate(55, 3.5e-3)
    history = [{"round": 0, "mse": mse, "score": best_eval["metrics"]["objective_score"]}]

    for r in range(1, active_rounds + 1):
        candidates: List[List[float]] = []
        for s in range(6):
            start_u = list(best_u) if s == 0 else [0.1 + 0.8 * rng.random() for _ in range(NUM_PARAMS)]
            z = [logit(v) for v in start_u]
            m_z, v_z = [0.0] * NUM_PARAMS, [0.0] * NUM_PARAMS
            best_cand_u = list(start_u)
            best_pred = -1e9
            for step in range(1, 75):
                u_curr = [sigmoid(zi) for zi in z]
                y_hat, pre, post = surrogate.forward(u_curr)
                loss, d_loss = _surrogate_loss_grad(y_hat, ctx)
                if -loss > best_pred:
                    best_pred = -loss
                    best_cand_u = list(u_curr)
                d_u = surrogate.backward(d_loss, pre, post, False)
                b1c = 1.0 - 0.9 ** step
                b2c = 1.0 - 0.999 ** step
                for d in range(NUM_PARAMS):
                    gz = d_u[d] * u_curr[d] * (1.0 - u_curr[d])
                    m_z[d] = 0.9 * m_z[d] + 0.1 * gz
                    v_z[d] = 0.999 * v_z[d] + 0.001 * gz * gz
                    z[d] = clamp(z[d] - 0.075 * ((m_z[d] / b1c) / (math.sqrt(v_z[d] / b2c) + 1e-8)), -7.0, 7.0)
            candidates.append(best_cand_u)

        for cu in candidates:
            ev = evaluate_engine(decode_design(cu), ctx, rpm_points=25)
            dataset.append((cu, _extract_targets(ev), ev))
            if ev["metrics"]["objective_score"] > best_eval["metrics"]["objective_score"]:
                best_eval = ev
                best_u = list(cu)

        mse = train_surrogate(25, 2.2e-3)
        history.append({"round": r, "mse": mse, "score": best_eval["metrics"]["objective_score"]})

    return {
        "baseline": evaluate_engine(base_design, ctx, rpm_points=29),
        "best": evaluate_engine(best_eval["design"], ctx, rpm_points=29),
        "history": history,
        "elapsed_s": time.time() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Formula Student Neural Engine Optimizer (Python)")
    parser.add_argument("--fuel", choices=["gasoline", "e85"], default="gasoline")
    parser.add_argument("--cyl", type=int, choices=[1, 2, 3, 4], default=4)
    parser.add_argument("--restrictor", type=float, default=None)
    args = parser.parse_args()

    ctx = EngineContext(fuel_id=args.fuel, cylinders=args.cyl, restrictor_mm=args.restrictor)
    res = optimize_engine_nn(ctx)
    print(json.dumps({"baseline": res["baseline"]["metrics"], "best": res["best"], "elapsed_s": res["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
