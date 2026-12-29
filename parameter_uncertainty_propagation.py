#!/usr/bin/env python3
"""Stage 6 uncertainty propagation for Paper 2.

Runs a reproducible Latin-hypercube screening ensemble against the frozen
Stage-5 File 74 model. Parameter intervals are conditional engineering
scenario brackets, NOT confidence intervals or measured NuHeXSys tolerances.
The Stage-5 model file and its dependencies are imported but never modified.

Run from the project directory:
    python parameter_uncertainty_propagation.py

Outputs are written to ./parameter_uncertainty/.
"""
from __future__ import annotations
import csv
import importlib.util
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import qmc, spearmanr

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "coupled_reactor_brayton_model.py"
OUT = HERE / "parameter_uncertainty"
OUT.mkdir(exist_ok=True)
SEED = 20261112
N_SAMPLES = 128
N_DYNAMIC = 8
TRANSIENT_HORIZON_S = 2.0

# Screening brackets. Uniform sampling is a design-of-experiments device;
# it does not assert that the true parameters are uniformly distributed.
# Brackets without direct source support are explicitly analyst-selected.
PARAMETER_BOUNDS = {
    # Stage-4 effective conductances: analyst-selected factor-of-two screening.
    "fission_power_multiplier": (0.95, 1.05),
    "G_fuel_coolant_W_K": (1100.0, 4400.0),
    "G_fuel_block_W_K": (125.0, 500.0),
    "G_block_radial_W_K": (60.0, 240.0),
    "G_block_coolant_W_K_each": (325.0, 1300.0),
    # Fixed boundary conditions and flow-normalization factors.
    "mass_flow_kg_s": (2.98, 3.64),
    "compressor_inlet_pressure_MPa": (1.47, 1.53),
    "shaft_speed_reference_rad_s": (5700.0, 6300.0),
    "compressor_map_flow_scale": (1.003, 1.108),
    "turbine_map_flow_scale": (0.828, 0.915),
    # Table-1 reconstructed efficiencies anchor the centres; bounds are
    # engineering screening brackets, not reported statistical intervals.
    "compressor_isentropic_efficiency": (0.65, 0.78),
    "turbine_isentropic_efficiency": (0.90, 0.97),
    # Sandia component values are comparison priors, not NuHeXSys values.
    "recuperator_UA_W_K": (14900.0, 44600.0),
    "recuperator_mass_kg": (70.0, 210.0),
    "recuperator_cp_J_kgK": (500.0, 800.0),
    "radiator_mass_kg": (427.5, 1282.5),
    "radiator_cp_J_kgK": (500.0, 1500.0),
    "radiator_area_m2": (150.0, 450.0),
    "radiator_gas_UA_W_K": (1800.0, 5400.0),
    "radiator_emissivity": (0.75, 0.95),
    "space_temperature_K": (180.0, 270.0),
    # Screening-only generator and rotating machinery parameters.
    "shaft_inertia_kg_m2": (0.018, 0.072),
    "generator_time_constant_s": (0.10, 1.00),
    "generator_efficiency": (0.90, 0.99),
    "generator_load_W": (78400.0, 117600.0),
    "shaft_mechanical_loss_fraction": (0.01, 0.08),
    # Explicit model-form discrepancy factors, kept separate from physical parameters.
    "thermal_network_model_form_factor": (0.85, 1.15),
    "component_map_model_form_factor": (0.95, 1.05),
}

# Parameters intentionally not sampled in this release:
# - He-Xe EOS/caloric model coefficients and covariance: no complete
#   source-qualified covariance is present in the supplied evidence.
# - Fuel/cladding/gap material identity and properties: not established.
# - NuHeXSys loop inventory/volume and distributed pressure-drop coefficients:
#   unavailable; Stage 5 retains fixed/ quasi-steady boundaries.
# These are listed as structural evidence gaps, not silently treated as exact.


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Missing frozen Stage-5 model: {MODEL_PATH}. Keep this script beside File 74."
        )
    spec = importlib.util.spec_from_file_location("paper2_file74_stage6", MODEL_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {MODEL_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def latin_hypercube_samples(n, bounds, seed):
    names = list(bounds)
    sampler = qmc.LatinHypercube(d=len(names), seed=seed)
    unit = sampler.random(n=n)
    lower = np.array([bounds[k][0] for k in names], dtype=float)
    upper = np.array([bounds[k][1] for k in names], dtype=float)
    values = qmc.scale(unit, lower, upper)
    return names, values


def make_models(module, names, row):
    # IMPORTANT: mass_flow_kg_s is a Stage-5 plant/map reference parameter,
    # not a ReducedOrderReferenceModel parameter. The previous release placed
    # it in reactor_parameters, so the sampled value did not reach the
    # quasi-steady pressure/flow root solver. This release corrects that.
    reactor_keys = {
        "G_fuel_coolant_W_K", "G_fuel_block_W_K", "G_block_radial_W_K",
        "G_block_coolant_W_K_each",
    }
    sampled = {k: float(v) for k, v in zip(names, row)}
    thermal_form = sampled.pop("thermal_network_model_form_factor", 1.0)
    map_form = sampled.pop("component_map_model_form_factor", 1.0)
    reactor_parameters = {k: sampled[k] * thermal_form for k in reactor_keys}
    plant_parameters = {
        k: v for k, v in sampled.items()
        if k not in reactor_keys and k != "fission_power_multiplier"
    }
    # The map-form factor is a structural discrepancy stress, not a calibrated
    # map uncertainty distribution. It perturbs both flow-normalization factors.
    plant_parameters["compressor_map_flow_scale"] *= map_form
    plant_parameters["turbine_map_flow_scale"] *= map_form
    return module.CoupledDynamicPlantModel(
        reactor_parameters=reactor_parameters,
        plant_parameters=plant_parameters,
    )


def finite_diagnostics(d):
    for value in d.values():
        if isinstance(value, (int, float, np.integer, np.floating)):
            if not math.isfinite(float(value)):
                return False
    return True


def evaluate_sample(module, names, row, sample_id):
    rec = {"sample_id": int(sample_id)}
    rec.update({k: float(v) for k, v in zip(names, row)})
    try:
        plant = make_models(module, names, row)
        y0 = plant.initial_state()
        # Hold initial electrical output at the 98 kWe reference, then apply
        # the sampled load command as a t=0 step.
        y0[17] = 98000.0
        fp_mult = float(rec.get("fission_power_multiplier", 1.0))
        dy0, d0 = plant.derivatives(0.0, y0, fission_power_multiplier=fp_mult)
        rec.update({
            "valid_initial": bool(np.all(np.isfinite(dy0)) and finite_diagnostics(d0)),
            "compressor_map_in_domain": bool(d0["compressor_map_in_domain"]),
            "turbine_map_in_domain": bool(d0["turbine_map_in_domain"]),
            "cycle_iteration_converged": bool(d0["algebraic_cycle_iteration_converged"]),
            "initial_fission_power_kW": d0["fission_power_W"] / 1000.0,
            "initial_fuel_temperature_K": float(y0[7]),
            "initial_core_outlet_temperature_K": float(y0[11]),
            "initial_fuel_temperature_rate_K_s": float(dy0[7]),
            "initial_coolant_temperature_rate_K_s": float(dy0[11]),
            "initial_compressor_power_kW": d0["compressor_power_W"] / 1000.0,
            "initial_turbine_power_kW": d0["turbine_power_W"] / 1000.0,
            "initial_radiator_rejection_kW": d0["radiator_radiation_W"] / 1000.0,
            "initial_generator_output_kW": d0["generator_power_W"] / 1000.0,
            "initial_generator_power_rate_kW_s": float(dy0[17] / 1000.0),
            "initial_shaft_acceleration_rad_s2": float(dy0[12]),
            "initial_radiator_temperature_rate_K_s": float(dy0[16]),
            "initial_cycle_mass_flow_kg_s": d0["cycle_mass_flow_kg_s"],
            "initial_whole_plant_energy_residual_W": d0["whole_plant_energy_residual_W"],
        })
        rec["valid_initial"] = bool(
            rec["valid_initial"] and rec["compressor_map_in_domain"]
            and rec["turbine_map_in_domain"] and rec["cycle_iteration_converged"]
        )
        rec["error"] = ""
        rec["failure_class"] = ""
        if not rec["compressor_map_in_domain"] or not rec["turbine_map_in_domain"]:
            rec["failure_class"] = "component_map_out_of_domain"
            rec["error"] = "Compressor or turbine map coordinate outside declared map domain."
        elif not rec["cycle_iteration_converged"]:
            rec["failure_class"] = "cycle_iteration_not_converged"
            rec["error"] = "Algebraic cycle iteration did not converge."
        elif not rec["valid_initial"]:
            rec["failure_class"] = "nonfinite_initial_state_or_diagnostic"
            rec["error"] = "Non-finite initial derivative or diagnostic."
        rec["_plant"] = plant
        rec["_y0"] = y0
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        rec.update({
            "valid_initial": False,
            "error": msg,
            "failure_class": (
                "no_quasi_steady_flow_root" if "No quasi-steady loop-flow root" in msg
                else "other_model_or_numerical_failure"
            ),
        })
        rec["_plant"] = None
        rec["_y0"] = None
    return rec


def run_transient(rec, horizon_s):
    plant, y0 = rec.pop("_plant"), rec.pop("_y0")
    fp_mult = float(rec.get("fission_power_multiplier", 1.0))
    if plant is None or not rec.get("valid_initial", False):
        return
    try:
        sol = solve_ivp(
            lambda t, y: plant.derivatives(t, y, fission_power_multiplier=fp_mult)[0],
            (0.0, horizon_s), y0, method="BDF",
            rtol=1e-3, atol=1e-6, max_step=0.10,
        )
        if not sol.success or not np.all(np.isfinite(sol.y)):
            rec["transient_valid"] = False
            rec["transient_error"] = sol.message
            return
        rec["transient_valid"] = True
        rec["transient_error"] = ""
        rec["final_fuel_temperature_K"] = float(sol.y[7, -1])
        rec["max_fuel_temperature_K"] = float(np.max(sol.y[7, :]))
        rec["final_core_outlet_temperature_K"] = float(sol.y[11, -1])
        rec["max_core_outlet_temperature_K"] = float(np.max(sol.y[11, :]))
        rec["final_shaft_speed_rad_s"] = float(sol.y[12, -1])
        rec["final_generator_output_kW"] = float(sol.y[17, -1] / 1000.0)
        rec["final_radiator_temperature_K"] = float(sol.y[16, -1])
        rec["max_shaft_speed_rad_s"] = float(np.max(sol.y[12, :]))
        rec["min_shaft_speed_rad_s"] = float(np.min(sol.y[12, :]))
        rec["max_generator_output_kW"] = float(np.max(sol.y[17, :]) / 1000.0)
        rec["min_generator_output_kW"] = float(np.min(sol.y[17, :]) / 1000.0)
        rec["shaft_speed_excursion_from_6000_rad_s"] = float(
            np.max(np.abs(sol.y[12, :] - 6000.0))
        )
        rec["generator_excursion_from_98kW_kW"] = float(
            np.max(np.abs(sol.y[17, :] / 1000.0 - 98.0))
        )
        temperature_states = np.vstack((sol.y[7:12, :], sol.y[13:17, :]))
        rec["min_state_temperature_K"] = float(np.min(temperature_states))
        rec["max_state_temperature_K"] = float(np.max(temperature_states))
    except Exception as exc:
        rec["transient_valid"] = False
        rec["transient_error"] = f"{type(exc).__name__}: {exc}"


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields and not key.startswith("_"):
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: v for k, v in row.items() if not k.startswith("_")})


def percentile_summary(rows, fields):
    result = {}
    for field in fields:
        vals = np.array([r[field] for r in rows if field in r and
                         isinstance(r[field], (int, float, np.integer, np.floating)) and
                         math.isfinite(float(r[field]))], dtype=float)
        if vals.size:
            result[field] = {
                "n": int(vals.size),
                "minimum": float(np.min(vals)),
                "q05_ensemble": float(np.quantile(vals, 0.05)),
                "median_ensemble": float(np.quantile(vals, 0.50)),
                "q95_ensemble": float(np.quantile(vals, 0.95)),
                "maximum": float(np.max(vals)),
            }
    return result


def rank_sensitivity(rows, names, fields, valid_key="valid_initial"):
    output = {}
    valid = [r for r in rows if r.get(valid_key, False)]
    if len(valid) < 8:
        return output
    for field in fields:
        y = np.asarray([r.get(field, np.nan) for r in valid], dtype=float)
        if not np.all(np.isfinite(y)) or np.std(y) == 0:
            continue
        vals = {}
        for name in names:
            x = np.asarray([r[name] for r in valid], dtype=float)
            if np.std(x) == 0:
                continue
            rho, pval = spearmanr(x, y)
            vals[name] = {"spearman_rho": float(rho), "p_value_descriptive_only": float(pval)}
        output[field] = dict(sorted(vals.items(), key=lambda kv: abs(kv[1]["spearman_rho"]), reverse=True))
    return output


def invalid_sample_diagnostics(rows, names):
    invalid = [r for r in rows if not r.get("valid_initial", False)]
    valid = [r for r in rows if r.get("valid_initial", False)]
    result = {
        "n_invalid": len(invalid),
        "n_valid": len(valid),
        "failure_class_counts": {},
        "parameter_medians_valid_vs_invalid": {},
    }
    for r in invalid:
        key = r.get("failure_class") or "unclassified"
        result["failure_class_counts"][key] = result["failure_class_counts"].get(key, 0) + 1
    for name in names:
        va = [float(r[name]) for r in valid if name in r and math.isfinite(float(r[name]))]
        ia = [float(r[name]) for r in invalid if name in r and math.isfinite(float(r[name]))]
        if va and ia:
            result["parameter_medians_valid_vs_invalid"][name] = {
                "valid_median": float(np.median(va)),
                "invalid_median": float(np.median(ia)),
                "valid_min": float(np.min(va)),
                "valid_max": float(np.max(va)),
                "invalid_min": float(np.min(ia)),
                "invalid_max": float(np.max(ia)),
            }
    return result


def main():
    module = load_model()
    # Deterministic Stage-5 nominal baseline for comparison.
    baseline_plant = module.CoupledDynamicPlantModel()
    baseline_y0 = baseline_plant.initial_state()
    baseline_dy, baseline_d = baseline_plant.derivatives(0.0, baseline_y0)
    baseline = {
        "shaft_speed_rad_s": float(baseline_y0[12]),
        "fission_power_kW": float(baseline_d["fission_power_W"] / 1000.0),
        "fuel_temperature_K": float(baseline_y0[7]),
        "core_outlet_temperature_K": float(baseline_y0[11]),
        "compressor_power_kW": float(baseline_d["compressor_power_W"] / 1000.0),
        "turbine_power_kW": float(baseline_d["turbine_power_W"] / 1000.0),
        "radiator_rejection_kW": float(baseline_d["radiator_radiation_W"] / 1000.0),
        "generator_output_kW": float(baseline_d["generator_power_W"] / 1000.0),
        "whole_plant_energy_residual_W": float(baseline_d["whole_plant_energy_residual_W"]),
    }
    names, matrix = latin_hypercube_samples(N_SAMPLES, PARAMETER_BOUNDS, SEED)
    rows = []
    for idx, row in enumerate(matrix):
        rows.append(evaluate_sample(module, names, row, idx + 1))

    valid_indices = [i for i, r in enumerate(rows) if r.get("valid_initial", False)]
    # Deterministic evenly spaced subset across the valid LHS ensemble.
    if valid_indices:
        take = min(N_DYNAMIC, len(valid_indices))
        selected = np.linspace(0, len(valid_indices)-1, take, dtype=int)
        dynamic_indices = [valid_indices[i] for i in selected]
    else:
        dynamic_indices = []
    for idx in dynamic_indices:
        run_transient(rows[idx], TRANSIENT_HORIZON_S)

    write_csv(OUT / "initial_parameter_ensemble.csv", rows)
    invalid_rows = [r for r in rows if not r.get("valid_initial", False)]
    write_csv(OUT / "inadmissible_parameter_samples.csv", invalid_rows)
    dynamic_rows = [rows[i] for i in dynamic_indices]
    write_csv(OUT / "transient_parameter_ensemble.csv", dynamic_rows)

    initial_metrics = [
        "initial_fission_power_kW", "initial_fuel_temperature_rate_K_s",
        "initial_coolant_temperature_rate_K_s", "initial_compressor_power_kW",
        "initial_turbine_power_kW", "initial_radiator_rejection_kW",
        "initial_generator_output_kW", "initial_generator_power_rate_kW_s", "initial_shaft_acceleration_rad_s2",
        "initial_radiator_temperature_rate_K_s", "initial_cycle_mass_flow_kg_s",
    ]
    transient_metrics = [
        "final_fuel_temperature_K", "max_fuel_temperature_K",
        "final_core_outlet_temperature_K", "max_core_outlet_temperature_K",
        "final_shaft_speed_rad_s", "final_generator_output_kW",
        "final_radiator_temperature_K", "min_state_temperature_K",
        "max_state_temperature_K", "max_shaft_speed_rad_s",
        "min_shaft_speed_rad_s", "max_generator_output_kW",
        "min_generator_output_kW", "shaft_speed_excursion_from_6000_rad_s",
        "generator_excursion_from_98kW_kW",
    ]
    valid_initial = [r for r in rows if r.get("valid_initial", False)]
    valid_transient = [r for r in dynamic_rows if r.get("transient_valid", False)]
    summary = {
        "project": "HeXe_Space_Reactor_Risk_MPC",
        "stage": 6,
        "method": "Latin-hypercube scenario propagation; independent uniform design points",
        "seed": SEED,
        "n_samples_requested": N_SAMPLES,
        "n_initial_valid": len(valid_initial),
        "n_initial_invalid_or_out_of_map": N_SAMPLES-len(valid_initial),
        "initial_invalid_reasons": {k: int(v) for k, v in __import__("collections").Counter(r.get("error", "") for r in rows if not r.get("valid_initial", False)).items()},
        "invalid_sample_diagnostics": invalid_sample_diagnostics(rows, names),
        "n_transient_requested": len(dynamic_indices),
        "n_transient_valid": len(valid_transient),
        "transient_horizon_s": TRANSIENT_HORIZON_S,
        "safety_limit_assessment": "Not performed: plant-specific fuel, coolant, shaft and generator operating limits were not supplied or independently established. Reported excursions are descriptive only.",
        "baseline_stage5_nominal": baseline,
        "parameter_bounds": {k: list(v) for k, v in PARAMETER_BOUNDS.items()},
        "initial_ensemble_quantiles": percentile_summary(valid_initial, initial_metrics),
        "transient_ensemble_quantiles": percentile_summary(valid_transient, transient_metrics),
        "rank_sensitivity_initial": rank_sensitivity(valid_initial, names, initial_metrics),
        "rank_sensitivity_transient": rank_sensitivity(
            valid_transient, names, transient_metrics, valid_key="transient_valid"
        ),
        "interpretation": [
            "Ensemble q05/q50/q95 are conditional scenario quantiles, not confidence intervals or calibrated probabilities.",
            "Uniform Latin-hypercube sampling is a space-filling design, not an assertion of uniform parameter probability.",
            "Spearman rank correlations are screening indicators, not causal effects or variance-based Sobol indices.",
            "Samples outside compressor/turbine map domains are retained as invalid and not silently clipped or resampled.",
            "The sampled mass-flow reference is passed to plant_parameters and therefore to the Stage-5 quasi-steady flow solver in this release; this corrects the previous release's parameter-routing error.",
            "Invalid sample records and valid-versus-invalid parameter ranges are exported for domain-failure diagnosis.",
            "Thermal-network and component-map model-form factors are analyst-selected structural stress scenarios, not measured uncertainties or probability distributions.",
            "He-Xe EOS/caloric coefficient covariance, material properties, and full loop inventory/pressure-drop uncertainty are not propagated because source-qualified distributions are unavailable.",
            "Stage-5 physical validation remains not established; conservation and numerical checks do not establish plant accuracy.",
        ],
    }
    (OUT / "parameter_uncertainty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "PAPER 2 – STAGE 6 UNCERTAINTY PROPAGATION REPORT",
        "Project: HeXe_Space_Reactor_Risk_MPC",
        f"Samples requested: {N_SAMPLES}",
        f"Valid initial samples: {len(valid_initial)}",
        f"Invalid/out-of-map initial samples: {N_SAMPLES-len(valid_initial)}",
        f"Transient runs requested: {len(dynamic_indices)}",
        f"Valid transient runs: {len(valid_transient)}",
        f"Transient horizon: {TRANSIENT_HORIZON_S:.3f} s",
        "Mass-flow parameter routing: corrected; passed to plant_parameters",
        "Model-form stress factors: thermal network 0.85-1.15; component map 0.95-1.05",
        "",
        "FROZEN STAGE-5 BASELINE",
        f"Shaft speed: {baseline['shaft_speed_rad_s']:.3f} rad/s",
        f"Fission power: {baseline['fission_power_kW']:.3f} kW",
        f"Compressor/turbine power: {baseline['compressor_power_kW']:.3f} / {baseline['turbine_power_kW']:.3f} kW",
        f"Radiator rejection: {baseline['radiator_rejection_kW']:.3f} kW",
        f"Generator output: {baseline['generator_output_kW']:.3f} kW",
        f"Whole-plant energy residual: {baseline['whole_plant_energy_residual_W']:.6g} W",
        "",
        "METHOD AND INTERPRETATION",
        "Latin-hypercube design points were sampled over explicit screening brackets.",
        "The ensemble q05/q50/q95 values are conditional scenario quantiles, NOT confidence intervals.",
        "Spearman rank correlations are preliminary screening measures, not causal or Sobol sensitivity indices.",
        "Fission power was varied by +/-5% as a screening perturbation; generator load command by +/-20%, with initial electrical output held at 98 kWe to represent a load step.",
        "Invalid map-domain samples are reported, not clipped or silently replaced.",
        "",
        "SCREENING BRACKETS (lower to upper)",
    ]
    for key, (lo, hi) in PARAMETER_BOUNDS.items():
        lines.append(f"{key}: {lo:g} to {hi:g}")
    lines += [
        "",
        "INITIAL ENSEMBLE QUANTILES",
    ]
    for metric, stats in summary["initial_ensemble_quantiles"].items():
        lines.append(f"{metric}: q05={stats['q05_ensemble']:.6g}, median={stats['median_ensemble']:.6g}, q95={stats['q95_ensemble']:.6g}")
    lines += ["", "TRANSIENT ENSEMBLE QUANTILES"]
    for metric, stats in summary["transient_ensemble_quantiles"].items():
        lines.append(f"{metric}: q05={stats['q05_ensemble']:.6g}, median={stats['median_ensemble']:.6g}, q95={stats['q95_ensemble']:.6g}")
    lines += ["", "TOP INITIAL-CONDITION RANK-SENSITIVITY SCREENING"]
    for metric in ("initial_fuel_temperature_rate_K_s", "initial_compressor_power_kW",
                   "initial_turbine_power_kW", "initial_radiator_rejection_kW",
                   "initial_generator_power_rate_kW_s", "initial_shaft_acceleration_rad_s2"):
        ranked = summary["rank_sensitivity_initial"].get(metric, {})
        if ranked:
            top = list(ranked.items())[:5]
            lines.append(metric + ": " + "; ".join(
                f"{name} (rho={vals['spearman_rho']:+.3f})" for name, vals in top
            ))
    lines += [
        "", "MAP-DOMAIN FAILURES",
        f"Initial samples outside the quasi-steady C-30 map/pressure closure domain: {N_SAMPLES-len(valid_initial)} of {N_SAMPLES}.",
        "These samples had no admissible loop-flow root. They were retained as invalid, not clipped or replaced.",
        f"Transient subset runs outside the evolving map/pressure domain: {len(dynamic_rows)-len(valid_transient)} of {len(dynamic_rows)}.",
        "", "UNPROPAGATED EVIDENCE GAPS",
        "1. He-Xe EOS/caloric parameter covariance and source-qualified property uncertainty.",
        "2. Fuel/gap/cladding material identities and thermal-property uncertainty.",
        "3. NuHeXSys gas inventory, loop volume and distributed pressure-drop coefficients.",
        "4. Plant-specific compressor/turbine maps and generator/rotor specifications.",
        "These are structural/evidence gaps, not zero-uncertainty assumptions.",
        "The 26 kW fission-to-coolant reference discrepancy remains unresolved and is not used as a fitted uncertainty term.",
        "The Li et al. rated-state temperature/flow ambiguity remains unresolved; Stage-5's 1111.7 K calculated turbine-inlet state is retained for this ensemble.",
        "The sampled Stage-5 initial condition is transient, not a demonstrated rated equilibrium. Initial temperature derivatives must not be interpreted as steady-state uncertainty.",
        "", "FILES",
        "initial_parameter_ensemble.csv: all initial-condition samples and validity flags.",
        "transient_parameter_ensemble.csv: selected transient subset.",
        "parameter_uncertainty_summary.json: machine-readable quantiles and rank-sensitivity results.",
        "", "DECISION",
        "Stage 6 screening propagation executed. This is not a physical validation claim.",
        "The current uncertainty brackets must be reviewed as engineering scenarios before quantitative publication claims.",
    ]
    (OUT / "parameter_uncertainty_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")

    print("="*78)
    print("STAGE 6 UNCERTAINTY PROPAGATION")
    print("="*78)
    print(f"Stage-5 baseline compressor/turbine       : {baseline['compressor_power_kW']:.3f} / {baseline['turbine_power_kW']:.3f} kW")
    print(f"Initial samples requested                 : {N_SAMPLES}")
    print(f"Initial samples valid                     : {len(valid_initial)}")
    print(f"Initial samples invalid/out-of-map        : {N_SAMPLES-len(valid_initial)}")
    print(f"Transient runs requested                  : {len(dynamic_indices)}")
    print(f"Transient runs valid                      : {len(valid_transient)}")
    print(f"Transient horizon                         : {TRANSIENT_HORIZON_S:.2f} s")
    print("\nINITIAL ENSEMBLE (q05 / median / q95; scenario quantiles)")
    for metric, stats in summary["initial_ensemble_quantiles"].items():
        print(f"{metric:44s}: {stats['q05_ensemble']:.6g} / {stats['median_ensemble']:.6g} / {stats['q95_ensemble']:.6g}")
    print("\nTRANSIENT ENSEMBLE (q05 / median / q95; scenario quantiles)")
    for metric, stats in summary["transient_ensemble_quantiles"].items():
        print(f"{metric:44s}: {stats['q05_ensemble']:.6g} / {stats['median_ensemble']:.6g} / {stats['q95_ensemble']:.6g}")
    print(f"\nOutputs: {OUT}")
    print("Stage 6 physical validation                 : NOT ESTABLISHED")

if __name__ == "__main__":
    main()
