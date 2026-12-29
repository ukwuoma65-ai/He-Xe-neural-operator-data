#!/usr/bin/env python3
"""
Stage 8E: validation-calibrated predictive intervals with explicit model-discrepancy ledger.

This implementation:
- loads the existing Stage 8C Conditional FNO checkpoint without modifying it;
- loads the existing Stage 8A dataset without modifying it;
- uses validation trajectories only (never re-evaluates the exposed test split);
- constructs state-specific, horizon-bin-specific empirical prediction intervals;
- uses trajectory-level maximum absolute residual scores within each state/time bin;
- reports finite-sample 90% and 95% calibration quantiles and empirical coverage;
- keeps surrogate residual uncertainty separate from the unresolved physical-model discrepancy.

Important: because the validation set was already used for architecture selection and Stage 8D,
these are retrospective validation-calibrated intervals, NOT independent conformal guarantees.
The 26 kW plant-model energy-balance discrepancy is not numerically allocated because its
physical origin and state-wise propagation are not established. It is recorded separately,
not hidden inside statistical intervals.

Run from the project root:
    python trajectory_prediction_uncertainty.py

Optional:
    python trajectory_prediction_uncertainty.py --device cpu
"""
from __future__ import annotations
import argparse, importlib.util, json, math, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "surrogate_data" / "normalized_surrogate_dataset.npz"
STAGE8C_FILE = HERE / "surrogate_model_training_comparison.py"
CHECKPOINT = HERE / "surrogate_data" / "model_comparison" / "conditional_fno.pt"
OUT_DIR = HERE / "surrogate_data" / "trajectory_prediction_uncertainty"
STATE_NAMES = [
    "reactor_power_state",
    "delayed_precursor_group_1",
    "delayed_precursor_group_2",
    "delayed_precursor_group_3",
    "delayed_precursor_group_4",
    "delayed_precursor_group_5",
    "delayed_precursor_group_6",
    "fuel_temperature_K",
    "block_temperature_1_K",
    "block_temperature_2_K",
    "block_temperature_3_K",
    "core_outlet_temperature_K",
    "shaft_speed_rad_s",
    "recuperator_wall_1_K",
    "recuperator_wall_2_K",
    "recuperator_wall_3_K",
    "radiator_temperature_K",
    "generator_electrical_power_W",
    "cycle_mass_flow_kg_s",
]
TIME_EDGES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.000001]
ALPHAS = [0.10, 0.05]

def load_stage8c(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage 8C model source: {path}")
    spec = importlib.util.spec_from_file_location("stage8c_uncertainty_model", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def finite_sample_quantile(scores, alpha):
    """Split-conformal finite-sample order statistic, without interpolation."""
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return None
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf")
    return float(np.sort(s)[rank - 1])

def fmt(x):
    if x is None:
        return None
    if not np.isfinite(x):
        return "unbounded_insufficient_calibration_samples"
    return float(x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    for path in (DATA_FILE, STAGE8C_FILE, CHECKPOINT):
        if not path.exists():
            raise FileNotFoundError(f"Required Stage 8E input missing: {path}")

    z = np.load(DATA_FILE, allow_pickle=False)
    required = {"X", "Y", "mask", "split", "sample_id", "time", "y_mean", "y_std"}
    missing = sorted(required.difference(z.files))
    if missing:
        raise ValueError(f"Stage 8A dataset missing required arrays: {missing}")
    X = z["X"].astype(np.float32)
    Y = z["Y"].astype(np.float32)
    M = z["mask"].astype(bool)
    splits = z["split"].astype(str)
    ids = z["sample_id"].astype(str)
    times = z["time"].astype(float)
    y_mean = np.asarray(z["y_mean"], dtype=float)
    y_std = np.asarray(z["y_std"], dtype=float)

    if X.ndim != 3 or Y.ndim != 3 or M.shape != X.shape[:2]:
        raise ValueError("Stage 8A X/Y/mask dimensions are inconsistent")
    if X.shape[-1] != 52 or Y.shape[-1] != 19 or Y.shape[-1] != len(STATE_NAMES):
        raise ValueError("Unexpected Stage 8A feature/target dimensions; expected 52 inputs and 19 targets")
    if times.shape != M.shape:
        raise ValueError("Stage 8A physical time array does not match mask shape")
    if y_mean.shape != (19,) or y_std.shape != (19,) or np.any(y_std <= 0):
        raise ValueError("Invalid Stage 8A target normalization statistics")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("Scenario IDs are not unique")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise ValueError("Non-finite values in Stage 8A normalized arrays")

    val_idx = np.where(splits == "validation")[0]
    if len(val_idx) < 2:
        raise ValueError("At least two validation trajectories are required")
    if np.any(splits[val_idx] != "validation"):
        raise RuntimeError("Validation split isolation failure")

    mod = load_stage8c(STAGE8C_FILE)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    model = mod.ConditionalFNO(X.shape[-1] + 1, Y.shape[-1])
    try:
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    preds, truths = [], []
    with torch.no_grad():
        for start in range(0, len(val_idx), args.batch_size):
            ix = val_idx[start:start + args.batch_size]
            xb = torch.from_numpy(X[ix]).to(device)
            mb = torch.from_numpy(M[ix]).to(device)
            pred = model(mod.model_input(xb, mb), mb)
            preds.append(pred.cpu().numpy())
            truths.append(Y[ix])
    Pn = np.concatenate(preds, axis=0)
    Yn = np.concatenate(truths, axis=0)
    Vm = M[val_idx]
    # Convert normalized predictions and reference trajectories to physical units.
    P = Pn * y_std[None, None, :] + y_mean[None, None, :]
    T = Yn * y_std[None, None, :] + y_mean[None, None, :]
    residual = P - T

    # Per-scenario, per-state, per-horizon-bin maximum absolute residual.
    # Each scenario contributes at most one calibration score per state/bin.
    records = {}
    for j, state_name in enumerate(STATE_NAMES):
        records[state_name] = {}
        for b in range(len(TIME_EDGES) - 1):
            lo, hi = TIME_EDGES[b], TIME_EDGES[b + 1]
            scores, scenario_ids = [], []
            for k, original_i in enumerate(val_idx):
                valid = Vm[k] & (times[original_i] >= lo) & (times[original_i] < hi)
                if np.any(valid):
                    scores.append(float(np.max(np.abs(residual[k, valid, j]))))
                    scenario_ids.append(str(ids[original_i]))
            q = {}
            for alpha in ALPHAS:
                q[f"{int((1-alpha)*100)}"] = finite_sample_quantile(scores, alpha)
            # Empirical marginal coverage across all valid points in the bin.
            abs_errors = []
            for k, original_i in enumerate(val_idx):
                valid = Vm[k] & (times[original_i] >= lo) & (times[original_i] < hi)
                if np.any(valid):
                    abs_errors.extend(np.abs(residual[k, valid, j]).tolist())
            coverage = {}
            for alpha in ALPHAS:
                qq = q[f"{int((1-alpha)*100)}"]
                coverage[f"{int((1-alpha)*100)}"] = (
                    None if qq is None or not np.isfinite(qq)
                    else float(np.mean(np.asarray(abs_errors) <= qq))
                )
            records[state_name][f"{lo:g}-{min(hi,5.0):g}s"] = {
                "calibration_scenarios": len(scores),
                "calibration_score": "per-trajectory maximum absolute residual within this state/time bin",
                "interval_half_width_physical_units": {k: fmt(v) for k, v in q.items()},
                "empirical_pointwise_coverage_on_same_validation_data": coverage,
                "note": "Retrospective calibration; same validation trajectories were previously used in model selection/diagnostics."
            }

    # Aggregate state-level summaries; widths are reported in each state's physical units.
    state_summary = {}
    for state_name, bins in records.items():
        widths90, widths95, ns = [], [], []
        for item in bins.values():
            w90 = item["interval_half_width_physical_units"]["90"]
            w95 = item["interval_half_width_physical_units"]["95"]
            if isinstance(w90, (float, int)) and np.isfinite(w90): widths90.append(w90)
            if isinstance(w95, (float, int)) and np.isfinite(w95): widths95.append(w95)
            ns.append(item["calibration_scenarios"])
        state_summary[state_name] = {
            "minimum_calibration_scenarios_across_bins": int(min(ns)) if ns else 0,
            "median_90pct_half_width_across_time_bins": float(np.median(widths90)) if widths90 else None,
            "median_95pct_half_width_across_time_bins": float(np.median(widths95)) if widths95 else None,
            "maximum_95pct_half_width_across_time_bins": float(np.max(widths95)) if widths95 else None,
        }

    # Explicitly separate known structural discrepancy from statistical surrogate residuals.
    report = {
        "stage": "8E predictive uncertainty estimation and retrospective validation calibration",
        "status": "COMPUTATION_COMPLETE_WITH_EXPLICIT_LIMITATIONS",
        "model": "Existing Stage 8C Conditional FNO; checkpoint loaded unchanged",
        "dataset": "Existing Stage 8A dataset; loaded read-only",
        "evaluation_split": "validation only; test split not loaded or evaluated",
        "validation_scenarios": int(len(val_idx)),
        "validation_valid_time_rows": int(Vm.sum()),
        "target_states": STATE_NAMES,
        "calibration_method": {
            "method": "trajectory-level maximum absolute residual calibration",
            "grouping": "separate for each state and 1-second horizon bin",
            "nominal_levels": ["90%", "95%"],
            "quantile": "finite-sample order statistic ceil((n+1)*(1-alpha)); no interpolation",
            "interval_form": "prediction +/- calibrated half-width in original physical units",
            "dependence_unit": "scenario trajectory, not individual time point",
            "independent_guarantee": False,
            "reason": "Validation trajectories were previously used for architecture selection and Stage 8D diagnostics; this is retrospective calibration, not untouched conformal calibration."
        },
        "state_time_calibration": records,
        "state_summary": state_summary,
        "uncertainty_decomposition": {
            "surrogate_prediction_error": {
                "status": "empirically_calibrated_on_existing_validation_split",
                "description": "Conditional FNO residual uncertainty represented by state- and horizon-specific empirical interval half-widths."
            },
            "plant_model_form_discrepancy": {
                "status": "UNQUANTIFIED_AND_NOT_ABSORBED_IN_INTERVALS",
                "known_issue": "Previously identified approximately 26 kW integrated energy-balance boundary discrepancy remains unallocated.",
                "treatment": "Kept as a separate structural model-discrepancy ledger item. No arbitrary state-wise allocation, heat-transfer multiplier, or fabricated probability distribution is applied.",
                "consequence": "The intervals quantify surrogate-to-reference-model error only; they do not bound the true-plant prediction error."
            },
            "parameter_uncertainty": {
                "status": "represented_only_to_the_extent_encoded_in_stage8A_scenario_inputs",
                "description": "The Stage 8A uncertain inputs and sampled scenarios are propagated through the reference trajectories; this is not a complete posterior over all uncertain plant physics."
            }
        },
        "limitations": [
            "The validation split is small (36 scenarios) and previously used for model selection and diagnostics.",
            "The 95% finite-sample order statistic may be governed by the largest calibration score and is therefore conservative.",
            "No independent calibration set remains; nominal coverage is descriptive, not a formal independent guarantee.",
            "The 26 kW plant-model discrepancy is not numerically bounded or corrected.",
            "Reference trajectories come from the reduced-order File 74 model, not experimental plant measurements.",
            "These intervals are not safety limits and cannot certify MPC constraint satisfaction."
        ],
        "decision": {
            "stage8E_computation": "complete_if_script_finishes_without_error",
            "surrogate_status": "candidate_with_retrospective_uncertainty_bounds",
            "plant_model_status": "structural_discrepancy_remains_open",
            "MPC_use": "uncertainty information may inform research-stage robust MPC formulation, but must not be represented as validated plant-safety assurance"
        }
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "trajectory_uncertainty_report.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("=" * 74)
    print("STAGE 8E: PREDICTIVE UNCERTAINTY ESTIMATION")
    print("=" * 74)
    print("Model checkpoint              : Stage 8C Conditional FNO (unchanged)")
    print("Dataset                       : Stage 8A (read-only)")
    print(f"Validation scenarios          : {len(val_idx)}")
    print(f"Validation valid time rows    : {int(Vm.sum())}")
    print("Calibration                  : trajectory-max, state-specific, 1-s horizon bins")
    print("Nominal interval levels       : 90%, 95%")
    print("Independent calibration      : NO (validation previously used)")
    print("26 kW model discrepancy       : UNQUANTIFIED; kept separate")
    print("Test split evaluated          : NO")
    print(f"Evidence report               : {out}")
    print("STAGE 8E COMPUTATION COMPLETE")
    print("Intervals quantify surrogate-to-reference-model error, not true-plant error.")

if __name__ == "__main__":
    main()
