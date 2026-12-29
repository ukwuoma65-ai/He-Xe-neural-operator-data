#!/usr/bin/env python3
"""
Stage 8D: validation-only generalization and predictive-accuracy audit.

Uses the Stage 8C-selected Conditional FNO checkpoint and the Stage 8A
normalized dataset. This stage does NOT retrain the model and does NOT
evaluate the already-exposed test split. It performs a detailed analysis
on the validation trajectories only, grouped by forcing profile and
scenario origin using Stage 7E metadata.

Outputs:
  surrogate_data/generalization_assessment/
    generalization_report.json
    validation_trajectory_metrics.csv
    validation_state_metrics.csv
    validation_time_window_metrics.csv

Interpretation is limited to interpolation/generalization within the
Stage 7E sampled parameter and forcing domain. It is not physical
validation, out-of-domain extrapolation, uncertainty calibration, or
safety certification.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "surrogate_data" / "normalized_surrogate_dataset.npz"
PARAM_FILE = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "scenario_parameters.csv"
STAGE8C_FILE = HERE / "surrogate_model_training_comparison.py"
CHECKPOINT = HERE / "surrogate_data" / "model_comparison" / "conditional_fno.pt"
OUT_DIR = HERE / "surrogate_data" / "generalization_assessment"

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

def load_stage8c_module(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage 8C source file: {path}")
    spec = importlib.util.spec_from_file_location("stage8c_models", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def read_metadata(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage 7E scenario metadata: {path}")
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sid = str(row["sample_id"])
            if sid in out:
                raise RuntimeError(f"Duplicate sample_id in Stage 7E metadata: {sid}")
            out[sid] = {
                "forcing_profile": row.get("forcing_profile", "unknown"),
                "scenario_origin": row.get("scenario_origin", "unknown"),
                "split": row.get("split", "unknown"),
            }
    return out

def safe_rmse(err):
    return float(np.sqrt(np.mean(np.square(err)))) if len(err) else float("nan")

def summarize_errors(pred, truth):
    e = pred - truth
    return {
        "rmse": safe_rmse(e),
        "mae": float(np.mean(np.abs(e))) if e.size else float("nan"),
        "max_abs_error": float(np.max(np.abs(e))) if e.size else float("nan"),
        "bias": float(np.mean(e)) if e.size else float("nan"),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    for p in (DATA_FILE, PARAM_FILE, STAGE8C_FILE, CHECKPOINT):
        if not p.exists():
            raise FileNotFoundError(f"Required Stage 8D input missing: {p}")

    z = np.load(DATA_FILE, allow_pickle=False)
    X, Y, M = z["X"], z["Y"], z["mask"].astype(bool)
    splits = z["split"].astype(str)
    ids = z["sample_id"].astype(str)
    times = z["time"]
    if X.ndim != 3 or Y.ndim != 3 or M.shape != X.shape[:2]:
        raise ValueError("Stage 8A dataset dimensions are inconsistent")
    if X.shape[-1] != 52 or Y.shape[-1] != 19:
        raise ValueError(f"Expected 52 inputs and 19 targets; got {X.shape[-1]} and {Y.shape[-1]}")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("Duplicate scenario IDs in Stage 8A dataset")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise ValueError("Non-finite values in normalized Stage 8A arrays")
    val_idx = np.where(splits == "validation")[0]
    if len(val_idx) == 0:
        raise ValueError("No validation trajectories found")
    metadata = read_metadata(PARAM_FILE)
    missing = [str(ids[i]) for i in val_idx if str(ids[i]) not in metadata]
    if missing:
        raise ValueError(f"Validation IDs absent from Stage 7E metadata: {missing[:10]}")
    # Ensure the metadata split agrees with the immutable Stage 8A split.
    mismatches = [str(ids[i]) for i in val_idx
                  if metadata[str(ids[i])]["split"] != "validation"]
    if mismatches:
        raise RuntimeError(f"Split mismatch between Stage 8A and Stage 7E metadata: {mismatches[:10]}")

    mod = load_stage8c_module(STAGE8C_FILE)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    model = mod.ConditionalFNO(X.shape[-1] + 1, Y.shape[-1])
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()

    # Validation only. The previously exposed test split is deliberately not loaded.
    trajectory_rows, state_rows, time_rows = [], [], []
    all_p, all_y, all_mask = [], [], []
    with torch.no_grad():
        for start in range(0, len(val_idx), args.batch_size):
            batch_ids = val_idx[start:start + args.batch_size]
            xb = torch.from_numpy(X[batch_ids]).to(device)
            yb = torch.from_numpy(Y[batch_ids]).cpu().numpy()
            mb = torch.from_numpy(M[batch_ids]).to(device)
            pred = model(mod.add_mask_channel(xb, mb), mb).cpu().numpy()
            all_p.append(pred)
            all_y.append(yb)
            all_mask.append(M[batch_ids])

    P = np.concatenate(all_p, axis=0)
    T = np.concatenate(all_y, axis=0)
    VM = np.concatenate(all_mask, axis=0)
    mu, sd = z["y_mean"], z["y_std"]
    Pphys = P * sd[None, None, :] + mu[None, None, :]
    Tphys = T * sd[None, None, :] + mu[None, None, :]

    # Overall validation metrics in normalized and original units.
    norm_err = (P - T)[VM]
    report = {
        "stage": "8D validation-only generalization and predictive-accuracy audit",
        "dataset": {"total_scenarios": int(len(ids)), "validation_scenarios": int(len(val_idx)),
                    "validation_valid_time_rows": int(VM.sum())},
        "model": "Stage 8C selected conditional FNO",
        "checkpoint": str(CHECKPOINT),
        "evaluation_split": "validation only; test split deliberately not re-evaluated",
        "overall_normalized_mse": float(np.mean(norm_err ** 2)),
        "overall_original_unit_metrics": {},
        "group_metrics": {"forcing_profile": {}, "scenario_origin": {}},
        "limitations": [
            "Validation diagnostics only; the Stage 8C test split has already been inspected and is not re-evaluated here.",
            "Scenario sampling is within the Stage 7E empirical parameter domain; this is not a true extrapolation test.",
            "The reference trajectories are generated by the reduced-order File 74 model, not experimental plant measurements.",
            "The 26 kW boundary discrepancy remains recorded but unallocated.",
            "No predictive uncertainty calibration, physical validation, or safety certification is established."
        ]
    }

    def append_group(group_type, group_name, indices):
        if not indices:
            return
        p, y, m = Pphys[indices], Tphys[indices], VM[indices]
        d = {}
        for j, nm in enumerate(STATE_NAMES):
            e = (p[:, :, j] - y[:, :, j])[m]
            d[nm] = summarize_errors(e, np.zeros_like(e))
        report["group_metrics"][group_type][group_name] = {
            "scenario_count": len(indices),
            "valid_time_rows": int(m.sum()),
            "normalized_mse": float(np.mean(((P[indices]-T[indices])[m])**2)),
            "state_metrics": d,
        }

    for j, nm in enumerate(STATE_NAMES):
        e = (Pphys[:, :, j] - Tphys[:, :, j])[VM]
        state_rows.append({"state": nm, **summarize_errors(e, np.zeros_like(e))})
        report["overall_original_unit_metrics"][nm] = state_rows[-1]

    # Per-trajectory diagnostics, with original-unit state RMSEs.
    for k, source_i in enumerate(val_idx):
        sid = str(ids[source_i])
        md = metadata[sid]
        m = VM[k]
        ne = (P[k] - T[k])[m]
        row = {
            "sample_id": sid,
            "forcing_profile": md["forcing_profile"],
            "scenario_origin": md["scenario_origin"],
            "valid_time_rows": int(m.sum()),
            "normalized_mse": float(np.mean(ne**2)),
            "normalized_rmse": float(np.sqrt(np.mean(ne**2))),
        }
        for j, nm in enumerate(STATE_NAMES):
            e = (Pphys[k, :, j] - Tphys[k, :, j])[m]
            row[f"rmse_{nm}"] = safe_rmse(e)
        trajectory_rows.append(row)

    for group_type in ("forcing_profile", "scenario_origin"):
        labels = sorted(set(metadata[str(ids[i])][group_type] for i in val_idx))
        for label in labels:
            local = [k for k, i in enumerate(val_idx)
                     if metadata[str(ids[i])][group_type] == label]
            append_group(group_type, label, local)

    # Horizon diagnostics in 1-second bins, using actual physical timestamps.
    for lo in np.arange(0.0, 5.0, 1.0):
        hi = lo + 1.0
        vals = []
        for k, source_i in enumerate(val_idx):
            valid = VM[k] & (times[source_i] >= lo) & (times[source_i] < hi + 1e-9)
            if np.any(valid):
                vals.extend((P[k] - T[k])[valid].reshape(-1).tolist())
        if vals:
            time_rows.append({
                "time_window_s": f"{lo:.0f}-{hi:.0f}",
                "valid_time_rows": int(len(vals) / Y.shape[-1]),
                "normalized_rmse": float(np.sqrt(np.mean(np.square(vals)))),
                "normalized_mae": float(np.mean(np.abs(vals))),
            })

    trajectory_rows.sort(key=lambda r: r["normalized_mse"], reverse=True)
    report["worst_validation_trajectories"] = [
        {k: v for k, v in r.items() if not k.startswith("rmse_")}
        for r in trajectory_rows[:10]
    ]
    report["best_validation_trajectory"] = (
        {k: v for k, v in trajectory_rows[-1].items() if not k.startswith("rmse_")}
        if trajectory_rows else None
    )
    report["time_window_metrics"] = time_rows
    report["interpretation"] = (
        "Use subgroup and time-window errors to identify weak transient regimes and states. "
        "Do not interpret low surrogate error as evidence that the underlying plant model is physically correct."
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "generalization_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for name, rows in (
        ("validation_trajectory_metrics.csv", trajectory_rows),
        ("validation_state_metrics.csv", state_rows),
        ("validation_time_window_metrics.csv", time_rows),
    ):
        if rows:
            with (OUT_DIR / name).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    print("=" * 72)
    print("STAGE 8D: VALIDATION-ONLY GENERALIZATION AUDIT")
    print("=" * 72)
    print(f"Validation scenarios: {len(val_idx)} | valid rows: {int(VM.sum())}")
    print(f"Overall normalized MSE: {report['overall_normalized_mse']:.8g}")
    print("Forcing-profile groups:")
    for k, v in report["group_metrics"]["forcing_profile"].items():
        print(f"  {k}: n={v['scenario_count']}, normalized MSE={v['normalized_mse']:.8g}")
    print("Scenario-origin groups:")
    for k, v in report["group_metrics"]["scenario_origin"].items():
        print(f"  {k}: n={v['scenario_count']}, normalized MSE={v['normalized_mse']:.8g}")
    print("Worst validation scenarios:")
    for r in report["worst_validation_trajectories"][:5]:
        print(f"  {r['sample_id']}: {r['forcing_profile']} | {r['scenario_origin']} | "
              f"MSE={r['normalized_mse']:.7g}")
    print(f"Outputs: {OUT_DIR}")
    print("STAGE 8D DIAGNOSTIC COMPLETE")
    print("Validation diagnostics only; no test-set re-evaluation or physical/safety claim.")

if __name__ == "__main__":
    main()
