#!/usr/bin/env python3
"""
Stage 9D: shifted-window, reconditioning, and candidate-specific uncertainty assessment.

This is a diagnostic/validation stage. It does not retrain or overwrite the
Stage 9C checkpoint, Stage 8 data, File 74, or Stages 9A/9B interfaces.

The rolling forecasts are reconditioned from the File 74 reference state every
0.5 s. Five overlapping 5-s forecasts are evaluated per held-out Stage 7 test
scenario. A scenario-level split conformal diagnostic is then formed from
half of the held-out scenarios and assessed on the other half.

Two switched command histories are stress-tested on a small held-out subset.
They are deliberately outside the Stage 9C constant +/-2% perturbation pattern.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent
STAGE9C_SCRIPT = ROOT / "control_surrogate_architecture.py"
STAGE7_SCRIPT = ROOT / "transient_dataset_generation.py"
FILE74 = ROOT / "coupled_reactor_brayton_model.py"
STAGE7_TRAJ = ROOT / "transient_data" / "simulation_dataset_256_scenarios" / "simulated_transient_trajectories.csv"
STAGE7_PARAMS = ROOT / "transient_data" / "simulation_dataset_256_scenarios" / "scenario_parameters.csv"
STAGE8_DATA = ROOT / "surrogate_data" / "normalized_surrogate_dataset.npz"
STAGE8_MANIFEST = ROOT / "surrogate_data" / "surrogate_dataset_manifest.json"
CHECKPOINT = ROOT / "control_readiness" / "control_oriented_conditional_fno.pt"
REPORT_OUT = ROOT / "control_readiness" / "rolling_window_uncertainty_report.json"
METRICS_OUT = ROOT / "control_readiness" / "rolling_window_prediction_metrics.csv"

DT = 0.5
START_T = 0.5
REFERENCE_END_T = 7.5
WINDOW_HORIZON = 5.0
WINDOW_START_INDICES = range(5)  # starts at 0.5, 1.0, 1.5, 2.0, 2.5 s
LEADS = {"0.5s": 1, "1.0s": 2, "2.0s": 4, "5.0s": 10}
CONTROL_STRESS_SCENARIOS = 4
SEED = 20261202


def sha256(path: Path) -> str:
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(path)


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def scenario_numeric(row):
    out = dict(row)
    for k, v in list(out.items()):
        if k not in {
            "sample_id", "scenario_origin", "forcing_profile", "split",
            "legacy_multiplier_mapping", "legacy_multiplier_overlap_warning",
            "rated_equilibrium_status",
        }:
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                pass
    out["sample_id"] = str(out["sample_id"])
    return out


def command_scale(policy: str, t: float) -> float:
    """Dimensionless multiplicative generator-load command perturbation."""
    if policy == "baseline":
        return 0.0
    phase = max(0, int(math.floor((t - START_T + 1e-9) / DT)))
    if policy == "alternating_0p5s":
        return 0.02 if phase % 2 == 0 else -0.02
    if policy == "block_1s":
        return 0.02 if (phase // 2) % 2 == 0 else -0.02
    if policy == "constant_plus2":
        return 0.02
    if policy == "constant_minus2":
        return -0.02
    raise ValueError(f"Unknown command policy: {policy}")


def scenario_at_time(scenario, policy, t):
    s = dict(scenario)
    s["generator_load_W"] = float(scenario["generator_load_W"]) * (
        1.0 + command_scale(policy, t)
    )
    return s


def make_reference(stage7, plant_module, scenario, initial_state, policy):
    """Integrate File 74 from 0.5 to 7.5 s under the requested command history."""
    plant = stage7.make_plant(plant_module, scenario)
    y0 = np.asarray(initial_state, dtype=float)[:18].copy()
    if y0.shape != (18,) or not np.all(np.isfinite(y0)):
        raise ValueError("Invalid 18-state File 74 initial condition.")
    grid = np.arange(START_T, REFERENCE_END_T + 1e-9, DT)

    if policy == "baseline":
        def rhs(t, y):
            st = scenario_at_time(scenario, policy, float(t))
            fp, load = stage7.forcing(st, float(t) + 1e-10)
            return plant.derivatives(
                float(t), y,
                fission_power_multiplier=float(fp),
                generator_load_W=float(load),
            )[0]

        sol = solve_ivp(
            rhs, (START_T, REFERENCE_END_T), y0,
            t_eval=grid, method="BDF",
            rtol=1e-7, atol=1e-9, max_step=0.05,
        )
        if not sol.success or sol.y.shape[1] != len(grid):
            raise RuntimeError(f"File 74 BDF integration failed: {sol.message}")
        state_at_grid = sol.y.T
    else:
        # Restart BDF at each 0.5-s command update and at Stage 7 disturbance
        # boundaries. This avoids asking one implicit solve to step across
        # discontinuous generator-load commands.
        boundaries = set(float(t) for t in grid)
        for key in ("perturbation_onset_s", "perturbation_recovery_s"):
            event_t = float(scenario[key])
            if START_T < event_t < REFERENCE_END_T:
                boundaries.add(event_t)
        boundaries = sorted(boundaries)
        y = y0.copy()
        state_by_time = {float(START_T): y.copy()}
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            mid = 0.5 * (left + right)
            st_seg = scenario_at_time(scenario, policy, mid)
            def rhs_seg(t, q):
                fp, load = stage7.forcing(st_seg, float(t) + 1e-10)
                return plant.derivatives(
                    float(t), q,
                    fission_power_multiplier=float(fp),
                    generator_load_W=float(load),
                )[0]
            seg = solve_ivp(
                rhs_seg, (left, right), y, t_eval=[right], method="BDF",
                rtol=1e-7, atol=1e-9, max_step=0.05,
            )
            if not seg.success or seg.y.shape[1] != 1:
                raise RuntimeError(f"Segmented File 74 BDF failed: {seg.message}")
            y = seg.y[:, -1].copy()
            if any(abs(right - float(t)) < 1e-9 for t in grid):
                state_by_time[float(right)] = y.copy()
        state_at_grid = np.asarray([state_by_time[float(t)] for t in grid])

    records = []
    for j, t in enumerate(grid):
        st = scenario_at_time(scenario, policy, float(t))
        rec = stage7.checked_record(plant, st, float(t), state_at_grid[j])
        records.append([float(rec[n]) for n in stage9c.TARGET_NAMES])
    arr = np.asarray(records, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("Non-finite File 74 reference records.")
    return grid, arr


def predict_rolling_window(model, stage9c, payload, scenario, y_initial,
                           window_start, policy):
    static = np.asarray(
        [float(scenario[n]) for n in payload["static_inputs"]], dtype=float
    )
    rows = []
    for tau in np.arange(0.0, WINDOW_HORIZON + 1e-9, DT):
        absolute_t = float(window_start + tau)
        st = scenario_at_time(scenario, policy, absolute_t)
        fp, load = stage7.forcing(st, absolute_t + 1e-10)
        rows.append(np.concatenate([
            static, np.asarray(y_initial, dtype=float),
            [float(fp), float(load), float(tau)]
        ]))
    X = np.asarray(rows, dtype=float)
    x_mean = payload["x_mean"].cpu().numpy()
    x_std = payload["x_std"].cpu().numpy()
    y_mean = payload["y_mean"].cpu().numpy()
    y_std = payload["y_std"].cpu().numpy()
    xn = ((X - x_mean) / x_std).astype(np.float32)
    xb = torch.from_numpy(xn[None]).to(device)
    mask = torch.ones((1, len(rows)), dtype=torch.bool, device=device)
    with torch.no_grad():
        pred = model(stage9c.model_input(xb, mask), mask)[0].cpu().numpy()
    return pred.astype(float) * y_std + y_mean


def evaluate_scenario(stage7, plant_module, stage9c, model, payload,
                      scenario, initial_state, policy):
    grid, ref = make_reference(stage7, plant_module, scenario, initial_state, policy)
    rows = []
    for start_idx in WINDOW_START_INDICES:
        start_t = float(grid[start_idx])
        pred = predict_rolling_window(
            model, stage9c, payload, scenario, ref[start_idx], start_t, policy
        )
        for lead_name, lead_idx in LEADS.items():
            target_idx = start_idx + lead_idx
            if target_idx >= len(ref):
                continue
            for j, state_name in enumerate(stage9c.TARGET_NAMES):
                truth = float(ref[target_idx, j])
                estimate = float(pred[lead_idx, j])
                initial = float(ref[start_idx, j])
                rows.append({
                    "sample_id": str(scenario["sample_id"]),
                    "policy": policy,
                    "window_start_s": start_t,
                    "lead": lead_name,
                    "state": state_name,
                    "reference": truth,
                    "prediction": estimate,
                    "absolute_error": abs(estimate - truth),
                    "relative_error": abs(estimate - truth) / max(abs(truth), 1e-9),
                    "reference_change": truth - initial,
                    # Compare increments after anchoring the prediction to its
                    # own initial output. This isolates dynamic response fidelity.
                    "predicted_change": estimate - float(pred[0, j]),
                    "response_increment_relative_error": abs(
                        (estimate - float(pred[0, j])) - (truth - initial)
                    ) / max(abs(truth - initial), 1e-3 * abs(initial), 1e-9),
                    "direction_evaluable": bool(
                        abs(truth - initial) > max(1e-6 * abs(initial), 1e-9)
                    ),
                    "direction_match": bool(
                        np.sign(truth - initial) == np.sign(estimate - float(pred[0, j]))
                        and abs(truth - initial) > max(1e-6 * abs(initial), 1e-9)
                    ),
                })
    return rows


def conformal_quantile(scores, alpha):
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    if n < 5:
        return None
    rank = min(n, int(math.ceil((n + 1) * (1.0 - alpha))))
    return float(scores[rank - 1])


def summarize_metrics(rows):
    df = pd.DataFrame(rows)
    output = {}
    for lead in LEADS:
        output[lead] = {}
        for state in [
            "generator_electrical_power_W", "shaft_speed_rad_s",
            "fuel_temperature_K", "core_outlet_temperature_K",
        ]:
            sub = df[(df["lead"] == lead) & (df["state"] == state)]
            if len(sub) == 0:
                continue
            output[lead][state] = {
                "n_window_predictions": int(len(sub)),
                "median_state_value_relative_error": float(sub["relative_error"].median()),
                "median_response_increment_relative_error": float(
                    sub["response_increment_relative_error"].median()
                ),
                "mean_absolute_error": float(sub["absolute_error"].mean()),
                "rmse": float(np.sqrt(np.mean(sub["absolute_error"].to_numpy() ** 2))),
                "direction_evaluable_predictions": int(sub["direction_evaluable"].sum()),
                "direction_match_fraction": float(
                    sub.loc[sub["direction_evaluable"], "direction_match"].mean()
                ) if sub["direction_evaluable"].any() else None,
            }
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress-scenarios", type=int, default=CONTROL_STRESS_SCENARIOS)
    ap.add_argument("--max-test-scenarios", type=int, default=0,
                    help="Optional deterministic cap for a quick local smoke run; 0 uses all held-out test scenarios.")
    args = ap.parse_args()

    required = [
        STAGE9C_SCRIPT, STAGE7_SCRIPT, FILE74, STAGE7_TRAJ, STAGE7_PARAMS,
        STAGE8_DATA, STAGE8_MANIFEST, CHECKPOINT,
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required validation assets:\n" + "\n".join(missing))

    global stage7, device, stage9c
    stage9c = import_module(STAGE9C_SCRIPT, "stage9c_stage9d_validation")
    stage7 = import_module(STAGE7_SCRIPT, "stage7_stage9d_validation")
    plant_module = stage7.load_model()

    with np.load(STAGE8_DATA, allow_pickle=False) as z:
        split_map = {
            str(sid): str(split)
            for sid, split in zip(z["sample_id"].astype(str), z["split"].astype(str))
        }
    manifest = json.loads(STAGE8_MANIFEST.read_text(encoding="utf-8"))
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if payload.get("stage") != "9C" or payload.get("architecture") != "ConditionalFNO":
        raise RuntimeError("Uploaded checkpoint is not the accepted Stage 9C ConditionalFNO.")
    if len(payload["x_mean"]) != 52 or len(payload["y_mean"]) != 19:
        raise RuntimeError("Checkpoint normalization dimensions do not match the frozen schema.")
    if payload["targets"] != manifest["targets"]:
        raise RuntimeError("Checkpoint target ordering differs from Stage 8A.")
    if payload["static_inputs"] != manifest["static_inputs"]:
        raise RuntimeError("Checkpoint static-input ordering differs from Stage 8A.")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = stage9c.ConditionalFNO().to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    params_df = pd.read_csv(STAGE7_PARAMS)
    params_df["sample_id"] = params_df["sample_id"].astype(str)
    params_by_id = {
        str(r["sample_id"]): scenario_numeric(r)
        for r in params_df.to_dict("records")
    }
    traj = pd.read_csv(STAGE7_TRAJ)
    traj["sample_id"] = traj["sample_id"].astype(str)
    traj05 = traj[np.isclose(pd.to_numeric(traj["t_s"]), START_T)]
    state_by_id = {
        str(r["sample_id"]): np.asarray(
            [float(r[n]) for n in stage9c.TARGET_NAMES], dtype=float
        )
        for r in traj05.to_dict("records")
    }

    test_ids = sorted(
        sid for sid, split in split_map.items()
        if split == "test" and sid in params_by_id and sid in state_by_id
    )
    if args.max_test_scenarios > 0:
        test_ids = test_ids[:args.max_test_scenarios]
    if len(test_ids) < 16:
        raise RuntimeError(f"At least 16 held-out test scenarios are required; found {len(test_ids)}")

    # Deterministic scenario-level calibration/evaluation split.
    calibration_ids = test_ids[::2]
    evaluation_ids = test_ids[1::2]
    if min(len(calibration_ids), len(evaluation_ids)) < 8:
        raise RuntimeError("Too few scenarios for a meaningful internal split.")

    print("=" * 78)
    print("STAGE 9D - SHIFTED-WINDOW / UNCERTAINTY / CONTROL-HISTORY VALIDATION")
    print("=" * 78)
    print("Device:", device)
    print("Checkpoint SHA256:", sha256(CHECKPOINT))
    print("File 74 SHA256:", sha256(FILE74))
    print("Stage 7 test scenarios:", len(test_ids))
    print("Calibration/evaluation scenarios:", len(calibration_ids), "/", len(evaluation_ids))
    print("Reconditioning interval:", DT, "s; forecast horizon:", WINDOW_HORIZON, "s")
    print("Forecast window starts:", [START_T + i * DT for i in WINDOW_START_INDICES])
    print("Generating File 74 rolling references...", flush=True)

    start = time.time()
    baseline_rows = []
    failures = []
    for i, sid in enumerate(test_ids, 1):
        try:
            rows = evaluate_scenario(
                stage7, plant_module, stage9c, model, payload,
                params_by_id[sid], state_by_id[sid], "baseline"
            )
            baseline_rows.extend(rows)
        except Exception as exc:
            failures.append({
                "sample_id": sid, "policy": "baseline",
                "error_type": type(exc).__name__, "error": str(exc)[:500]
            })
        if i == 1 or i % 5 == 0 or i == len(test_ids):
            print(
                f"  baseline {i}/{len(test_ids)}; "
                f"success={len(set(r['sample_id'] for r in baseline_rows))}; "
                f"failed={len(failures)}; elapsed={(time.time()-start)/60:.1f} min",
                flush=True
            )

    successful_ids = sorted(set(r["sample_id"] for r in baseline_rows))
    # Quantify whether later reconditioned states remain inside the training
    # distribution of the 19 initial-state conditioning channels.
    shift_rows = traj[
        traj["sample_id"].astype(str).isin(successful_ids)
        & pd.to_numeric(traj["t_s"]).isin([0.5, 1.0, 1.5, 2.0, 2.5])
    ]
    conditioning_shift = {}
    init_mean = payload["x_mean"].cpu().numpy()[30:49]
    init_std = payload["x_std"].cpu().numpy()[30:49]
    for t_shift in [0.5, 1.0, 1.5, 2.0, 2.5]:
        ss = shift_rows[np.isclose(pd.to_numeric(shift_rows["t_s"]), t_shift)]
        zz = (ss[stage9c.TARGET_NAMES].to_numpy(dtype=float) - init_mean) / init_std
        az = np.abs(zz)
        conditioning_shift[str(t_shift)] = {
            "scenario_state_rows": int(len(ss)),
            "median_absolute_training_zscore": float(np.median(az)),
            "p95_absolute_training_zscore": float(np.percentile(az, 95)),
            "fraction_conditioning_features_beyond_3sigma": float(np.mean(az > 3.0)),
            "fraction_scenarios_with_any_conditioning_feature_beyond_3sigma": float(
                np.mean(np.any(az > 3.0, axis=1))
            ),
        }
    calibration_ids = [s for s in calibration_ids if s in successful_ids]
    evaluation_ids = [s for s in evaluation_ids if s in successful_ids]
    if min(len(calibration_ids), len(evaluation_ids)) < 8:
        raise RuntimeError(
            "Insufficient successful scenarios after File 74 screening: "
            + json.dumps({"calibration": len(calibration_ids), "evaluation": len(evaluation_ids),
                          "failures": failures})
        )

    # Scenario-level conformal calibration. For each lead/state, each scenario's
    # score is its maximum absolute error over all rolling windows.
    baseline_df = pd.DataFrame(baseline_rows)
    calibration = {}
    for lead in LEADS:
        calibration[lead] = {}
        for state in stage9c.TARGET_NAMES:
            sub = baseline_df[
                (baseline_df["lead"] == lead)
                & (baseline_df["state"] == state)
                & (baseline_df["sample_id"].isin(calibration_ids))
            ]
            scores = sub.groupby("sample_id")["absolute_error"].max().reindex(calibration_ids)
            q90 = conformal_quantile(scores.dropna().to_numpy(), 0.10)
            q95 = conformal_quantile(scores.dropna().to_numpy(), 0.05)
            eval_sub = baseline_df[
                (baseline_df["lead"] == lead)
                & (baseline_df["state"] == state)
                & (baseline_df["sample_id"].isin(evaluation_ids))
            ]
            eval_scores = eval_sub.groupby("sample_id")["absolute_error"].max()
            coverage90 = (
                float(np.mean(eval_scores.to_numpy() <= q90)) if q90 is not None and len(eval_scores) else None
            )
            coverage95 = (
                float(np.mean(eval_scores.to_numpy() <= q95)) if q95 is not None and len(eval_scores) else None
            )
            calibration[lead][state] = {
                "calibration_scenarios": int(scores.notna().sum()),
                "evaluation_scenarios": int(len(eval_scores)),
                "simultaneous_over_rolling_windows_q90_abs_error": q90,
                "simultaneous_over_rolling_windows_q95_abs_error": q95,
                "evaluation_scenario_coverage_at_90pct": coverage90,
                "evaluation_scenario_coverage_at_95pct": coverage95,
            }

    # Stress-test command histories not represented in the training perturbation
    # design. These are diagnostic OOD probes, not a hardware actuator test.
    stress_ids = evaluation_ids[:min(args.stress_scenarios, len(evaluation_ids))]
    stress_rows = []
    stress_failures = []
    for policy in ("alternating_0p5s", "block_1s"):
        for i, sid in enumerate(stress_ids, 1):
            try:
                stress_rows.extend(evaluate_scenario(
                    stage7, plant_module, stage9c, model, payload,
                    params_by_id[sid], state_by_id[sid], policy
                ))
            except Exception as exc:
                stress_failures.append({
                    "sample_id": sid, "policy": policy,
                    "error_type": type(exc).__name__, "error": str(exc)[:500]
                })
        print(
            f"  switched-history {policy}: "
            f"{len([r for r in stress_rows if r['policy']==policy])} rows; "
            f"failures={len([x for x in stress_failures if x['policy']==policy])}",
            flush=True
        )

    base_metrics = summarize_metrics(baseline_rows)
    stress_metrics = {}
    for policy in ("alternating_0p5s", "block_1s"):
        subset = [r for r in stress_rows if r["policy"] == policy]
        stress_metrics[policy] = summarize_metrics(subset) if subset else {}

    # Use the same existing Stage 9C response-gate limits as a diagnostic
    # reference, not as a new claim of physical safety or MPC certification.
    key_states = ["generator_electrical_power_W", "shaft_speed_rad_s"]
    gate_checks = {}
    for lead in ("0.5s", "5.0s"):
        lead_checks = {}
        for state in key_states:
            metric = base_metrics.get(lead, {}).get(state)
            lead_checks[state] = {
                "median_response_increment_relative_error_le_0p25": (
                    bool(metric["median_response_increment_relative_error"] <= 0.25)
                    if metric else False
                ),
                "direction_match_ge_0p95": (
                    bool(metric["direction_match_fraction"] >= 0.95) if metric else False
                ),
                "metrics": metric,
            }
        gate_checks[lead] = lead_checks

    shifted_window_pass = all(
        gate_checks[lead][state]["median_response_increment_relative_error_le_0p25"]
        and gate_checks[lead][state]["direction_match_ge_0p95"]
        for lead in ("0.5s", "5.0s")
        for state in key_states
    )
    report = {
        "stage": "9D",
        "status": (
            "SHIFTED_WINDOW_CONTROL_RESPONSE_GATE_PASSED"
            if shifted_window_pass else "SHIFTED_WINDOW_CONTROL_RESPONSE_GATE_FAILED"
        ),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "file74_sha256": sha256(FILE74),
        "stage7_script_sha256": sha256(STAGE7_SCRIPT),
        "stage9c_architecture_script_sha256": sha256(STAGE9C_SCRIPT),
        "device": str(device),
        "design": {
            "reference_solver": "File 74 BDF rtol=1e-7 atol=1e-9 max_step=0.05",
            "reconditioning_interval_s": DT,
            "prediction_horizon_s": WINDOW_HORIZON,
            "window_start_times_s": [START_T + i * DT for i in WINDOW_START_INDICES],
            "lead_times_s": list(LEADS.keys()),
            "heldout_stage7_test_scenarios": len(test_ids),
            "successful_baseline_scenarios": len(successful_ids),
            "calibration_scenarios": calibration_ids,
            "evaluation_scenarios": evaluation_ids,
            "stress_scenarios": stress_ids,
            "stress_policies": ["alternating_0p5s", "block_1s"],
            "uncertainty_method": "scenario-level split-conformal absolute residual quantiles; max score across rolling windows for each state/lead",
            "uncertainty_scope": "empirical internal calibration for the Stage 7 nominal forcing distribution; not a probabilistic plant-safety guarantee",
        },
        "baseline_rolling_metrics": base_metrics,
        "conditioning_distribution_shift": conditioning_shift,
        "scenario_level_uncertainty_calibration": calibration,
        "switched_control_history_metrics": stress_metrics,
        "diagnostic_gate_checks_against_existing_Stage9C_thresholds": gate_checks,
        "failures": failures,
        "switched_history_failures": stress_failures,
        "interpretation": {
            "reconditioning": "Each 5-s forecast is reinitialized from the corresponding File 74 state every 0.5 s. The absolute state fit and the response-increment fit are reported separately; control readiness is judged using response increments and direction, not absolute-state error alone. The conditioning_distribution_shift field quantifies how later states move away from the Stage 9C training initial-state distribution.",
            "switched_histories": "Alternating and 1-s block command changes are outside the Stage 9C constant +/-2% perturbation pattern. Results are OOD stress diagnostics.",
            "uncertainty": "Intervals are candidate-specific and scenario-level, but the available test split was previously used in the Stage 8C architecture benchmark. This is not independent external validation.",
            "physical_actuator": "Not established. The manipulated input remains a model-level total generator-load command; no generator/converter actuator, bus/dump split, or dump-heat rejection model is validated.",
            "safety": "No authoritative plant safety limits or safety guarantee are inferred from this validation.",
        },
        "decision": {
            "nominal_mpc_execution_authorized": False,
            "shifted_window_response_gate_passed": bool(shifted_window_pass),
            "reason": (
                "The shifted-window response-increment and direction criteria passed, but physical actuator and safety evidence remain separate gates."
                if shifted_window_pass else
                "Absolute state prediction may be accurate, but response-increment magnitude and/or direction fail the control-readiness criteria."
            ),
            "next_action": (
                "Proceed to bounded model-level control-interface assessment; do not claim physical actuator validation."
                if shifted_window_pass else
                "Expand training to include shifted initial states at successive 0.5-s control updates and piecewise generator-load command histories, then retrain once and repeat Stage 9D."
            ),
        },
        "elapsed_minutes": (time.time() - start) / 60.0,
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    all_rows = baseline_rows + stress_rows
    pd.DataFrame(all_rows).to_csv(METRICS_OUT, index=False)

    print("-" * 78)
    print("STAGE 9D RESULT")
    print("Successful baseline scenarios:", len(successful_ids), "/", len(test_ids))
    print("Calibration/evaluation split:", len(calibration_ids), "/", len(evaluation_ids))
    print("Baseline 0.5-s generator-power metrics:",
          base_metrics.get("0.5s", {}).get("generator_electrical_power_W"))
    print("Baseline 0.5-s shaft-speed metrics:",
          base_metrics.get("0.5s", {}).get("shaft_speed_rad_s"))
    print("Alternating-history 0.5-s generator-power metrics:",
          stress_metrics.get("alternating_0p5s", {}).get("0.5s", {}).get("generator_electrical_power_W"))
    print("Nominal MPC authorized: NO (review report first)")
    print("JSON report:", REPORT_OUT.relative_to(ROOT))
    print("CSV metrics:", METRICS_OUT.relative_to(ROOT))
    print("=" * 78)


if __name__ == "__main__":
    main()
