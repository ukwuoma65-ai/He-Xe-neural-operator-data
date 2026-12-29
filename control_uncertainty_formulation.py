#!/usr/bin/env python3
"""
Paper 2 / Stage 9B
Build an evidence-traceable uncertainty interface for Stage 9 MPC.

The script keeps three uncertainty sources separate:
  A. Conditional-FNO residual intervals from Stage 8E (retrospective only);
  B. joint sampled static-parameter scenarios from Stage 7 (design-domain samples,
     not a calibrated probability distribution);
  C. the known 26 kW unallocated boundary discrepancy (state-wise propagation
     unknown; deliberately NOT converted into a random variable or state margin).

It does not modify File 74, Stage 8 datasets, the Stage 8C checkpoint, or Stage 9A.
It does not calculate safety limits or claim chance-constraint guarantees.

Run from the project folder:
    python control_uncertainty_formulation.py

Requires the Stage 9A output already created by control_problem_formulation.py.

Outputs:
    control_readiness/control_uncertainty_definition.json
    control_readiness/control_training_parameter_scenarios.csv
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE9A = HERE / "control_readiness" / "control_problem_definition.json"
STAGE8_MANIFEST = HERE / "surrogate_data" / "surrogate_dataset_manifest.json"
STAGE8E = HERE / "surrogate_data" / "trajectory_prediction_uncertainty" / "trajectory_uncertainty_report.json"
STAGE7_PARAMS = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "scenario_parameters.csv"
STAGE7_MANIFEST = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "simulation_dataset_manifest.json"
STAGE6_SUMMARY = HERE / "parameter_uncertainty" / "parameter_uncertainty_summary.json"
STAGE6_LIMITS = HERE / "operating_limits.json"
STAGE9C_REPORT = HERE / "control_readiness" / "control_surrogate_training_report.json"
STAGE9C_CHECKPOINT = HERE / "control_readiness" / "control_oriented_conditional_fno.pt"

OUT_DIR = HERE / "control_readiness"
OUT_JSON = OUT_DIR / "control_uncertainty_definition.json"
OUT_CSV = OUT_DIR / "control_training_parameter_scenarios.csv"

EXPECTED_BINS = ["0-1s", "1-2s", "2-3s", "3-4s", "4-5s"]
EXPECTED_LEVELS = ["90", "95"]
EXPECTED_TARGET_COUNT = 19
EXPECTED_PARAMETER_SPLIT = "train"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(path)


def finite_float(value, label):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite value for {label}: {value}")
    return x


def main() -> None:
    required = [STAGE9A, STAGE8_MANIFEST, STAGE8E, STAGE7_PARAMS,
                STAGE7_MANIFEST, STAGE6_SUMMARY, STAGE6_LIMITS]
    missing = [str(p.relative_to(HERE)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Stage 9B prerequisites. Run Stage 9A first and preserve the frozen files:\n  "
            + "\n  ".join(missing)
        )

    if not STAGE9C_REPORT.exists() or not STAGE9C_CHECKPOINT.exists():
        raise FileNotFoundError("Stage9C candidate report/checkpoint is required for control-specific uncertainty binding")
    a9 = read_json(STAGE9A)
    r9c = read_json(STAGE9C_REPORT)
    binding = a9.get("stage9C_promoted_surrogate", {})
    if (r9c.get("status") != "CONTROL_ORIENTED_CANDIDATE_ACCEPTED"
        or not r9c.get("heldout_control_response_gate", {}).get("accepted", False)
        or binding.get("report_sha256") != sha256(STAGE9C_REPORT)
        or binding.get("checkpoint_sha256") != sha256(STAGE9C_CHECKPOINT)):
        raise RuntimeError("Stage9A/Stage9B/Stage9C promoted-surrogate integrity mismatch")

    manifest8 = read_json(STAGE8_MANIFEST)
    e8 = read_json(STAGE8E)
    m7 = read_json(STAGE7_MANIFEST)
    s6 = read_json(STAGE6_SUMMARY)
    limits = read_json(STAGE6_LIMITS)

    if (a9.get("stage") != "9A"
            or a9.get("status") != "MPC_INTERFACE_DEFINED_WITH_EXPLICIT_EVIDENCE_LIMITS"
            or a9.get("interface_version") != 2
            or a9.get("control_formulation_decision") != "GENERATOR_SIDE_MODEL_LEVEL_CANDIDATE_SURROGATE_GATE_PASSED_PHYSICAL_ACTUATOR_PENDING"):
        raise RuntimeError("Run the revised Stage 9A formulation before revised Stage 9B.")
    if e8.get("status") != "COMPUTATION_COMPLETE_WITH_EXPLICIT_LIMITATIONS":
        raise RuntimeError("Stage 8E evidence status differs from the handover.")
    if e8.get("evaluation_split") != "validation only; test split not loaded or evaluated":
        raise RuntimeError("Stage 8E split provenance differs from the handover.")
    if e8.get("calibration_method", {}).get("independent_guarantee") is not False:
        raise RuntimeError("Stage 8E guarantee flag changed; review evidence before proceeding.")

    target_states = e8.get("target_states", [])
    if len(target_states) != EXPECTED_TARGET_COUNT or target_states != manifest8.get("targets"):
        raise RuntimeError("Stage 8E target ordering does not match the Stage 8A manifest.")

    # A. Surrogate residual uncertainty: preserve every state x horizon-bin width.
    calibration = e8.get("state_time_calibration", {})
    if set(calibration) != set(target_states):
        raise RuntimeError("Stage 8E state-time calibration does not cover exactly the 19 target states.")

    residual_table = {}
    for state in target_states:
        bins = calibration[state]
        if set(bins) != set(EXPECTED_BINS):
            raise RuntimeError(f"Unexpected or incomplete Stage 8E horizon bins for {state}: {list(bins)}")
        residual_table[state] = {}
        for bin_name in EXPECTED_BINS:
            entry = bins[bin_name]
            widths = entry.get("interval_half_width_physical_units", {})
            if not all(level in widths for level in EXPECTED_LEVELS):
                raise RuntimeError(f"Missing 90/95 interval width for {state}, {bin_name}")
            w90 = finite_float(widths["90"], f"{state}/{bin_name}/90")
            w95 = finite_float(widths["95"], f"{state}/{bin_name}/95")
            if w90 < 0 or w95 < 0:
                raise RuntimeError(f"Negative interval width for {state}, {bin_name}")
            residual_table[state][bin_name] = {
                "calibration_scenarios": int(entry["calibration_scenarios"]),
                "half_width_90_physical_units": w90,
                "half_width_95_physical_units": w95,
                "same_validation_empirical_coverage_90": entry.get(
                    "empirical_pointwise_coverage_on_same_validation_data", {}).get("90"),
                "same_validation_empirical_coverage_95": entry.get(
                    "empirical_pointwise_coverage_on_same_validation_data", {}).get("95"),
                "interpretation": "retrospective surrogate-to-File-74 residual interval; not true-plant uncertainty or a safety margin"
            }

    # B. Parameter uncertainty: retain observed joint TRAIN parameter rows.
    # The Stage 7 CSV's training rows are used to preserve correlations. No
    # independent marginal resampling or invented probability law is applied.
    parameter_names = manifest8.get("static_inputs", [])
    if not parameter_names:
        raise RuntimeError("Stage 8A manifest has no static_inputs list.")
    params = pd.read_csv(STAGE7_PARAMS)
    if "split" not in params.columns:
        raise RuntimeError("Stage 7 parameter table has no split column.")
    missing_columns = [c for c in parameter_names if c not in params.columns]
    if missing_columns:
        raise RuntimeError("Stage 7 parameter table missing static inputs: " + ", ".join(missing_columns))

    train = params.loc[params["split"].astype(str).str.lower() == EXPECTED_PARAMETER_SPLIT,
                       ["sample_id"] + parameter_names].copy()
    if train.empty:
        raise RuntimeError("No Stage 7 training parameter scenarios found.")
    for c in parameter_names:
        train[c] = pd.to_numeric(train[c], errors="coerce")
    if not np.isfinite(train[parameter_names].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite static parameter values in Stage 7 training rows.")

    # Stable, traceable export of the joint scenario matrix.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_CSV, index=False)

    parameter_summary = {}
    for c in parameter_names:
        values = train[c].to_numpy(dtype=float)
        parameter_summary[c] = {
            "min": float(np.min(values)),
            "q05": float(np.quantile(values, 0.05)),
            "median": float(np.median(values)),
            "q95": float(np.quantile(values, 0.95)),
            "max": float(np.max(values)),
            "units": "as encoded in Stage 7/8 input name and source table",
            "interpretation": "empirical training-scenario support; not a validated physical probability distribution or safety bound"
        }

    # Preserve flags on analyst-selected / overlapping proxies as recorded by Stage 7.
    proxy_warnings = []
    for col in ["legacy_multiplier_overlap_warning", "legacy_multiplier_mapping",
                "rated_equilibrium_status"]:
        if col in params.columns:
            vals = sorted({str(v) for v in params[col].dropna().unique()})
            if vals:
                proxy_warnings.append({"field": col, "observed_values": vals[:20]})

    # C. Structural discrepancy: known scalar bookkeeping term, unknown state-wise effect.
    discrepancy = {
        "known_unallocated_boundary_term_W": 26000.0,
        "equivalent_kW": 26.0,
        "evidence": "Stage 8A manifest records unallocated_boundary_term_W = 26000 W.",
        "physical_origin": "UNRESOLVED",
        "state_wise_mapping": "UNQUANTIFIED",
        "probability_distribution": None,
        "state_specific_bias_vector": None,
        "allowed_use_in_stage9": (
            "Carry as a separate structural-model discrepancy flag. Do not add it to the FNO residual "
            "intervals, convert it to Gaussian noise, allocate it among states, or use it as an arbitrary "
            "heat-transfer multiplier. If later sensitivity tests use assumed mappings, label each mapping "
            "as an explicit analyst-selected stress assumption, not measured uncertainty."
        )
    }

    # Guard against accidental claims of physical limits.
    numeric_limits = {
        k: v for k, v in limits.items()
        if k.endswith(("_max_K", "_min_rad_s", "_max_rad_s", "_max_kW", "_min_kW"))
        and v is not None
    }
    if numeric_limits:
        raise RuntimeError(
            "Operating-limit file contains newly populated values. They must be source/approval-verified "
            "before use; this Stage 9B script will not accept them automatically."
        )

    # Stage 6 ensemble method/provenance is descriptive context, not a second
    # probability distribution to stack on top of Stage 7 scenarios.
    parameter_provenance = {
        "stage7_parameter_table": str(STAGE7_PARAMS.relative_to(HERE)),
        "stage7_manifest": str(STAGE7_MANIFEST.relative_to(HERE)),
        "stage6_summary": str(STAGE6_SUMMARY.relative_to(HERE)),
        "stage6_method": s6.get("method"),
        "stage6_initial_samples_requested": s6.get("n_samples_requested"),
        "stage6_initial_samples_valid": s6.get("n_initial_valid"),
        "stage6_transient_samples_valid": s6.get("n_transient_valid"),
        "stage6_safety_limit_assessment": s6.get("safety_limit_assessment"),
        "stage7_split_used": EXPECTED_PARAMETER_SPLIT,
        "joint_training_scenario_count": int(len(train)),
        "parameter_columns": parameter_names,
        "joint_scenario_csv": str(OUT_CSV.relative_to(HERE)),
        "sampling_interpretation": (
            "Use complete rows as joint conditioning scenarios to preserve observed dependence. "
            "Do not independently sample each column or interpret row frequency as a calibrated posterior."
        ),
        "known_design caveat": (
            "Stage 7 scenarios inherit the documented Stage 6 screening/design assumptions. "
            "Some parameters are analyst-selected proxies and some may overlap; inspect the preserved "
            "warning fields before assigning physical uncertainty meaning."
        )
    }

    report = {
        "stage": "9B",
        "status": "UNCERTAINTY_INTERFACES_DEFINED_WITH_EXPLICIT_LIMITATIONS",
        "project": "HeXe_Space_Reactor_Risk_MPC",
        "interface_version": 2,
        "control_formulation_binding": {
            "candidate_input": "generator_load_command_W",
            "primary_output": "generator_electrical_power_W",
            "secondary_outputs": ["shaft_speed_rad_s", "fuel_temperature_K", "core_outlet_temperature_K"],
            "status": "NUMERIC_HELD_COMMAND_GATE_PASSED_PHYSICAL_ACTUATOR_AND_CANDIDATE_UNCERTAINTY_PENDING",
            "generator_control_surrogate_trained": True,
            "candidate_specific_uncertainty_calibrated": False,
            "promoted_stage9C_checkpoint_sha256": sha256(STAGE9C_CHECKPOINT),
            "stage9C_report_sha256": sha256(STAGE9C_REPORT),
            "test_data_used_in_stage9C_promotion_gate": True,
            "Stage8E_intervals_apply_to": "original Stage8C conditional FNO only",
            "Stage8E_intervals_transfer_to_current_stage9C_FNO": False,
            "generator_load_command_is": "provisional MODEL-LEVEL manipulated input; demand reference frozen independently",
            "no_certified_actuator_bounds": True,
            "no_certified_safety_bounds": True,
        },
        "frozen_inputs": {
            "stage9A_interface_sha256": sha256(STAGE9A),
            "stage9C_checkpoint_sha256": sha256(STAGE9C_CHECKPOINT),
            "stage9C_control_report_sha256": sha256(STAGE9C_REPORT),
            "stage8A_manifest_sha256": sha256(STAGE8_MANIFEST),
            "stage8E_report_sha256": sha256(STAGE8E),
            "stage7_parameter_table_sha256": sha256(STAGE7_PARAMS),
            "stage7_manifest_sha256": sha256(STAGE7_MANIFEST),
            "stage6_summary_sha256": sha256(STAGE6_SUMMARY),
        },
        "uncertainty_sources": {
            "A_surrogate_residual": {
                "status": "AVAILABLE_RETROSPECTIVE_ONLY",
                "source": str(STAGE8E.relative_to(HERE)),
                "calibration_method": e8.get("calibration_method"),
                "validation_scenarios": int(e8.get("validation_scenarios", 0)),
                "validation_rows": int(e8.get("validation_valid_time_rows", 0)),
                "state_order": target_states,
                "horizon_bins": EXPECTED_BINS,
                "intervals_by_state_and_bin": residual_table,
                "permitted_role": "HISTORICAL STAGE8C EVIDENCE ONLY. These widths MUST NOT tighten Stage9C constraints or be labelled calibrated for the retrained checkpoint.",
                "prohibited_interpretation": [
                    "independent conformal guarantee",
                    "true-plant prediction interval",
                    "certified safety margin",
                    "probability of constraint satisfaction"
                ]
            },
            "B_parameter_uncertainty": {
                "status": "JOINT_SCENARIO_SUPPORT_AVAILABLE_NOT_PROBABILITY_CALIBRATED",
                "provenance": parameter_provenance,
                "parameter_marginal_summary": parameter_summary,
                "stage7_proxy_warnings": proxy_warnings,
                "permitted_role": (
                    "Propagate the preserved joint parameter rows through the candidate prediction/control "
                    "workflow as design-domain scenarios."
                ),
                "prohibited_interpretation": [
                    "independent Gaussian parameter noise",
                    "independent resampling of marginal ranges",
                    "validated posterior distribution",
                    "plant safety limits"
                ]
            },
            "C_structural_model_discrepancy": {
                "status": "KNOWN_SCALAR_TERM_STATE_WISE_PROPAGATION_UNQUANTIFIED",
                **discrepancy
            }
        },
        "anti_double_counting_rules": [
            "Do not add Stage 8E residual half-widths to the parameter samples as if they were the same uncertainty source.",
            "Do not treat Stage 7 parameter scenario spread as an independent noise term on top of the same scenario-conditioned inputs.",
            "Do not absorb the 26 kW structural discrepancy into the Stage 8E residual intervals.",
            "Do not infer physical safety limits from Stage 7/8 trajectory extrema or uncertainty widths.",
            "Do not claim chance-constraint satisfaction from retrospective Stage 8E calibration."
        ],
        "stage9D_robustness_entry": {
            "nominal_case": "Frozen File 74 reference model and selected Conditional FNO at nominal scenario parameters.",
            "surrogate_error_case": "Candidate-specific Stage9C residuals NOT calibrated. Stage8E widths are historical baseline only and PROHIBITED as Stage9C model-error bands.",
            "parameter_case": "Evaluate complete joint Stage 7 training scenarios; preserve row-wise parameter dependence.",
            "structural_discrepancy_case": (
                "Keep separate. No numerical state-wise robust tightening is justified until a defensible "
                "mapping or explicitly labelled analyst-selected stress model is provided."
            ),
            "safety_constraint_status": "NO AUTHORITATIVE NUMERICAL PLANT SAFETY LIMITS ESTABLISHED",
            "chance_constraint_claims": "NOT PERMITTED",
            "closed_loop_claims": (
                "Conditional on the Stage 9C shifted-window/receding-horizon compatibility test."
            )
        },
        "stage9B_decision": {
            "pass": True,
            "decision": "PASS_WITH_EXPLICIT_RESEARCH_LIMITATIONS",
            "next_stage": "Conditional model-level nominal MPC research demonstration; require state-wise short-horizon validation and independent later controller evaluation.",
            "must_not_do": [
                "modify File 74",
                "retrain the Stage 8C Conditional FNO without a demonstrated reason",
                "repeat Stages 1-8 audits",
                "invent actuator hardware limits or plant safety limits",
                "collapse the three uncertainty sources into one variance or interval"
            ]
        }
    }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 78)
    print("STAGE 9B - UNCERTAINTY INTERFACE")
    print("=" * 78)
    print(f"Stage 8E residual states/bins       : {len(target_states)} states x {len(EXPECTED_BINS)} bins")
    print(f"Stage 8E calibration trajectories   : {e8.get('validation_scenarios')}")
    print(f"Stage 7 joint training scenarios    : {len(train)}")
    print(f"Stage 7 static parameter channels  : {len(parameter_names)}")
    print("Surrogate residual uncertainty     : RETROSPECTIVE; not certified")
    print("Parameter uncertainty              : JOINT SCENARIOS; not probability-calibrated")
    print("26 kW structural discrepancy       : SEPARATE; state-wise propagation unknown")
    print("Authoritative plant safety limits  : NOT ESTABLISHED")
    print("Chance-constraint guarantee        : NOT CLAIMED")
    print("Stage 9B decision                  : EVIDENCE PRESERVED; NEW FNO UNCERTAINTY PENDING")
    print("JSON output                        :", OUT_JSON.relative_to(HERE))
    print("Parameter scenario output          :", OUT_CSV.relative_to(HERE))
    print("=" * 78)


if __name__ == "__main__":
    main()
