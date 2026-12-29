#!/usr/bin/env python3
"""
Paper 2 / Stage 9A
Freeze Stage 8 evidence and define the research-stage MPC interface.

This script:
1) DOES NOT modify File 74, the Stage 8A dataset, or the Stage 8C checkpoint.
2) Verifies the frozen model/data/evidence assets and hashes.
3) Defines the MPC measured/estimated state vector, controlled outputs,
   manipulated control proxy, exogenous disturbance, prediction/control horizons,
   command-domain limits, surrogate-validity guards, and fallback policy.
4) Preserves the unresolved ~26 kW model-form discrepancy as a separate,
   unquantified structural discrepancy.
5) Explicitly records that authoritative plant safety limits are NOT established.
6) Flags the receding-horizon initial-state reconditioning issue for Stage 9C:
   the Conditional FNO was trained using trajectory t=0 states as initial-state
   conditioning, not arbitrary shifted/mid-transient initial states.

Run from the HeXe_Space_Reactor_Risk_MPC project folder:
    python control_problem_formulation.py

Output:
    control_readiness/control_problem_definition.json
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "control_readiness"
OUT_FILE = OUT_DIR / "control_problem_definition.json"

FILE74 = HERE / "coupled_reactor_brayton_model.py"
STAGE6_LIMITS = HERE / "operating_limits.json"
STAGE7_MANIFEST = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "simulation_dataset_manifest.json"
STAGE7_TRAJ = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "simulated_transient_trajectories.csv"
STAGE7_PARAMS = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "scenario_parameters.csv"
STAGE8_DATASET = HERE / "surrogate_data" / "normalized_surrogate_dataset.npz"
STAGE8_MANIFEST = HERE / "surrogate_data" / "surrogate_dataset_manifest.json"
STAGE8C_REPORT = HERE / "surrogate_data" / "model_comparison" / "surrogate_comparison_report.json"
STAGE8C_CHECKPOINT = HERE / "surrogate_data" / "model_comparison" / "conditional_fno.pt"
STAGE8D_REPORT = HERE / "surrogate_data" / "generalization_assessment" / "generalization_report.json"
STAGE8E_REPORT = HERE / "surrogate_data" / "trajectory_prediction_uncertainty" / "trajectory_uncertainty_report.json"
STAGE9C_REPORT = HERE / "control_readiness" / "control_surrogate_training_report.json"
STAGE9C_CHECKPOINT = HERE / "control_readiness" / "control_oriented_conditional_fno.pt"

REQUIRED = [
    FILE74,
    STAGE6_LIMITS,
    STAGE7_MANIFEST,
    STAGE7_TRAJ,
    STAGE7_PARAMS,
    STAGE8_DATASET,
    STAGE8_MANIFEST,
    STAGE8C_REPORT,
    STAGE8C_CHECKPOINT,
    STAGE8D_REPORT,
    STAGE8E_REPORT,
]

EXPECTED_TARGETS = [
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

EXPECTED_FORCING = [
    "fission_power_multiplier_command",
    "generator_load_command_W",
]


def sha256(path: Path) -> str:
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def finite_minmax(series: pd.Series) -> dict:
    a = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        raise ValueError(f"No finite values in {series.name}")
    return {"min": float(np.min(a)), "max": float(np.max(a))}


def table_ranges(df: pd.DataFrame, columns: list[str]) -> dict:
    out = {}
    for c in columns:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")
        out[c] = finite_minmax(df[c])
    return out


def assert_close(a: float, b: float, tol: float = 1e-12, label: str = "value") -> None:
    if not math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol):
        raise RuntimeError(f"{label} mismatch: {a} vs {b}")



def verify_plant_control_topology(file74: Path) -> dict:
    """Inspect frozen plant equations rather than assuming generator power is reactor-actuated."""
    import ast
    tree = ast.parse(file74.read_text(encoding="utf-8"))
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef)
                and n.name == "CoupledDynamicPlantModel"), None)
    if cls is None:
        raise RuntimeError("Frozen File 74 CoupledDynamicPlantModel class absent")
    method = next((n for n in cls.body if isinstance(n, ast.FunctionDef)
                   and n.name == "derivatives"), None)
    if method is None:
        raise RuntimeError("Frozen File 74 derivatives method absent")
    source = ast.unparse(method)
    # Fail closed if the physics contract changes; do not silently carry forward
    # an invalid control formulation or claim a new actuator by renaming a signal.
    required = (
        "Pgen_command =", "generator_load_W", "dPgen = (Pgen_command - Pgen) /",
        "domega =", "Pshaft_net", "Pgen_mech", "external_reactivity=external_reactivity",
        "fission_power_multiplier=fission_power_multiplier", "mdot_forced",
    )
    missing = [marker for marker in required if marker not in source]
    if missing:
        raise RuntimeError("Frozen plant control equations changed: " + repr(missing))
    return {
        "File74_sha256": sha256(file74),
        "generator_power_state_equation":
            "dPgen/dt = (generator_load_W - Pgen)/generator_time_constant_s",
        "generator_power_equation_direct_reactor_input": False,
        "generator_power_equation_direct_external_reactivity_input": False,
        "shaft_speed_state_equation":
            "domega/dt = (Pshaft_net - Pgen/generator_efficiency)/(shaft_inertia*omega)",
        "external_reactivity_input_enters": "reactor point kinetics; thermal/shaft pathway",
        "fission_power_multiplier_enters": "reactor fuel-heat source proxy, not reactor actuator",
        "mass_flow_override": "explicit override of coupled map/flow closure; not an established actuator",
        "generator_load_command": "exogenous generator electrical loading command; Pgen state tracks it directly",
        "interpretation": "Source-level model topology, not an independent physical validation or actuator specification",
    }


def main() -> None:
    missing = [str(p.relative_to(HERE)) for p in REQUIRED if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing Stage 9A prerequisites:\n  " + "\n  ".join(missing))

    stage6_limits = read_json(STAGE6_LIMITS)
    stage7_manifest = read_json(STAGE7_MANIFEST)
    stage8_manifest = read_json(STAGE8_MANIFEST)
    stage8c_report = read_json(STAGE8C_REPORT)
    stage8d_report = read_json(STAGE8D_REPORT)
    stage8e_report = read_json(STAGE8E_REPORT)

    # ------------------------------------------------------------------
    # Frozen-asset verification
    # ------------------------------------------------------------------
    hashes = {
        "file74_sha256": sha256(FILE74),
        "stage8A_dataset_sha256": sha256(STAGE8_DATASET),
        "stage8C_conditional_fno_checkpoint_sha256": sha256(STAGE8C_CHECKPOINT),
        "stage8E_uncertainty_report_sha256": sha256(STAGE8E_REPORT),
        "stage6_operating_limits_sha256": sha256(STAGE6_LIMITS),
        "stage7_production_manifest_sha256": sha256(STAGE7_MANIFEST),
    }

    expected_file74_hash = stage7_manifest.get("file74_sha256")
    if not expected_file74_hash:
        raise RuntimeError("Stage 7 manifest does not contain the File 74 hash.")
    if hashes["file74_sha256"] != expected_file74_hash:
        raise RuntimeError(
            "Frozen File 74 hash differs from the version used to generate Stage 7 data. "
            "Do not continue Stage 9 with a changed reference model."
        )

    z = np.load(STAGE8_DATASET, allow_pickle=False)
    required_npz = {
        "X", "Y", "mask", "sample_id", "split", "lengths",
        "x_mean", "x_std", "y_mean", "y_std",
    }
    if not required_npz.issubset(set(z.files)):
        raise RuntimeError(f"Stage 8A dataset missing arrays: {sorted(required_npz - set(z.files))}")

    X, Y, M = z["X"], z["Y"], z["mask"]
    if X.ndim != 3 or Y.ndim != 3 or M.shape != X.shape[:2]:
        raise RuntimeError("Stage 8A array dimensions are inconsistent.")
    if X.shape[-1] != 52 or Y.shape[-1] != 19:
        raise RuntimeError(f"Expected Stage 8A input/output dimensions 52/19, found {X.shape[-1]}/{Y.shape[-1]}.")
    if stage8_manifest.get("targets") != EXPECTED_TARGETS:
        raise RuntimeError("Stage 8A target ordering differs from the frozen Stage 9A interface.")
    if stage8_manifest.get("forcing_inputs") != EXPECTED_FORCING:
        raise RuntimeError("Stage 8A forcing-input ordering differs from the frozen Stage 9A interface.")

    # Stage 8C candidate must remain the Conditional FNO.
    models = stage8c_report.get("models", {})
    if "conditional_fno" not in models:
        raise RuntimeError("Stage 8C report does not contain the Conditional FNO candidate.")
    selected_by_validation = min(
        models.items(),
        key=lambda kv: float(kv[1]["best_validation_normalized_mse"])
    )[0]
    if selected_by_validation != "conditional_fno":
        raise RuntimeError(
            f"Stage 8C validation ranking no longer selects Conditional FNO; selected={selected_by_validation}"
        )

    if stage8e_report.get("status") != "COMPUTATION_COMPLETE_WITH_EXPLICIT_LIMITATIONS":
        raise RuntimeError("Stage 8E report status is not the expected completed-with-limitations state.")
    if stage8e_report.get("target_states") != EXPECTED_TARGETS:
        raise RuntimeError("Stage 8E target-state ordering differs from Stage 8A.")

    # ------------------------------------------------------------------
    # Safety-limit evidence: unknown must remain unknown.
    # ------------------------------------------------------------------
    safety_limit_fields = [
        "fuel_temperature_max_K",
        "coolant_temperature_max_K",
        "shaft_speed_max_rad_s",
        "shaft_speed_min_rad_s",
        "generator_power_max_kW",
        "generator_power_min_kW",
        "radiator_temperature_max_K",
    ]
    populated_safety_limits = {
        k: stage6_limits.get(k)
        for k in safety_limit_fields
        if stage6_limits.get(k) is not None
    }
    if populated_safety_limits:
        raise RuntimeError(
            "Stage 6 operating-limit file now contains numerical limits. "
            "They require source/approval review before Stage 9A can treat them as plant constraints: "
            + json.dumps(populated_safety_limits)
        )

    # ------------------------------------------------------------------
    # Data-supported command and state domains.
    # These are surrogate/model-support domains, NOT plant safety limits.
    # ------------------------------------------------------------------
    tr = pd.read_csv(STAGE7_TRAJ)
    par = pd.read_csv(STAGE7_PARAMS)

    tr["sample_id"] = tr["sample_id"].astype(str)
    par["sample_id"] = par["sample_id"].astype(str)

    if tr.duplicated(["sample_id", "t_s"]).any():
        raise RuntimeError("Duplicate sample/time rows detected in Stage 7 production trajectories.")

    # Verify trajectory split labels agree with parameter table.
    split_map = par.set_index("sample_id")["split"].astype(str).to_dict()
    if not (tr["split"].astype(str) == tr["sample_id"].map(split_map)).all():
        raise RuntimeError("Stage 7 trajectory/parameter split mismatch.")

    merged = tr.merge(
        par[["sample_id", "fission_power_multiplier", "generator_load_W"]],
        on="sample_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_parameter"),
    )
    merged["fission_command_ratio_to_scenario_baseline"] = (
        merged["fission_power_multiplier_command"] / merged["fission_power_multiplier"]
    )
    merged["load_command_ratio_to_scenario_baseline"] = (
        merged["generator_load_command_W"] / merged["generator_load_W"]
    )

    command_support = {
        "global_observed_physical_units": {
            "fission_power_multiplier_command": finite_minmax(merged["fission_power_multiplier_command"]),
            "generator_load_command_W": finite_minmax(merged["generator_load_command_W"]),
        },
        "relative_to_scenario_baseline": {
            "fission_power_multiplier_command_ratio":
                finite_minmax(merged["fission_command_ratio_to_scenario_baseline"]),
            "generator_load_command_ratio":
                finite_minmax(merged["load_command_ratio_to_scenario_baseline"]),
        },
        "designed_amplitude_ranges_from_stage7_manifest": stage7_manifest.get("forcing_amplitude_ranges", {}),
        "interpretation": (
            "These ranges define the forcing support represented in the Stage 7/8 training design. "
            "They are not hardware actuator limits or certified safety limits."
        ),
    }

    # Training-split support only for state/domain monitoring to avoid using held-out
    # validation/test response ranges as controller-design information.
    train_ids = set(par.loc[par["split"].astype(str) == "train", "sample_id"].astype(str))
    tr_train = tr[tr["sample_id"].isin(train_ids)].copy()
    if tr_train.empty:
        raise RuntimeError("No training trajectories found.")

    initial_train = (
        tr_train.sort_values(["sample_id", "t_s"])
        .groupby("sample_id", as_index=False)
        .first()
    )
    initial_state_support = table_ranges(initial_train, EXPECTED_TARGETS)
    trajectory_state_support = table_ranges(tr_train, EXPECTED_TARGETS)

    static_inputs = list(stage8_manifest["static_inputs"])
    static_parameter_support = table_ranges(par, [c for c in static_inputs if c in par.columns])

    # ------------------------------------------------------------------
    # Stage 9A control formulation
    # ------------------------------------------------------------------
    # Historical Stage 9A provisional definition is constructed below for
    # preservation of the original support/uncertainty evidence. Its retired
    # fission-multiplier control role is EXPLICITLY OVERRIDDEN below. The final
    # emitted interface uses the generator electrical-loading command only.
    sampling_time_s = float(stage7_manifest.get("dt_s", 0.5))
    horizon_candidates = [float(x) for x in stage7_manifest.get("horizons_s", [])]
    prediction_horizon_s = max(horizon_candidates) if horizon_candidates else 5.0
    if not math.isclose(sampling_time_s, 0.5, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f"Unexpected Stage 7 sampling interval: {sampling_time_s}")
    if prediction_horizon_s < 5.0 - 1e-12:
        raise RuntimeError("The frozen data do not support the intended 5 s Stage 9 prediction horizon.")

    # Preliminary horizon metadata, overridden below by the final
    # constant-generator-command Stage 9C training formulation.
    control_horizon_s = sampling_time_s
    n_prediction = int(round(prediction_horizon_s / sampling_time_s))
    n_control = 1

    mpc_definition = {
        "controller_scope": (
            "Research-stage supervisory, uncertainty-aware safety-constrained MPC "
            "using the frozen Stage 8C Conditional FNO as candidate surrogate."
        ),
        "measured_or_estimated_state_vector": EXPECTED_TARGETS,
        "primary_controlled_output": "generator_electrical_power_W",
        "secondary_performance_outputs": [
            "shaft_speed_rad_s",
            "core_outlet_temperature_K",
            "fuel_temperature_K",
        ],
        "monitoring_outputs": [
            "radiator_temperature_K",
            "cycle_mass_flow_kg_s",
            "block_temperature_1_K",
            "block_temperature_2_K",
            "block_temperature_3_K",
        ],
        "manipulated_variable": {
            "name": "fission_power_multiplier_command",
            "role": (
                "normalized thermal/fission-power actuation proxy supported by the frozen surrogate; "
                "not a physical control-drum/rod/reactivity actuator model"
            ),
            "scenario_relative_support": command_support["relative_to_scenario_baseline"][
                "fission_power_multiplier_command_ratio"
            ],
            "global_observed_support": command_support["global_observed_physical_units"][
                "fission_power_multiplier_command"
            ],
            "hard_constraint_class": "SURROGATE_INPUT_SUPPORT, NOT CERTIFIED HARDWARE LIMIT",
        },
        "measured_disturbance_and_power_reference": {
            "name": "generator_load_command_W",
            "role": (
                "electrical load-demand command treated as measured exogenous disturbance and "
                "tracking reference; not optimized by the baseline MPC"
            ),
            "scenario_relative_support": command_support["relative_to_scenario_baseline"][
                "generator_load_command_ratio"
            ],
            "global_observed_support_W": command_support["global_observed_physical_units"][
                "generator_load_command_W"
            ],
            "out_of_support_policy": "declare surrogate OOD and invoke research fallback/reference evaluation",
        },
        "setpoints_and_objective_roles": {
            "generator_electrical_power_W": "track generator_load_command_W",
            "shaft_speed_rad_s": (
                "penalize deviation from scenario shaft_speed_reference_rad_s as a performance objective only; "
                "6000 rad/s or the scenario reference is NOT a safety limit"
            ),
            "fission_power_multiplier_command": (
                "penalize unnecessary deviation/movement from the scenario baseline command"
            ),
            "thermal_outputs": (
                "monitor/tighten only against source-supported limits if such limits later become available; "
                "no numerical plant-safety limit is fabricated in Stage 9A"
            ),
        },
        "horizons": {
            "sampling_time_s": sampling_time_s,
            "control_update_s": sampling_time_s,
            "prediction_horizon_s": prediction_horizon_s,
            "prediction_intervals": n_prediction,
            "control_horizon_s": control_horizon_s,
            "free_control_moves": n_control,
            "initial_move_blocking_policy": (
                "one optimized fission-power command per update; held over the prediction model. "
                "This is intentionally conservative with respect to the step-like training forcings."
            ),
        },
    }

    # ------------------------------------------------------------------
    # Constraint taxonomy. Keep safety, model validity, and performance separate.
    # ------------------------------------------------------------------
    constraints = {
        "certified_or_source_supported_plant_safety_constraints": {
            "status": "NOT_ESTABLISHED",
            "numeric_limits": {},
            "reason": stage6_limits.get(
                "notes",
                "No authoritative NuHeXSys design/safety limits are available."
            ),
            "policy": (
                "Do not invent fuel/coolant/shaft/generator/radiator safety bounds from "
                "reference values, melting points, trajectory extrema, or surrogate uncertainty."
            ),
        },
        "surrogate_input_support_constraints": command_support,
        "static_parameter_support": {
            "ranges": static_parameter_support,
            "class": "STAGE7/8 SCENARIO-DESIGN SUPPORT, NOT SAFETY LIMITS",
        },
        "training_initial_state_support": {
            "ranges": initial_state_support,
            "class": "TRAINING INITIAL-CONDITION SUPPORT ONLY",
            "important_limitation": (
                "Most Stage 8A initial-state channels were conditioned only at trajectory t=0. "
                "Mid-transient state reconditioning for receding-horizon MPC is not yet validated."
            ),
        },
        "training_trajectory_state_support": {
            "ranges": trajectory_state_support,
            "class": "TRAINING RESPONSE SUPPORT; OOD GUARD ONLY, NOT SAFETY LIMIT",
        },
        "component_map_support": {
            "compressor": {
                "x": {"lower_open": 0.0, "upper": 0.08},
                "y": {"lower_open": 0.0, "upper": 0.45},
            },
            "turbine": {
                "x": {"lower_open": 0.0, "upper": 0.045},
                "y": {"lower_open": 0.0, "upper": 0.30},
            },
            "class": "COMPARISON-MAP POLYNOMIAL SUPPORT; MODEL VALIDITY, NOT HARDWARE SAFETY",
            "implementation_note": (
                "The Conditional FNO does not predict map coordinates directly. "
                "Stage 9C must apply a domain guard/reference diagnostic before accepting "
                "candidate trajectories near or outside the map-support region."
            ),
        },
    }

    # ------------------------------------------------------------------
    # Uncertainty ledger. Stage 9B will formulate tightening; Stage 9A only freezes
    # the interfaces and explicitly prevents accidental double counting.
    # ------------------------------------------------------------------
    uncertainty_interface = {
        "surrogate_residual_uncertainty": {
            "source": str(STAGE8E_REPORT.relative_to(HERE)),
            "status": "HISTORICAL_STAGE8C_RETROSPECTIVE_ONLY_NOT_APPLICABLE_TO_CURRENT_STAGE9C",
            "nominal_levels": stage8e_report.get("calibration_method", {}).get("nominal_levels", []),
            "independent_guarantee": bool(
                stage8e_report.get("calibration_method", {}).get("independent_guarantee", False)
            ),
            "state_summary": stage8e_report.get("state_summary", {}),
            "stage9A_policy": "HISTORIC Stage8C residual evidence ONLY. Do NOT transfer intervals to retrained Stage9C checkpoint.",
        },
        "parameter_uncertainty": {
            "status": stage8e_report.get("uncertainty_decomposition", {})
                .get("parameter_uncertainty", {}).get("status"),
            "source": (
                "Stage 7/8 static scenario conditioning sampled from the Stage 6 screening domain"
            ),
            "stage9A_policy": (
                "Do not add an independent Gaussian parameter-noise term on top of the existing sampled inputs "
                "without a separate justified model."
            ),
        },
        "structural_model_discrepancy": {
            "known_reference_boundary_term_W": float(
                stage7_manifest.get("boundary_discrepancy", {}).get("unallocated_term_W", 26000.0)
            ),
            "status": "UNQUANTIFIED_STATEWISE_EFFECT",
            "allocation": "NONE",
            "probability_distribution": "NONE",
            "stage9A_policy": (
                "Keep separate from surrogate residual intervals. Do not convert to Gaussian noise, "
                "a heat-transfer multiplier, or an invented state-wise bias."
            ),
        },
    }

    # Concrete Stage 9 readiness item exposed by the frozen Stage 8 data construction.
    control_topology = verify_plant_control_topology(FILE74)
    if not STAGE9C_REPORT.exists() or not STAGE9C_CHECKPOINT.exists():
        raise FileNotFoundError("Promoted Stage 9C report and checkpoint are prerequisites for generator-side formulation.")
    r9c = read_json(STAGE9C_REPORT)
    if (r9c.get("stage") != "9C"
            or r9c.get("status") != "CONTROL_ORIENTED_CANDIDATE_ACCEPTED"
            or not r9c.get("heldout_control_response_gate", {}).get("accepted", False)):
        raise RuntimeError("Stage 9C accepted control-conditioned checkpoint provenance not established")
    if r9c.get("frozen_assets", {}).get("File74_sha256") != sha256(FILE74):
        raise RuntimeError("Stage9C report File74 hash does not match frozen reference")
    control_checkpoint_sha256 = sha256(STAGE9C_CHECKPOINT)

    # Generator-side research command: this is an ODE input, not demonstrated
    # generator electronics or a separate electrical-demand measurement.
    mpc_definition.update({
        "controller_scope": "Conditional MODEL-LEVEL electrical-power tracking study; shaft speed and thermal states are secondary monitored outputs; no physical actuator or nuclear safety certification",
        "primary_controlled_output": "generator_electrical_power_W",
        "secondary_performance_outputs": ["shaft_speed_rad_s", "fuel_temperature_K", "core_outlet_temperature_K"],
        "manipulated_variable": {
            "name": "generator_load_command_W",
            "role": "Model-level generator electrical loading / torque pathway, source-defined first-order generator state",
            "physical_actuator_implementation": "NOT ESTABLISHED: no independently documented converter topology, generator torque actuator, time constant or ramp-rate capability",
            "amplitude_domain_W": command_support["global_observed_physical_units"]["generator_load_command_W"],
            "amplitude_domain_class": "EMPIRICAL STAGE7/8 SURROGATE INPUT SUPPORT ONLY; NOT actuator or plant safety limits",
            "local_training_perturbation_ratios": [-0.02, 0.02],
            "training_perturbation_ratios": [-0.02, 0.02],
            "surrogate_ready_for_held_command_screening": True,
            "surrogate_ready_for_arbitrary_control_histories": False,
            "hardware_or_safety_limit": False,
            "physical_controller_optimization_allowed": False,
            "conditional_model_level_optimization_allowed": True,
        },
        "exogenous_electrical_demand_reference": {
            "name": "Stage7 scenario effective load forcing frozen independently of MPC candidate",
            "role": "Synthetic, externally specified comparison reference ONLY; not a separate state/input in File 74 and not a physical consumer-load dynamics model",
            "DO_NOT_OPTIMIZE_REFERENCE_TO_MATCH_CONTROL": True,
        },
        "measured_disturbance_and_power_reference": {
            "name": "synthetic_electrical_demand_reference_W",
            "role": "Held-out, independently frozen numerical reference obtained from Stage7 forcing at initial time; not equated with optimized generator command",
            "physical_demand_response_model": "NOT ESTABLISHED",
        },
        "setpoints_and_objective_roles": {
            "generator_electrical_power_W": "PRIMARY tracking objective against the independently frozen synthetic electrical-service reference; this is a model-level research objective, not validated physical demand response",
            "shaft_speed_rad_s": "SECONDARY monitored/performance output; retain surrogate-support guards, but no certified numerical plant safety bound is available",
            "generator_load_command_W": "Regularized model-level decision variable; restrict candidate perturbations to the locally trained ±2% response envelope and empirical Stage7/8 input support; neither is a certified actuator limit",
            "thermal_outputs": "Monitor only; NO CERTIFIED LIMITS",
        },
        "horizons": {
            "sampling_time_s": sampling_time_s,
            "prediction_horizon_s": prediction_horizon_s,
            "control_update_s": sampling_time_s,
            "free_control_moves": 1,
            "candidate_hold_s": prediction_horizon_s,
            "status": "MODEL-LEVEL held-command surrogate training available; multi-update switched-control-history validity PENDING",
        },
        "external_reactivity_candidate": {
            "name": "external_reactivity",
            "role": "Separate reactor-side model input; not trained or validated for current FNO",
            "actuator_validated": False,
            "surrogate_ready": False,
        },
        "previous_fission_power_proxy": {
            "name": "fission_power_multiplier_command",
            "status": "RETIRED_FROM_MPC_MANIPULATED_VARIABLE",
        },
    })
    receding_horizon_readiness = {
        "status": "HELD_COMMAND_VALIDATION_PASSED_LIMITED; MULTI_UPDATE_CLOSED_LOOP_NOT_VALIDATED",
        "reason": "Stage9C control-labelled trajectories begin at 0.5 s with generator command held 5 s; arbitrary switched commands and repeated receding-horizon reconditioning remain unverified",
        "surrogate_checkpoint": "control_readiness/control_oriented_conditional_fno.pt",
        "candidate_specific_uncertainty_calibrated": False,
        "test_split_used_in_checkpoint_selection_gate": True,
        "further_independent_validation_required": True,
        "legacy_FNO_checkpoint_valid_for_original_transients": True,
    }
    fallback = {
        "trigger_conditions": [
            "manipulated command outside Stage 7/8 forcing support",
            "electrical load disturbance outside Stage 7/8 forcing support",
            "current conditioning state outside the established surrogate initial-state support",
            "predicted trajectory leaves the training-response support materially",
            "component-map/domain guard fails",
            "non-finite surrogate prediction or optimizer infeasibility",
        ],
        "research_simulation_action": (
            "Reject the surrogate candidate action, retain/return to the last model-admissible command in simulation, "
            "and evaluate the case with the frozen File 74 reference model/domain diagnostics. "
            "This is a numerical research fallback, not a certified plant safety action."
        ),
    }

    fallback.update({
        "revised_control_guard": "No physical deployment; conditional numerical closed-loop candidate only within source map and training-design support",
    })

    report = {
        "stage": "9A",
        "status": "MPC_INTERFACE_DEFINED_WITH_EXPLICIT_EVIDENCE_LIMITS",
        "project": "HeXe_Space_Reactor_Risk_MPC",
        "interface_version": 2,
        "control_formulation_decision": "GENERATOR_SIDE_MODEL_LEVEL_CANDIDATE_SURROGATE_GATE_PASSED_PHYSICAL_ACTUATOR_PENDING",
        "stage9C_promoted_surrogate": {
            "report_sha256": sha256(STAGE9C_REPORT),
            "checkpoint_sha256": control_checkpoint_sha256,
            "checkpoint_path": str(STAGE9C_CHECKPOINT.relative_to(HERE)),
            "report_status": r9c["status"],
            "validation_limitation": "Held-out Stage9C test results were used for promotion, so a new independent controller-evaluation set is needed",
            "new_candidate_specific_uncertainty_calibrated": False,
        },
        "File74_control_topology": control_topology,
        "frozen_assets": {
            "hashes": hashes,
            "file74_hash_matches_stage7_generation": True,
            "stage8A_shape_X": list(map(int, X.shape)),
            "stage8A_shape_Y": list(map(int, Y.shape)),
            "stage8A_valid_rows": int(np.asarray(M, dtype=bool).sum()),
            "stage8C_selected_model": "conditional_fno",
            "stage8D_report_frozen": str(STAGE8D_REPORT.relative_to(HERE)),
            "stage8E_report_frozen": str(STAGE8E_REPORT.relative_to(HERE)),
            "test_split_reused_in_stage9A": False,
        },
        "mpc_definition": mpc_definition,
        "constraints": constraints,
        "uncertainty_interface": uncertainty_interface,
        "receding_horizon_surrogate_readiness": receding_horizon_readiness,
        "fallback_policy": fallback,
        "stage9B_entry": {
            "ready": True,
            "control_revision": "Stage9C generator command retrained: old Stage8E residuals DO NOT transfer. Preserve physical actuator and uncertainty limitations.",
            "next_task": (
                "Define uncertainty interfaces and robust/tightening logic while preserving separate treatment of "
                "surrogate residual uncertainty, sampled parameter uncertainty, and the unquantified 26 kW model-form discrepancy."
            ),
            "important": (
                "No numerical plant-safety limits have been fabricated. Stage 9C closed-loop use remains conditional "
                "on the targeted shifted-window/reconditioning compatibility test."
            ),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 78)
    print("STAGE 9A - MPC INTERFACE / FREEZE MANIFEST")
    print("=" * 78)
    print("Frozen File 74 hash check         : PASS")
    print("Stage 8A dataset                  : PASS", X.shape, Y.shape)
    print("Stage 8C selected surrogate       : Conditional FNO")
    print("Stage 8E uncertainty evidence     : frozen; retrospective, not certified")
    print("Authoritative plant safety limits : NOT ESTABLISHED")
    print("Candidate manipulated input        : generator_load_command_W (MODEL LEVEL only)")
    print("Independent numerical demand ref  : frozen Stage7 reference, not optimized")
    print(f"Sampling / control update         : {sampling_time_s:.3f} s")
    print(f"Prediction horizon                : {prediction_horizon_s:.3f} s ({n_prediction} intervals)")
    print("Research command hold horizon     : 5 s, update every 0.5 s (histories unvalidated)")
    print("26 kW structural discrepancy      : kept separate, unquantified state-wise")
    print("New Stage9C FNO for command        : HELD +2/-2% RESPONSE GATE ONLY")
    print("Stage 9A decision                  : MODEL-LEVEL GENERATOR CONTROL; PHYSICAL ACTUATOR PENDING")
    print("Output                            :", OUT_FILE.relative_to(HERE))
    print("=" * 78)


if __name__ == "__main__":
    main()
