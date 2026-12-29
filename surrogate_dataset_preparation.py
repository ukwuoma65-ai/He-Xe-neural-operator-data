#!/usr/bin/env python3
"""
Stage 8A: Prepare the Stage 7E production trajectories for neural-operator training.

Inputs (default):
  transient_data/simulation_dataset_256_scenarios/simulated_transient_trajectories.csv
  transient_data/simulation_dataset_256_scenarios/scenario_parameters.csv

Outputs:
  surrogate_data/normalized_surrogate_dataset.npz
  surrogate_data/surrogate_dataset_manifest.json

The script does not modify File 74 or any Stage 7 outputs.
Normalization statistics are fitted on TRAIN trajectories only.
Variable-length trajectories are padded with an explicit boolean mask.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "transient_data" / "simulation_dataset_256_scenarios"
OUT_DIR = ROOT / "surrogate_data"

TRAJECTORY_FILE = DATA_DIR / "simulated_transient_trajectories.csv"
PARAMETER_FILE = DATA_DIR / "scenario_parameters.csv"

# Dynamic plant states to be predicted by the surrogate.
TARGETS = [
    "reactor_power_state",
    "delayed_precursor_group_1", "delayed_precursor_group_2",
    "delayed_precursor_group_3", "delayed_precursor_group_4",
    "delayed_precursor_group_5", "delayed_precursor_group_6",
    "fuel_temperature_K",
    "block_temperature_1_K", "block_temperature_2_K",
    "block_temperature_3_K",
    "core_outlet_temperature_K",
    "shaft_speed_rad_s",
    "recuperator_wall_1_K", "recuperator_wall_2_K",
    "recuperator_wall_3_K",
    "radiator_temperature_K",
    "generator_electrical_power_W",
    "cycle_mass_flow_kg_s",
]

# Quantities supplied to the operator as scenario conditioning.
STATIC_INPUTS = [
    "fission_power_multiplier", "G_fuel_coolant_W_K",
    "G_fuel_block_W_K", "G_block_radial_W_K",
    "G_block_coolant_W_K_each", "mass_flow_kg_s",
    "compressor_inlet_pressure_MPa", "shaft_speed_reference_rad_s",
    "compressor_map_flow_scale", "turbine_map_flow_scale",
    "compressor_isentropic_efficiency", "turbine_isentropic_efficiency",
    "recuperator_UA_W_K", "recuperator_mass_kg",
    "recuperator_cp_J_kgK", "radiator_mass_kg",
    "radiator_cp_J_kgK", "radiator_area_m2",
    "radiator_gas_UA_W_K", "radiator_emissivity",
    "space_temperature_K", "shaft_inertia_kg_m2",
    "generator_time_constant_s", "generator_efficiency",
    "generator_load_W", "shaft_mechanical_loss_fraction",
    "thermal_network_model_form_factor",
    "component_map_model_form_factor",
    "legacy_convection_multiplier",
    "unallocated_boundary_term_W",
]

# Time-varying forcing and temporal coordinate.
FORCING_INPUTS = [
    "fission_power_multiplier_command",
    "generator_load_command_W",
]

# Diagnostics are preserved separately; they are not trained as physical states.
DIAGNOSTICS = [
    "whole_plant_energy_residual_W",
    "cycle_gas_energy_residual_W",
    "cycle_pressure_closure_residual_MPa",
    "minimum_normalized_map_coordinate_margin",
    "integrated_unallocated_boundary_discrepancy_J",
    "cumulative_reported_plant_energy_residual_J",
]

def main():
    if not TRAJECTORY_FILE.exists():
        raise FileNotFoundError(f"Missing {TRAJECTORY_FILE}")
    if not PARAMETER_FILE.exists():
        raise FileNotFoundError(f"Missing {PARAMETER_FILE}")

    tr = pd.read_csv(TRAJECTORY_FILE)
    par = pd.read_csv(PARAMETER_FILE)

    required_tr = ["sample_id", "split", "t_s"] + TARGETS + FORCING_INPUTS + DIAGNOSTICS
    required_par = ["sample_id", "split"] + STATIC_INPUTS
    miss_tr = [c for c in required_tr if c not in tr.columns]
    miss_par = [c for c in required_par if c not in par.columns]
    if miss_tr or miss_par:
        raise ValueError(f"Missing trajectory columns={miss_tr}; parameter columns={miss_par}")

    if tr.duplicated(["sample_id", "t_s"]).any():
        raise ValueError("Duplicate (sample_id, t_s) rows detected.")
    if par["sample_id"].duplicated().any():
        raise ValueError("Duplicate scenario IDs in parameter table.")
    if set(tr.sample_id.unique()) != set(par.sample_id.unique()):
        raise ValueError("Trajectory and parameter scenario IDs do not match.")

    split_map = par.set_index("sample_id")["split"].to_dict()
    tr["split_from_parameters"] = tr.sample_id.map(split_map)
    if not (tr["split"].astype(str) == tr["split_from_parameters"].astype(str)).all():
        raise ValueError("Split mismatch between trajectory and parameter files.")

    # Validate finite values and monotonic time within every trajectory.
    numeric_cols = TARGETS + FORCING_INPUTS + DIAGNOSTICS + ["t_s"]
    if not np.isfinite(tr[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite trajectory values detected.")
    if not np.isfinite(par[STATIC_INPUTS].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite static parameter values detected.")
    for sid, g in tr.groupby("sample_id"):
        tt = g.sort_values("t_s")["t_s"].to_numpy()
        if len(tt) < 2 or np.any(np.diff(tt) <= 0):
            raise ValueError(f"Invalid time sequence for scenario {sid}.")

    # Build one sequence per scenario. Initial state is explicitly supplied as conditioning.
    groups = []
    for sid, g in tr.groupby("sample_id", sort=False):
        g = g.sort_values("t_s").reset_index(drop=True)
        p = par.loc[par.sample_id == sid].iloc[0]
        init = g.iloc[0][TARGETS].to_numpy(dtype=float)
        static = p[STATIC_INPUTS].to_numpy(dtype=float)
        t = g["t_s"].to_numpy(dtype=float)
        forc = g[FORCING_INPUTS].to_numpy(dtype=float)
        # Inputs: static parameters + initial state + forcing + time.
        x = np.concatenate([
            np.repeat(static[None, :], len(g), axis=0),
            np.repeat(init[None, :], len(g), axis=0),
            forc,
            t[:, None],
        ], axis=1)
        y = g[TARGETS].to_numpy(dtype=float)
        d = g[DIAGNOSTICS].to_numpy(dtype=float)
        groups.append({
            "sample_id": str(sid),
            "split": str(p["split"]),
            "x": x, "y": y, "diag": d,
            "t": t,
        })

    n = len(groups)
    tmax = max(len(q["t"]) for q in groups)
    nx, ny, nd = groups[0]["x"].shape[1], groups[0]["y"].shape[1], groups[0]["diag"].shape[1]
    X = np.zeros((n, tmax, nx), dtype=np.float64)
    Y = np.zeros((n, tmax, ny), dtype=np.float64)
    D = np.zeros((n, tmax, nd), dtype=np.float64)
    T = np.zeros((n, tmax), dtype=np.float64)
    MASK = np.zeros((n, tmax), dtype=bool)
    ids = np.empty(n, dtype="U64")
    splits = np.empty(n, dtype="U10")
    lengths = np.zeros(n, dtype=np.int64)

    for i, q in enumerate(groups):
        m = len(q["t"])
        X[i, :m] = q["x"]
        Y[i, :m] = q["y"]
        D[i, :m] = q["diag"]
        T[i, :m] = q["t"]
        MASK[i, :m] = True
        ids[i] = str(q["sample_id"])
        splits[i] = q["split"]
        lengths[i] = m

    train_idx = np.where(splits == "train")[0]
    if len(train_idx) == 0:
        raise ValueError("No training trajectories found.")

    # Fit normalization using valid time points from TRAIN trajectories only.
    x_train = X[train_idx][MASK[train_idx]]
    y_train = Y[train_idx][MASK[train_idx]]
    x_mean, x_std = x_train.mean(axis=0), x_train.std(axis=0)
    y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)
    x_std[x_std < 1e-12] = 1.0
    y_std[y_std < 1e-12] = 1.0

    Xn = (X - x_mean) / x_std
    Yn = (Y - y_mean) / y_std
    # Padding is reset to zero after normalization and remains excluded by MASK.
    Xn[~MASK] = 0.0
    Yn[~MASK] = 0.0

    # Split-specific profile counts and trajectory lengths.
    merged = par[["sample_id", "split", "forcing_profile"]].copy()
    profile_counts = {}
    for split in ["train", "validation", "test"]:
        sub = merged[merged.split == split]
        profile_counts[split] = sub.forcing_profile.value_counts().sort_index().to_dict()

    # Diagnostic summary, including unallocated boundary term and initial derivative magnitudes.
    diag_summary = {}
    for c in DIAGNOSTICS:
        vals = tr[c].to_numpy(dtype=float)
        diag_summary[c] = {
            "min": float(np.min(vals)), "median": float(np.median(vals)),
            "max": float(np.max(np.abs(vals))) if "residual" in c else float(np.max(vals))
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / "normalized_surrogate_dataset.npz",
        X=Xn.astype(np.float32), Y=Yn.astype(np.float32),
        diagnostics=D.astype(np.float32), time=T.astype(np.float32),
        mask=MASK, sample_id=ids, split=splits, lengths=lengths,
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
    )

    manifest = {
        "stage": "8A",
        "purpose": "dataset preparation and architecture interface definition",
        "scenario_count": int(n),
        "trajectory_rows": int(MASK.sum()),
        "padded_shape_X": list(Xn.shape),
        "padded_shape_Y": list(Yn.shape),
        "input_dimension": int(nx),
        "target_dimension": int(ny),
        "diagnostic_dimension": int(nd),
        "static_inputs": STATIC_INPUTS,
        "initial_state_conditioning": TARGETS,
        "forcing_inputs": FORCING_INPUTS,
        "time_coordinate": "t_s",
        "targets": TARGETS,
        "diagnostics_not_used_as_targets": DIAGNOSTICS,
        "split_counts": {s: int(np.sum(splits == s)) for s in ["train", "validation", "test"]},
        "split_profile_counts": profile_counts,
        "trajectory_length_counts": {
            str(k): int(v) for k, v in pd.Series(lengths).value_counts().sort_index().items()
        },
        "normalization": "mean/std fitted exclusively on valid training trajectory rows",
        "variable_length_handling": "zero padding with explicit boolean mask; padded rows excluded",
        "leakage_checks": {
            "sample_id_unique": bool(len(np.unique(ids)) == len(ids)),
            "split_consistent": True,
            "time_monotonic_per_trajectory": True,
            "normalization_train_only": True,
        },
        "model_discrepancy": {
            "unallocated_boundary_term_W": 26000.0,
            "allocation": "not assigned to an invented physical sink",
            "tracked_in_diagnostics": True,
        },
        "limitations": [
            "The dataset emulates the documented reduced-order reference model, not an experimentally validated plant.",
            "The 26 kW boundary discrepancy remains unallocated.",
            "The rated equilibrium is not established.",
            "Map-admissible trajectories are not thereby certified safe.",
            "Initial-state derivatives and rapid core-outlet transients require numerical stiffness assessment.",
        ],
        "diagnostic_summary": diag_summary,
    }
    (OUT_DIR / "surrogate_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("=" * 72)
    print("STAGE 8A DATASET PREPARATION")
    print("=" * 72)
    print(f"Scenarios: {n}; valid trajectory rows: {int(MASK.sum())}")
    print(f"Input dimension: {nx}; target dimension: {ny}; diagnostics: {nd}")
    print("Split counts:", manifest["split_counts"])
    print("Trajectory lengths:", manifest["trajectory_length_counts"])
    print("Profile representation:", profile_counts)
    print("Normalization: training trajectories only")
    print("Variable-length masking: enabled")
    print("Outputs:", OUT_DIR)
    print("STAGE 8A PREPARATION PASS")

if __name__ == "__main__":
    main()
