#!/usr/bin/env python3
"""Paper 2 / Stage 7E: production scenario generator with explicit discrepancy tracking.

Replaces the existing transient_dataset_generation.py. It does NOT modify
File 74, the He-Xe property backend, or prior Stage 6/7 pilot outputs.

Default: 256 distinct scenarios, 2 s and 5 s horizons, dt=0.5 s.
Smoke test: --n 4 --horizons 2,5

Scenario design:
- 128 original valid Stage 6B samples are retained.
- 128 additional samples are generated using an empirical Gaussian copula
  (rank-correlation-preserving synthetic sampling within observed marginal ranges).
- Six excitation profiles are balanced across scenarios.
- Trajectory-level stratified train/validation/test split prevents trajectory leakage.
- 26 kW source-boundary discrepancy is recorded, not allocated or inserted
  into the plant equations.
- Legacy 1.099704 convection multiplier is varied +/-5% and applied only as
  an explicitly analyst-selected sensitivity mapping to G_block_coolant_W_K_each.
  This mapping is not a source-validated correlation and may overlap with the
  broad thermal_network_model_form_factor. Both are recorded separately.
- Rated equilibrium is not assumed. Initial derivatives are recorded.

'Admissible' means only that the numerical integration, source-map coordinates,
and algebraic closure pass the implemented checks. It is not plant validation
or nuclear safety certification.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, signal, sys, time, subprocess, os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import norm, rankdata, qmc

HERE = Path(__file__).resolve().parent
MODEL_FILE = HERE / "coupled_reactor_brayton_model.py"
SOURCE_CSV = HERE / "parameter_uncertainty" / "initial_parameter_ensemble.csv"
OUT = HERE / "transient_data" / "simulation_dataset_256_scenarios"
SEED = 20261114
N_PRODUCTION = 256
BOUNDARY_DISCREPANCY_W = 26_000.0
FISSION_REFERENCE_W = 416_000.0
COOLANT_REFERENCE_W = 390_000.0
LEGACY_CONVECTION_BASELINE = 1.099704
LEGACY_CONVECTION_RELATIVE_BAND = 0.05
SCENARIO_TIMEOUT_S = 25.0

REACTOR_KEYS = (
    "G_fuel_coolant_W_K", "G_fuel_block_W_K",
    "G_block_radial_W_K", "G_block_coolant_W_K_each"
)
PLANT_KEYS = (
    "mass_flow_kg_s", "compressor_inlet_pressure_MPa",
    "shaft_speed_reference_rad_s", "compressor_map_flow_scale",
    "turbine_map_flow_scale", "compressor_isentropic_efficiency",
    "turbine_isentropic_efficiency", "recuperator_UA_W_K",
    "recuperator_mass_kg", "recuperator_cp_J_kgK", "radiator_mass_kg",
    "radiator_cp_J_kgK", "radiator_area_m2", "radiator_gas_UA_W_K",
    "radiator_emissivity", "space_temperature_K", "shaft_inertia_kg_m2",
    "generator_time_constant_s", "generator_efficiency", "generator_load_W",
    "shaft_mechanical_loss_fraction"
)
UNCERTAIN_KEYS = (
    "fission_power_multiplier", *REACTOR_KEYS, *PLANT_KEYS,
    "thermal_network_model_form_factor", "component_map_model_form_factor"
)
STATE_NAMES = (
    "reactor_power_state", *[f"delayed_precursor_group_{i}" for i in range(1, 7)],
    "fuel_temperature_K", "block_temperature_1_K", "block_temperature_2_K",
    "block_temperature_3_K", "core_outlet_temperature_K", "shaft_speed_rad_s",
    "recuperator_wall_1_K", "recuperator_wall_2_K", "recuperator_wall_3_K",
    "radiator_temperature_K", "generator_electrical_power_W"
)
OBSERVABLES = (
    "cycle_mass_flow_kg_s", "compressor_map_x", "compressor_map_y",
    "turbine_map_x", "turbine_map_y", "compressor_pressure_ratio",
    "turbine_pressure_ratio", "compressor_power_W", "turbine_power_W",
    "whole_plant_energy_residual_W", "cycle_gas_energy_residual_W",
    "cycle_pressure_closure_residual_MPa", "shaft_speed_rad_s",
    "generator_power_W", "compressor_inlet_temperature_K"
)
MAP_BOUNDS = {
    "compressor_map_x": (0.0, 0.08), "compressor_map_y": (0.0, 0.45),
    "turbine_map_x": (0.0, 0.045), "turbine_map_y": (0.0, 0.30),
}
PROFILES = ("load_up", "load_down", "fission_up", "fission_down",
            "combined_same", "combined_opposite")


def sha256(path: Path) -> str:
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(path)


def load_model():
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Missing authoritative File 74: {MODEL_FILE}")
    spec = importlib.util.spec_from_file_location("stage7_production_frozen_plant", MODEL_FILE)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load File 74")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "CoupledDynamicPlantModel"):
        raise RuntimeError("File 74 does not expose CoupledDynamicPlantModel")
    return mod


def load_source():
    if not SOURCE_CSV.is_file():
        raise FileNotFoundError(f"Missing corrected Stage 6B CSV: {SOURCE_CSV}")
    with SOURCE_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Stage 6B source CSV is empty")
    missing = [k for k in ("sample_id", "valid_initial", *UNCERTAIN_KEYS) if k not in rows[0]]
    if missing:
        raise ValueError("Stage 6B CSV missing fields: " + ", ".join(missing))
    valid = [r for r in rows if str(r["valid_initial"]).lower() == "true"]
    if len(valid) < 32:
        raise ValueError(f"Expected at least 32 valid Stage 6B samples, found {len(valid)}")
    ids = [str(r["sample_id"]) for r in valid]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate Stage 6B sample IDs")
    return rows, valid


def _nearest_correlation(corr):
    corr = np.asarray(corr, float)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    vals, vecs = np.linalg.eigh(corr)
    vals = np.maximum(vals, 1e-7)
    psd = (vecs * vals) @ vecs.T
    scale = np.sqrt(np.maximum(np.diag(psd), 1e-12))
    psd = psd / np.outer(scale, scale)
    np.fill_diagonal(psd, 1.0)
    return psd


def generate_synthetic_rows(valid, n_new, seed):
    """Empirical Gaussian-copula sampling; preserves approximate rank dependence."""
    X = np.asarray([[float(r[k]) for k in UNCERTAIN_KEYS] for r in valid], float)
    if not np.all(np.isfinite(X)):
        raise ValueError("Non-finite Stage 6B uncertainty parameter")
    n, p = X.shape
    if np.any(np.ptp(X, axis=0) <= 1e-14):
        # Constant dimensions remain constant; copula calculation handles them.
        pass
    Z = np.zeros_like(X)
    for j in range(p):
        ranks = rankdata(X[:, j], method="average")
        u = np.clip(ranks / (n + 1.0), 1e-5, 1 - 1e-5)
        Z[:, j] = norm.ppf(u)
    corr = _nearest_correlation(np.corrcoef(Z, rowvar=False))
    eigval, eigvec = np.linalg.eigh(corr)
    root = eigvec @ np.diag(np.sqrt(np.maximum(eigval, 1e-8)))
    sampler = qmc.LatinHypercube(d=p, seed=seed, optimization="random-cd")
    u0 = np.clip(sampler.random(n_new), 1e-7, 1 - 1e-7)
    z0 = norm.ppf(u0)
    zc = z0 @ root.T
    uc = np.clip(norm.cdf(zc), 1e-7, 1 - 1e-7)
    Xnew = np.column_stack([np.quantile(X[:, j], uc[:, j], method="linear")
                            for j in range(p)])
    synthetic = []
    for i in range(n_new):
        row = {k: float(Xnew[i, j]) for j, k in enumerate(UNCERTAIN_KEYS)}
        row.update({"sample_id": f"S7P_SYN_{i+1:04d}", "valid_initial": "true"})
        synthetic.append(row)
    return synthetic, corr


def build_scenarios(valid, n_total, seed):
    n_base = min(n_total, len(valid))
    if n_base < len(valid):
        idx = np.linspace(0, len(valid)-1, n_base, dtype=int)
        base_rows = [valid[i] for i in idx]
    else:
        base_rows = valid
    n_new = n_total - n_base
    synthetic, source_corr = (generate_synthetic_rows(valid, n_new, seed)
                              if n_new else ([], np.eye(len(UNCERTAIN_KEYS))))
    scenarios = []
    for r in base_rows:
        x = {k: float(r[k]) for k in UNCERTAIN_KEYS}
        x.update({"sample_id": str(r["sample_id"]), "scenario_origin": "original_stage6b"})
        scenarios.append(x)
    for r in synthetic:
        x = {k: float(r[k]) for k in UNCERTAIN_KEYS}
        x.update({"sample_id": str(r["sample_id"]), "scenario_origin": "synthetic_gaussian_copula"})
        scenarios.append(x)
    rng = np.random.default_rng(seed + 101)
    # Balanced six-profile allocation; amplitudes/timing are stratified but reproducible.
    order = rng.permutation(n_total)
    profiles = [PROFILES[i % len(PROFILES)] for i in range(n_total)]
    profile_for = {}
    for ix, profile_idx in zip(order, profiles):
        profile_for[int(ix)] = profile_idx
    for i, s in enumerate(scenarios):
        s["forcing_profile"] = profile_for[i]
        s["load_step_fraction"] = float(rng.uniform(0.02, 0.05))
        s["fission_step_fraction"] = float(rng.uniform(0.01, 0.02))
        s["perturbation_onset_s"] = float(rng.uniform(0.5, 1.5))
        s["perturbation_recovery_s"] = float(rng.uniform(3.5, 4.8))
        # Sensitivity-only scenario parameter. Mapped only to block-coolant
        # conductance as a declared engineering proxy, not a validated correlation.
        s["legacy_convection_multiplier"] = float(
            LEGACY_CONVECTION_BASELINE * rng.uniform(1.0-LEGACY_CONVECTION_RELATIVE_BAND,
                                                      1.0+LEGACY_CONVECTION_RELATIVE_BAND))
    return scenarios, source_corr


def make_plant(module, scenario):
    thermal_factor = float(scenario["thermal_network_model_form_factor"])
    map_factor = float(scenario["component_map_model_form_factor"])
    reactor_params = {k: float(scenario[k]) * thermal_factor for k in REACTOR_KEYS}
    # Explicit local sensitivity mapping: legacy convection factor / nominal
    # legacy factor applied only to block-to-coolant conductance.
    conv_ratio = float(scenario["legacy_convection_multiplier"]) / LEGACY_CONVECTION_BASELINE
    reactor_params["G_block_coolant_W_K_each"] *= conv_ratio
    plant_params = {k: float(scenario[k]) for k in PLANT_KEYS}
    plant_params["compressor_map_flow_scale"] *= map_factor
    plant_params["turbine_map_flow_scale"] *= map_factor
    return module.CoupledDynamicPlantModel(reactor_parameters=reactor_params,
                                          plant_parameters=plant_params)


def classify_exception(exc):
    msg = f"{type(exc).__name__}: {exc}"
    low = msg.lower()
    if "timeout" in low or "wall-clock" in low:
        category = "numerical_stall_timeout"
    elif "nonphysical" in low or "polynomial" in low:
        category = "nonphysical_component_polynomial"
    elif "coordinate" in low or "map domain" in low or "map_x" in low or "map_y" in low:
        category = "component_map_boundary"
    elif "flow root" in low or "pressure closure" in low or "loop-flow" in low:
        category = "flow_pressure_closure"
    elif "nonfinite" in low or "integrator" in low or "integration" in low:
        category = "integrator_or_nonfinite"
    else:
        category = "other_model_or_numerical"
    return category, msg[:800]


def forcing(s, t):
    profile = s["forcing_profile"]
    onset, recovery = float(s["perturbation_onset_s"]), float(s["perturbation_recovery_s"])
    active = onset <= t < recovery
    fp = float(s["fission_power_multiplier"])
    load = float(s["generator_load_W"])
    if not active:
        return fp, load
    la, fa = float(s["load_step_fraction"]), float(s["fission_step_fraction"])
    if profile == "load_up": load *= 1 + la
    elif profile == "load_down": load *= 1 - la
    elif profile == "fission_up": fp *= 1 + fa
    elif profile == "fission_down": fp *= 1 - fa
    elif profile == "combined_same": load *= 1 + la; fp *= 1 + fa
    elif profile == "combined_opposite": load *= 1 + la; fp *= 1 - fa
    return fp, load


def checked_record(plant, s, t, y):
    y = np.asarray(y, float)
    if y.shape != (18,) or not np.all(np.isfinite(y)):
        raise ValueError("nonfinite state or unexpected state dimension")
    if np.min(y[7:12]) <= 0 or np.min(y[13:17]) <= 0 or y[12] <= 0:
        raise ValueError("nonphysical thermal or rotor state")
    fp, load = forcing(s, t + 1e-10)
    dy, d = plant.derivatives(float(t), y, fission_power_multiplier=fp,
                              generator_load_W=load)
    if not np.all(np.isfinite(dy)):
        raise ValueError("nonfinite derivative")
    if not bool(d["algebraic_cycle_iteration_converged"]):
        raise ValueError("pressure closure iteration not converged")
    if not bool(d["compressor_map_in_domain"]) or not bool(d["turbine_map_in_domain"]):
        raise ValueError("component map domain flag false")
    margin = 1.0
    for name, (lo, hi) in MAP_BOUNDS.items():
        v = float(d[name])
        if not math.isfinite(v) or not lo < v <= hi:
            raise ValueError(f"{name} coordinate boundary violation: {v}")
        margin = min(margin, min((v-lo)/(hi-lo), (hi-v)/(hi-lo)))
    for name in ("compressor_pressure_ratio", "turbine_pressure_ratio"):
        if not float(d[name]) > 1:
            raise ValueError(f"nonphysical {name}: {d[name]}")
    for name in OBSERVABLES:
        if name not in d or not math.isfinite(float(d[name])):
            raise ValueError(f"missing or non-finite observable: {name}")
    row = {"sample_id": s["sample_id"], "t_s": float(t),
           "scenario_origin": s["scenario_origin"], "forcing_profile": s["forcing_profile"],
           "fission_power_multiplier_command": fp, "generator_load_command_W": load,
           "load_step_fraction": s["load_step_fraction"],
           "fission_step_fraction": s["fission_step_fraction"],
           "perturbation_onset_s": s["perturbation_onset_s"],
           "perturbation_recovery_s": s["perturbation_recovery_s"],
           "legacy_convection_multiplier": s["legacy_convection_multiplier"],
           "legacy_multiplier_applied_to": "G_block_coolant_W_K_each (analyst-selected proxy)",
           "thermal_network_model_form_factor": s["thermal_network_model_form_factor"],
           "component_map_model_form_factor": s["component_map_model_form_factor"],
           "unallocated_boundary_term_W": BOUNDARY_DISCREPANCY_W,
           "unallocated_boundary_fraction_of_fission": BOUNDARY_DISCREPANCY_W/FISSION_REFERENCE_W,
           "fission_reference_W": FISSION_REFERENCE_W,
           "coolant_heat_reference_W": COOLANT_REFERENCE_W,
           "integrated_unallocated_boundary_discrepancy_J": BOUNDARY_DISCREPANCY_W*float(t),
           "rated_equilibrium_status": "NOT_ESTABLISHED",
           "initial_condition_interpretation": "admissible transient initial state; not rated equilibrium"}
    row.update({name: float(y[i]) for i, name in enumerate(STATE_NAMES)})
    for name in OBSERVABLES:
        if name in d: row[name] = float(d[name])
    for name in UNCERTAIN_KEYS:
        row[name] = float(s[name])
    row["minimum_normalized_map_coordinate_margin"] = margin
    return row


def _alarm(signum, frame):
    raise TimeoutError("scenario exceeded computation guard")


def run_scenario(module, s, horizons, dt):
    plant = make_plant(module, s)
    y = np.asarray(plant.initial_state(), float)
    y[17] = float(s["generator_load_W"])
    # Record initial derivative, explicitly without asserting equilibrium.
    fp0, load0 = forcing(s, 0.0)
    dy0, d0 = plant.derivatives(0.0, y, fission_power_multiplier=fp0,
                                generator_load_W=load0)
    initial_derivatives = {
        "initial_fuel_temperature_rate_K_s": float(dy0[7]),
        "initial_core_outlet_temperature_rate_K_s": float(dy0[11]),
        "initial_shaft_acceleration_rad_s2": float(dy0[12]),
        "initial_generator_power_rate_W_s": float(dy0[17]),
    }
    records, statuses = [], []
    first = checked_record(plant, s, 0.0, y)
    first.update(initial_derivatives)
    records.append(first)
    current = 0.0
    last_admitted = 0.0
    failure = None
    boundaries = sorted(set([0.0, *[float(s[k]) for k in ("perturbation_onset_s", "perturbation_recovery_s")], *horizons]))
    grid_base = np.arange(0.0, max(horizons)+dt*0.1, dt)
    grid = sorted(set([float(x) for x in grid_base if x <= max(horizons)+1e-8] + boundaries))
    # Each integration segment has constant forcing; split exactly at step boundaries.
    for b in boundaries[1:]:
        if b > max(horizons) + 1e-9: continue
        mid = 0.5*(current+b)
        fp, load = forcing(s, mid)
        seg_grid = [x for x in grid if current+1e-10 < x <= b+1e-10]
        if not seg_grid: seg_grid = [b]
        try:
            sol = solve_ivp(lambda t, q: plant.derivatives(t, q,
                               fission_power_multiplier=fp, generator_load_W=load)[0],
                            (current, b), y, method="BDF", t_eval=seg_grid,
                            rtol=1e-3, atol=1e-6, max_step=min(dt, 0.25))
            if not sol.success or sol.y.shape[1] != len(seg_grid):
                raise RuntimeError("integrator incomplete: " + str(sol.message))
            new_records = []
            for j, t in enumerate(sol.t):
                r = checked_record(plant, s, float(t), sol.y[:, j])
                r.update(initial_derivatives)
                new_records.append(r)
            records.extend(new_records)
            y = np.asarray(sol.y[:, -1], float)
            current = b
            last_admitted = b
            for h in horizons:
                if abs(h-b) < 1e-8:
                    statuses.append({"sample_id":s["sample_id"],"horizon_s":h,"admitted":True,
                                     "failure_category":"","failure_details":"",
                                     "last_completed_s":h,"saved_points":len(records)})
        except Exception as exc:
            failure = classify_exception(exc)
            for h in horizons:
                if h >= b-1e-8 and not any(x["horizon_s"]==h for x in statuses):
                    statuses.append({"sample_id":s["sample_id"],"horizon_s":h,"admitted":False,
                                     "failure_category":failure[0],"failure_details":failure[1],
                                     "last_completed_s":last_admitted,"saved_points":0})
            break
        finally:
            pass
    for h in horizons:
        if not any(x["horizon_s"]==h for x in statuses):
            statuses.append({"sample_id":s["sample_id"],"horizon_s":h,
                             "admitted":last_admitted>=h-1e-8,
                             "failure_category":"" if last_admitted>=h-1e-8 else (failure or ("unknown",""))[0],
                             "failure_details":"" if last_admitted>=h-1e-8 else (failure or ("",""))[1],
                             "last_completed_s":last_admitted,"saved_points":len(records)})
    # Export only the longest fully admitted prefix; no failed partial segment.
    for r in records:
        r["available_horizon_s"] = last_admitted
    records = [r for r in records if r["t_s"] <= last_admitted+1e-9]
    # Integrate reported plant residual separately from the unallocated 26 kW term.
    if records:
        cum = 0.0
        records[0]["cumulative_reported_plant_energy_residual_J"] = 0.0
        for i in range(1, len(records)):
            t0,t1=records[i-1]["t_s"],records[i]["t_s"]
            e0=float(records[i-1].get("whole_plant_energy_residual_W",0.0))
            e1=float(records[i].get("whole_plant_energy_residual_W",0.0))
            cum += 0.5*(e0+e1)*(t1-t0)
            records[i]["cumulative_reported_plant_energy_residual_J"] = cum
    for st in statuses:
        h=float(st["horizon_s"])
        subset=[r for r in records if float(r["t_s"])<=h+1e-9]
        if subset and st["admitted"]:
            st["max_abs_whole_plant_energy_residual_W"] = max(abs(float(r["whole_plant_energy_residual_W"])) for r in subset)
            st["max_abs_cycle_gas_energy_residual_W"] = max(abs(float(r["cycle_gas_energy_residual_W"])) for r in subset)
            st["max_abs_integrated_reported_plant_residual_J"] = max(abs(float(r.get("cumulative_reported_plant_energy_residual_J",0.0))) for r in subset)
            st["integrated_unallocated_boundary_discrepancy_J"] = BOUNDARY_DISCREPANCY_W*h
    return statuses, records



def _scenario_child(module, s, horizons, dt, conn):
    try:
        statuses, rows = run_scenario(module, s, horizons, dt)
        conn.send(("done", statuses, rows))
    except BaseException as exc:
        cat, detail = classify_exception(exc)
        try: conn.send(("error", cat, detail))
        except Exception: pass
    finally:
        conn.close()


def _run_one_with_alarm(module, s, horizons, dt):
    old_handler=None
    try:
        if hasattr(signal,"setitimer") and hasattr(signal,"SIGALRM"):
            old_handler=signal.signal(signal.SIGALRM,_alarm)
            signal.setitimer(signal.ITIMER_REAL,SCENARIO_TIMEOUT_S)
        return run_scenario(module,s,horizons,dt)
    except BaseException as exc:
        cat,detail=classify_exception(exc)
        statuses=[{"sample_id":s["sample_id"],"horizon_s":h,"admitted":False,
                   "failure_category":cat,"failure_details":detail,
                   "last_completed_s":0.0,"saved_points":0} for h in horizons]
        return statuses,[]
    finally:
        if old_handler is not None:
            signal.setitimer(signal.ITIMER_REAL,0.0)
            signal.signal(signal.SIGALRM,old_handler)


def _worker_batch_main(input_path, output_path):
    payload=json.loads(Path(input_path).read_text(encoding="utf-8"))
    module=load_model();results=[]
    for s in payload["scenarios"]:
        statuses,rows=_run_one_with_alarm(module,s,payload["horizons"],payload["dt"])
        results.append({"sample_id":s["sample_id"],"statuses":statuses,"rows":rows})
    Path(output_path).write_text(json.dumps({"results":results},allow_nan=False),encoding="utf-8")


def run_scenarios_in_batches(scenarios, horizons, dt, worker_dir, batch_size=4):
    """Run short batches in fresh processes to isolate accumulated solver state."""
    worker_dir=Path(worker_dir);worker_dir.mkdir(parents=True,exist_ok=True)
    all_results={}
    for batch_no,start in enumerate(range(0,len(scenarios),batch_size),1):
        batch=scenarios[start:start+batch_size]
        inpath=worker_dir/f"batch_{batch_no:03d}.input.json"
        outpath=worker_dir/f"batch_{batch_no:03d}.output.json"
        inpath.write_text(json.dumps({"scenarios":batch,"horizons":horizons,"dt":dt}),encoding="utf-8")
        if outpath.exists():outpath.unlink()
        env=os.environ.copy();env["OPENBLAS_NUM_THREADS"]="1";env["OMP_NUM_THREADS"]="1";env["MKL_NUM_THREADS"]="1"
        try:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker-batch",str(inpath),str(outpath)],
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                           timeout=120,env=env,check=False)
            payload=json.loads(outpath.read_text(encoding="utf-8")) if outpath.exists() else None
        except (subprocess.TimeoutExpired,json.JSONDecodeError,OSError):
            payload=None
        if payload and "results" in payload:
            for item in payload["results"]:all_results[item["sample_id"]]=(item["statuses"],item["rows"])
        else:
            for s in batch:
                st=[{"sample_id":s["sample_id"],"horizon_s":h,"admitted":False,
                     "failure_category":"batch_worker_timeout_or_error",
                     "failure_details":"isolated batch did not return a complete result",
                     "last_completed_s":0.0,"saved_points":0} for h in horizons]
                all_results[s["sample_id"]]=(st,[])
        for p in (inpath,outpath):
            if p.exists():p.unlink()
        print(f"  batch {batch_no}: {len(batch)} scenarios processed",flush=True)
    try:worker_dir.rmdir()
    except OSError:pass
    return all_results

def assign_splits(scenarios, seed):
    rng=np.random.default_rng(seed+303)
    split={}
    # Stratify by forcing profile when each profile has enough members;
    # tiny smoke tests use a global split to avoid empty train/validation groups.
    if min(sum(s["forcing_profile"]==p for s in scenarios) for p in PROFILES) >= 6:
        groups = [[s["sample_id"] for s in scenarios if s["forcing_profile"]==p] for p in PROFILES]
    else:
        groups = [[s["sample_id"] for s in scenarios]]
    for ids in groups:
        rng.shuffle(ids)
        n=len(ids); ntr=max(1,int(round(0.70*n))); nva=max(1,int(round(0.15*n))) if n>=3 else 0
        if ntr+nva>=n: ntr=max(1,n-nva-1)
        for i,sid in enumerate(ids):
            split[sid]="train" if i<ntr else ("validation" if i<ntr+nva else "test")
    return split


def write_csv(path, rows):
    if not rows:
        path.write_text("",encoding="utf-8"); return
    cols=list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore");w.writeheader();w.writerows(rows)


def coverage_report(scenarios, valid, split):
    source=np.asarray([[float(r[k]) for k in UNCERTAIN_KEYS] for r in valid])
    prod=np.asarray([[float(r[k]) for k in UNCERTAIN_KEYS] for r in scenarios])
    per={}; ranges=[]; bins=[]
    for j,k in enumerate(UNCERTAIN_KEYS):
        lo,hi=float(np.min(source[:,j])),float(np.max(source[:,j]))
        span=hi-lo
        cov=1.0 if span<=1e-12 else float((np.max(prod[:,j])-np.min(prod[:,j]))/span)
        edges=np.unique(np.quantile(source[:,j],np.linspace(0,1,6)))
        if len(edges)<2: occ=1
        else:
            b=np.digitize(prod[:,j],edges[1:-1],right=True)
            occ=len(set(int(x) for x in b))
        per[k]={"source_min":lo,"source_max":hi,"production_min":float(np.min(prod[:,j])),
                "production_max":float(np.max(prod[:,j])),"normalized_range_coverage":cov,
                "occupied_source_quantile_bins_5":occ}
        ranges.append(cov); bins.append(occ/5.0)
    profiles=Counter(s["forcing_profile"] for s in scenarios)
    splits=Counter(split[s["sample_id"]] for s in scenarios)
    split_profiles={sp:dict(Counter(s["forcing_profile"] for s in scenarios if split[s["sample_id"]]==sp))
                    for sp in ("train","validation","test")}
    # Rank-correlation fidelity of the generated production design relative to source.
    src_rank=np.column_stack([rankdata(source[:,j]) for j in range(source.shape[1])])
    prod_rank=np.column_stack([rankdata(prod[:,j]) for j in range(prod.shape[1])])
    src_corr=np.corrcoef(src_rank,rowvar=False)
    prod_corr=np.corrcoef(prod_rank,rowvar=False)
    corr_diff=float(np.nanmean(np.abs(src_corr-prod_corr)))
    return {"scenario_count":len(scenarios),"parameter_count":len(UNCERTAIN_KEYS),
            "mean_absolute_rank_correlation_difference_vs_source":corr_diff,
            "mean_normalized_parameter_range_coverage":float(np.mean(ranges)),
            "mean_occupied_source_quantile_bin_fraction":float(np.mean(bins)),
            "per_parameter":per,"forcing_profile_counts":dict(profiles),
            "split_counts":dict(splits),"split_profile_counts":split_profiles}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n",type=int,default=N_PRODUCTION,help="number of production scenarios; default 256")
    ap.add_argument("--horizons",default="2,5",help="increasing horizons; default 2,5 seconds")
    ap.add_argument("--dt",type=float,default=0.5)
    ap.add_argument("--seed",type=int,default=SEED)
    ap.add_argument("--out",default=str(OUT))
    args=ap.parse_args()
    try: horizons=[float(x.strip()) for x in args.horizons.split(",")]
    except ValueError: ap.error("invalid --horizons")
    if args.n<4 or not horizons or any(not math.isfinite(x) or x<=0 for x in horizons): ap.error("invalid scenario count or horizons")
    if any(b<=a for a,b in zip(horizons,horizons[1:])): ap.error("horizons must be increasing")
    if any(abs(x/args.dt-round(x/args.dt))>1e-8 for x in horizons): ap.error("each horizon must be a multiple of dt")
    if horizons[0] <= 0 or horizons[-1] > 10: ap.error("horizons must be <=10 seconds")
    all_rows,valid=load_source()
    scenarios,source_corr=build_scenarios(valid,args.n,args.seed)
    ids=[s["sample_id"] for s in scenarios]
    if len(set(ids))!=len(ids): raise RuntimeError("scenario IDs are not unique")
    param_matrix=np.asarray([[float(s[k]) for k in UNCERTAIN_KEYS] for s in scenarios])
    if len(np.unique(np.round(param_matrix, 12), axis=0)) != len(scenarios):
        raise RuntimeError("duplicate parameter vectors detected in production scenario design")
    split=assign_splits(scenarios,args.seed)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    status_rows=[];trajectory_rows=[];start=time.time()
    for i,s in enumerate(scenarios,1):
        print(f"Designed scenario {i}/{len(scenarios)}: {s['sample_id']} | {s['forcing_profile']} | {s['scenario_origin']}",flush=True)
    batch_results=run_scenarios_in_batches(scenarios,horizons,args.dt,out/"_workers",batch_size=1)
    for s in scenarios:
        statuses,rows=batch_results[s["sample_id"]]
        for r in statuses:
            r["split"]=split[s["sample_id"]];r["forcing_profile"]=s["forcing_profile"]
            r["scenario_origin"]=s["scenario_origin"]
            r["legacy_convection_multiplier"]=s["legacy_convection_multiplier"]
        for r in rows:r["split"]=split[s["sample_id"]]
        status_rows.extend(statuses);trajectory_rows.extend(rows)
    # Integrity checks and derived diagnostics.
    group_leakage=any(len({r["split"] for r in status_rows if r["sample_id"]==sid})>1 for sid in ids)
    duplicates=len({(r["sample_id"],float(r["t_s"])) for r in trajectory_rows})!=len(trajectory_rows)
    monotonic=True
    for sid in ids:
        ts=[float(r["t_s"]) for r in trajectory_rows if r["sample_id"]==sid]
        if ts and np.any(np.diff(ts)<=0): monotonic=False
    if group_leakage or duplicates or not monotonic: raise RuntimeError("Data integrity gate failed")
    cov=coverage_report(scenarios,valid,split)
    for h in horizons:
        sub=[r for r in status_rows if abs(float(r["horizon_s"])-h)<1e-9]
        cov.setdefault("horizon_acceptance",{})[str(h)]={
            "accepted":sum(bool(r["admitted"]) for r in sub),"rejected":sum(not bool(r["admitted"]) for r in sub),
            "failure_categories":dict(Counter(r["failure_category"] for r in sub if not r["admitted"]))}
    cov["split_leakage_detected"]=group_leakage
    cov["duplicate_sample_time_rows"]=duplicates
    cov["monotonic_time_per_trajectory"]=monotonic
    cov["exported_unique_trajectories"]=len({r["sample_id"] for r in trajectory_rows})
    cov["exported_time_state_rows"]=len(trajectory_rows)
    cov["split_profile_counts"]={sp:dict(Counter(s["forcing_profile"] for s in scenarios if split[s["sample_id"]]==sp))
                                  for sp in ("train","validation","test")}
    # Scenario parameters table retains all uncertain inputs and discrepancy metadata.
    param_rows=[]
    for s in scenarios:
        p=dict(s);p["split"]=split[s["sample_id"]]
        p["unallocated_boundary_term_W"]=BOUNDARY_DISCREPANCY_W
        p["unallocated_boundary_fraction_of_fission"]=BOUNDARY_DISCREPANCY_W/FISSION_REFERENCE_W
        p["legacy_multiplier_mapping"]="G_block_coolant_W_K_each; analyst-selected proxy; not source-validated"
        p["legacy_multiplier_overlap_warning"]="May overlap with thermal_network_model_form_factor"
        p["rated_equilibrium_status"]="NOT_ESTABLISHED"
        param_rows.append(p)
    write_csv(out/"scenario_parameters.csv",param_rows)
    write_csv(out/"simulation_horizon_status.csv",status_rows)
    write_csv(out/"simulated_transient_trajectories.csv",trajectory_rows)
    manifest={
        "stage":"7E production dataset generation",
        "created_utc":datetime.now(timezone.utc).isoformat(),"seed":args.seed,
        "scenario_count":len(scenarios),"original_stage6b_scenarios":min(len(valid),len(scenarios)),
        "synthetic_gaussian_copula_scenarios":max(0,len(scenarios)-len(valid)),
        "copula_method":"rank-Gaussian copula with empirical marginal quantiles; approximate dependence preservation; no extrapolation beyond Stage 6B marginal ranges",
        "source_stage6b_sha256":sha256(SOURCE_CSV),"file74_sha256":sha256(MODEL_FILE),
        "uncertain_parameters":list(UNCERTAIN_KEYS),"horizons_s":horizons,"dt_s":args.dt,
        "surrogate_input_candidates":["time_s","fission_power_multiplier_command","generator_load_command_W",*UNCERTAIN_KEYS,"legacy_convection_multiplier"],
        "diagnostic_only_fields":["unallocated_boundary_term_W","integrated_unallocated_boundary_discrepancy_J","whole_plant_energy_residual_W","cumulative_reported_plant_energy_residual_J"],
        "forcing_profiles":dict(Counter(s["forcing_profile"] for s in scenarios)),
        "forcing_amplitude_ranges":{"load_fraction":[0.02,0.05],"fission_fraction":[0.01,0.02],
                                    "onset_s":[0.5,1.5],"recovery_s":[3.5,4.8]},
        "boundary_discrepancy":{"fission_reference_W":FISSION_REFERENCE_W,
            "coolant_heat_reference_W":COOLANT_REFERENCE_W,"unallocated_term_W":BOUNDARY_DISCREPANCY_W,
            "fraction_of_fission":BOUNDARY_DISCREPANCY_W/FISSION_REFERENCE_W,
            "treatment":"recorded as separate diagnostic feature and cumulative equivalent; not allocated to a heat sink and not inserted into plant RHS"},
        "legacy_convection_multiplier":{"nominal":LEGACY_CONVECTION_BASELINE,
            "relative_range":[0.95,1.05],"mapping":"multiplier/nominal applied to G_block_coolant_W_K_each only",
            "status":"analyst-selected sensitivity proxy; not a source-validated correlation; possible overlap with broad thermal-network factor"},
        "initial_conditions":"File 74 initial_state() used; rated equilibrium not asserted; initial derivatives recorded",
        "diagnostic_fields_not_added_to_plant_rhs":["unallocated_boundary_term_W","integrated_unallocated_boundary_discrepancy_J","whole_plant_energy_residual_W"],
        "split_method":"stratified by forcing profile; scenario-level groups; no trajectory/time-row splitting",
        "split_counts":dict(Counter(split.values())),"coverage":cov,
        "model_interpretation":"emulator dataset for documented reduced-order reference model, not experimentally validated plant truth",
        "physical_validation":"NOT ESTABLISHED","certified_safety_limits":"NOT ESTABLISHED",
        "elapsed_wall_time_s":time.time()-start,
        "limitations":[
            "Synthetic scenarios preserve approximate rank dependence and empirical marginal ranges; they are not independent measurements or new physics evidence.",
            "Gaussian-copula dependence is an approximation based on 128 Stage 6B samples.",
            "The 26 kW term is a fixed diagnostic discrepancy, not a stochastic heat-loss model.",
            "The 1.099704 multiplier mapping to block-coolant conductance is an analyst-selected sensitivity proxy; its physical mapping is not uniquely established and may overlap with thermal-network model-form uncertainty.",
            "The 1.099704 +/-5% variation is a sensitivity design, not a measured probability law.",
            "The dataset emulates File 74 and does not establish physical plant validation, rated equilibrium, or nuclear safety certification.",
            "Model-map coordinate bounds are numerical admissibility limits, not certified hardware safety limits."
        ]}
    (out/"scenario_coverage_report.json").write_text(json.dumps(cov,indent=2),encoding="utf-8")
    (out/"simulation_dataset_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("="*76);print("STAGE 7E PRODUCTION DATASET GENERATION");print("="*76)
    print(f"Stage 6B original valid scenarios : {len(valid)}")
    print(f"Synthetic copula scenarios        : {max(0,len(scenarios)-len(valid))}")
    print(f"Total distinct scenarios          : {len(scenarios)}")
    for h in horizons:
        x=cov["horizon_acceptance"][str(h)]
        print(f"{h:g}s accepted/rejected            : {x['accepted']}/{x['rejected']} | {x['failure_categories']}")
    print(f"Exported trajectories/rows         : {cov['exported_unique_trajectories']}/{len(trajectory_rows)}")
    print(f"Profiles                           : {dict(Counter(s['forcing_profile'] for s in scenarios))}")
    print(f"Train/validation/test              : {dict(Counter(split.values()))}")
    print(f"Mean normalized parameter coverage : {cov['mean_normalized_parameter_range_coverage']:.4f}")
    print(f"Mean occupied quantile bins        : {cov['mean_occupied_source_quantile_bin_fraction']:.4f}")
    print(f"Mean abs rank-correlation difference: {cov['mean_absolute_rank_correlation_difference_vs_source']:.4f}")
    print(f"Leakage/duplicates/monotonicity    : {group_leakage}/{duplicates}/{monotonic}")
    print("26 kW boundary discrepancy         : RECORDED, NOT ALLOCATED")
    print("Legacy multiplier                  : +/-5% sensitivity proxy; mapping disclosed")
    print("Rated equilibrium                  : NOT ESTABLISHED")
    print("Physical validation/safety limits  : NOT ESTABLISHED")
    print(f"Outputs                            : {out}")

if __name__=="__main__":
    if len(sys.argv)>=4 and sys.argv[1]=="--worker-batch":
        _worker_batch_main(sys.argv[2],sys.argv[3])
    else:
        main()
