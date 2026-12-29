#!/usr/bin/env python3
"""Stage 8B: temporal-resolution convergence using the actual File 74 plant.

Reads the existing Stage 7E scenario_parameters.csv. It selects
one parameter-space medoid per forcing-profile/scenario-origin stratum,
then runs each selected case at dt=0.5, 0.25, 0.125 and 0.0625 s.

File 74, Stage 7E outputs and training data are never modified. The finest
resolution is a numerical comparator, not physical truth.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
STAGE7 = HERE / "transient_dataset_generation.py"
PARAMS = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "scenario_parameters.csv"
STATUS = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "simulation_horizon_status.csv"
OUT_DEFAULT = HERE / "temporal_convergence"
STATE_NAMES = (
    "reactor_power_state", *[f"delayed_precursor_group_{i}" for i in range(1, 7)],
    "fuel_temperature_K", "block_temperature_1_K", "block_temperature_2_K",
    "block_temperature_3_K", "core_outlet_temperature_K", "shaft_speed_rad_s",
    "recuperator_wall_1_K", "recuperator_wall_2_K", "recuperator_wall_3_K",
    "radiator_temperature_K", "generator_electrical_power_W",
)
OBS = (
    "cycle_mass_flow_kg_s", "compressor_pressure_ratio", "turbine_pressure_ratio",
    "compressor_power_W", "turbine_power_W", "whole_plant_energy_residual_W",
    "cycle_gas_energy_residual_W", "cycle_pressure_closure_residual_MPa",
    "generator_power_W", "compressor_inlet_temperature_K",
)
FLOORS = {"reactor_power_state": 1e-8}
FLOORS.update({n: 1.0 for n in STATE_NAMES if n.endswith("_K") or n == "shaft_speed_rad_s"})
FLOORS["generator_electrical_power_W"] = 1.0


def sha256(path):
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(path)


def load_stage7():
    if not STAGE7.is_file():
        raise FileNotFoundError(f"Missing Stage 7E generator: {STAGE7}")
    spec = importlib.util.spec_from_file_location("stage7e_stage8b", STAGE7)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_parameters(stage7, path, status_path, horizon):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing existing Stage 7E parameter table: {path}\n"
            "Run Stage 7E first or pass its CSV path using --parameters."
        )
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Stage 7E parameter table is empty")
    required = (
        "sample_id", "forcing_profile", "scenario_origin", "load_step_fraction",
        "fission_step_fraction", "perturbation_onset_s", "perturbation_recovery_s",
        "legacy_convection_multiplier", *stage7.UNCERTAIN_KEYS,
    )
    missing = [k for k in required if k not in rows[0]]
    if missing:
        raise ValueError("Missing CSV fields: " + ", ".join(missing))
    if not status_path.is_file():
        raise FileNotFoundError(
            f"Missing Stage 7E horizon-status table: {status_path}. "
            "The convergence test must select scenarios admitted to the requested horizon."
        )
    with status_path.open(newline="", encoding="utf-8") as f:
        status_rows = list(csv.DictReader(f))
    admitted_ids = {
        r["sample_id"] for r in status_rows
        if abs(float(r["horizon_s"]) - horizon) < 1e-9
        and str(r["admitted"]).strip().lower() in ("true", "1", "yes")
    }
    if not admitted_ids:
        raise ValueError(f"No Stage 7E scenarios were admitted to {horizon:g} s.")

    result = []
    for row in rows:
        if row["sample_id"] not in admitted_ids:
            continue
        s = dict(row)
        for k in (*stage7.UNCERTAIN_KEYS, "load_step_fraction",
                  "fission_step_fraction", "perturbation_onset_s",
                  "perturbation_recovery_s", "legacy_convection_multiplier"):
            s[k] = float(s[k])
            if not math.isfinite(s[k]):
                raise ValueError(f"Non-finite {k} in {s['sample_id']}")
        result.append(s)
    if len({s["sample_id"] for s in result}) != len(result):
        raise ValueError("Duplicate sample IDs in production parameter table")
    return result


def select_representatives(scenarios, keys):
    groups = defaultdict(list)
    for s in scenarios:
        groups[(s["forcing_profile"], s["scenario_origin"])].append(s)
    selected = []
    for _, group in sorted(groups.items()):
        if len(group) == 1:
            selected.append(group[0])
            continue
        x = np.asarray([[s[k] for k in keys] for s in group], dtype=float)
        med = np.median(x, axis=0)
        span = np.ptp(x, axis=0)
        span[span < 1e-12] = 1.0
        d = np.sqrt(np.mean(((x - med) / span) ** 2, axis=1))
        selected.append(group[int(np.argmin(d))])
    return selected


def integrate(stage7, model_module, scenario, horizon, dt, rtol, atol):
    plant = stage7.make_plant(model_module, scenario)
    y = np.asarray(plant.initial_state(), dtype=float)
    y[17] = float(scenario["generator_load_W"])
    if y.shape != (18,) or not np.all(np.isfinite(y)):
        raise ValueError("Invalid initial state")

    onset = float(scenario["perturbation_onset_s"])
    recovery = float(scenario["perturbation_recovery_s"])
    if not (0 < onset < recovery):
        raise ValueError("Invalid forcing onset/recovery times")

    regular = np.arange(0.0, horizon + dt * 0.5, dt)
    grid = sorted(set([float(x) for x in regular if x <= horizon + 1e-9]
                      + [0.0, min(onset, horizon), min(recovery, horizon), horizon]))
    bounds = sorted(set([0.0, min(onset, horizon), min(recovery, horizon), horizon]))

    times, states, diagnostics = [0.0], [y.copy()], [
        stage7.checked_record(plant, scenario, 0.0, y)
    ]
    current = 0.0
    for end in bounds[1:]:
        if end <= current + 1e-12:
            continue
        fp, load = stage7.forcing(scenario, 0.5 * (current + end))
        t_eval = [t for t in grid if current + 1e-10 < t <= end + 1e-10]
        if not t_eval:
            t_eval = [end]
        sol = solve_ivp(
            lambda t, q: plant.derivatives(
                t, q, fission_power_multiplier=fp, generator_load_W=load
            )[0],
            (current, end), y, method="BDF", t_eval=t_eval,
            rtol=rtol, atol=atol, max_step=dt,
        )
        if not sol.success or sol.y.shape[1] != len(t_eval):
            raise RuntimeError(f"BDF integration incomplete: {sol.message}")
        for j, t in enumerate(sol.t):
            state = np.asarray(sol.y[:, j], dtype=float)
            diag = stage7.checked_record(plant, scenario, float(t), state)
            times.append(float(t)); states.append(state.copy()); diagnostics.append(diag)
        y = np.asarray(sol.y[:, -1], dtype=float)
        current = end

    times = np.asarray(times)
    states = np.asarray(states)
    if np.any(np.diff(times) <= 0) or abs(times[-1] - horizon) > 1e-8:
        raise RuntimeError("Output grid is non-monotonic or horizon incomplete")
    if not np.all(np.isfinite(states)):
        raise RuntimeError("Non-finite state encountered")
    return times, states, diagnostics


def at_times(times, values, target):
    ix = np.searchsorted(times, target)
    if np.any(ix >= len(times)) or not np.allclose(times[ix], target, rtol=0, atol=1e-8):
        raise RuntimeError("Resolution grids are not nested at comparison times")
    return values[ix]


def compare(sample_id, dt, coarse, fine, common_times):
    tc, yc, dc = coarse
    tf, yf, df = fine
    yc = at_times(tc, yc, common_times)
    yf = at_times(tf, yf, common_times)
    out = []
    for i, name in enumerate(STATE_NAMES):
        delta = np.abs(yc[:, i] - yf[:, i])
        scale = max(float(np.max(np.abs(yf[:, i]))), FLOORS.get(name, 1e-12))
        out.append({
            "sample_id": sample_id, "dt_s": dt, "quantity_type": "state",
            "quantity": name, "max_absolute_difference": float(delta.max()),
            "max_relative_difference_percent": float(delta.max() / scale * 100),
            "reference_scale": scale,
        })
    dcf = {round(float(r["t_s"]), 10): r for r in dc}
    dff = {round(float(r["t_s"]), 10): r for r in df}
    for name in OBS:
        delta, refs = [], []
        for t in common_times:
            k = round(float(t), 10)
            a, b = float(dcf[k][name]), float(dff[k][name])
            delta.append(abs(a - b)); refs.append(abs(b))
        scale = max(max(refs), 1e-9)
        out.append({
            "sample_id": sample_id, "dt_s": dt, "quantity_type": "observable",
            "quantity": name, "max_absolute_difference": max(delta),
            "max_relative_difference_percent": max(delta) / scale * 100,
            "reference_scale": scale,
        })
    return out


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8"); return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parameters", default=str(PARAMS))
    p.add_argument("--status", default=str(STATUS))
    p.add_argument("--out", default=str(OUT_DEFAULT))
    p.add_argument("--horizon", type=float, default=5.0)
    p.add_argument("--dt-levels", default="0.5,0.25,0.125,0.0625")
    p.add_argument("--rtol", type=float, default=1e-6)
    p.add_argument("--atol", type=float, default=1e-9)
    p.add_argument("--max-scenarios", type=int, default=0,
                   help="Optional cap after representative selection; 0 = all strata")
    a = p.parse_args()
    dts = tuple(float(x.strip()) for x in a.dt_levels.split(","))
    if len(dts) < 2 or any(x <= 0 or not math.isfinite(x) for x in dts):
        p.error("Provide at least two positive finite dt levels")
    if any(x <= y for x, y in zip(dts, dts[1:])):
        p.error("dt levels must be ordered coarsest to finest")
    if a.horizon <= 0 or any(abs(a.horizon / d - round(a.horizon / d)) > 1e-8 for d in dts):
        p.error("Horizon must be positive and an exact multiple of every dt")
    if a.rtol <= 0 or a.atol <= 0:
        p.error("rtol and atol must be positive")

    param_path = Path(a.parameters).resolve()
    outdir = Path(a.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    stage7 = load_stage7()
    model_module = stage7.load_model()
    status_path = Path(a.status).resolve()
    all_scenarios = read_parameters(stage7, param_path, status_path, a.horizon)
    scenarios = select_representatives(all_scenarios, stage7.UNCERTAIN_KEYS)
    if a.max_scenarios > 0:
        scenarios = scenarios[:a.max_scenarios]

    print("=" * 72)
    print("STAGE 8B: TEMPORAL-RESOLUTION CONVERGENCE")
    print(f"Stage 7E scenarios: {len(all_scenarios)} | selected: {len(scenarios)}")
    print(f"dt levels: {dts} s | horizon: {a.horizon} s")
    print(f"BDF tolerances: rtol={a.rtol:g}, atol={a.atol:g}; max_step=dt")
    print("=" * 72, flush=True)

    started = time.time()
    trajectories, metrics, statuses = [], [], []
    for n, s in enumerate(scenarios, 1):
        sid = s["sample_id"]
        print(f"[{n}/{len(scenarios)}] {sid} | {s['forcing_profile']} | {s['scenario_origin']}", flush=True)
        runs = {}
        try:
            for dt in dts:
                t0 = time.time()
                runs[dt] = integrate(stage7, model_module, s, a.horizon, dt, a.rtol, a.atol)
                print(f"  dt={dt:g}: {len(runs[dt][0])} points, {time.time()-t0:.1f}s", flush=True)
                tt, yy, dd = runs[dt]
                for t, state, diag in zip(tt, yy, dd):
                    row = {"sample_id": sid, "forcing_profile": s["forcing_profile"],
                           "scenario_origin": s["scenario_origin"], "dt_s": dt, "t_s": float(t)}
                    row.update({name: float(state[i]) for i, name in enumerate(STATE_NAMES)})
                    row.update({name: float(diag[name]) for name in OBS})
                    trajectories.append(row)
            fine = runs[dts[-1]]
            for dt in dts[:-1]:
                metrics.extend(compare(sid, dt, runs[dt], fine, runs[dt][0]))
            statuses.append({"sample_id": sid, "forcing_profile": s["forcing_profile"],
                             "scenario_origin": s["scenario_origin"], "status": "completed", "failure": ""})
        except Exception as exc:
            statuses.append({"sample_id": sid, "forcing_profile": s["forcing_profile"],
                             "scenario_origin": s["scenario_origin"], "status": "failed",
                             "failure": f"{type(exc).__name__}: {exc}"})
            print(f"  FAILED: {type(exc).__name__}: {exc}", flush=True)

    write_csv(outdir / "temporal_convergence_trajectories.csv", trajectories)
    write_csv(outdir / "temporal_convergence_metrics.csv", metrics)
    write_csv(outdir / "temporal_convergence_scenario_status.csv", statuses)

    aggregate = {}
    for dt in dts[:-1]:
        subset = [r for r in metrics if abs(float(r["dt_s"]) - dt) < 1e-12]
        aggregate[str(dt)] = {
            "metric_count": len(subset),
            "median_max_relative_difference_percent":
                float(np.median([r["max_relative_difference_percent"] for r in subset])) if subset else None,
            "maximum_max_relative_difference_percent":
                float(max(r["max_relative_difference_percent"] for r in subset)) if subset else None,
        }
    complete = sum(r["status"] == "completed" for r in statuses)
    summary = {
        "stage": "8B temporal-resolution convergence",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parameter_csv": str(param_path), "parameter_csv_sha256": sha256(param_path),
        "horizon_status_csv": str(status_path), "horizon_status_csv_sha256": sha256(status_path),
        "stage7_generator": str(STAGE7), "stage7_sha256": sha256(STAGE7),
        "file74": str(stage7.MODEL_FILE), "file74_sha256": sha256(stage7.MODEL_FILE),
        "production_scenarios": len(all_scenarios), "selected_scenarios": len(scenarios),
        "completed_scenarios": complete, "failed_scenarios": len(statuses)-complete,
        "horizon_s": a.horizon, "dt_levels_s": list(dts),
        "solver": {"method": "BDF", "rtol": a.rtol, "atol": a.atol,
                   "max_step": "dt", "forcing_boundaries": "exactly segmented"},
        "finest_reference_dt_s": dts[-1],
        "aggregate_errors_vs_finest": aggregate, "scenario_status": statuses,
        "interpretation": (
            "Numerical convergence assessment of the File 74 reduced-order plant. "
            "The finest-resolution trajectory is a numerical comparator, not physical truth. "
            "No physical validation or safety certification is implied."
        ),
        "elapsed_wall_time_s": time.time() - started,
    }
    (outdir / "temporal_convergence_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("-" * 72)
    print(f"Completed: {complete}/{len(statuses)} | failed: {len(statuses)-complete}")
    print(f"Trajectories: {len(trajectories)} rows | metrics: {len(metrics)}")
    print(f"Outputs: {outdir}")
    print("No training performed. File 74 and Stage 7E data were not modified.")
    print("Review state-specific metrics before accepting a temporal resolution.")


if __name__ == "__main__":
    main()
