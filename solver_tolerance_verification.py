#!/usr/bin/env python3
"""
Stage 8B final numerical qualification:
1) Solver-tolerance convergence at fixed dt=0.0625 s.
2) Focused stress check on the largest initial core-outlet temperature derivatives.

Uses the actual File 74 plant and Stage 7E parameter table/status file.
Does not modify File 74, Stage 7E data, or Stage 8A training data.
"""
import argparse, csv, importlib.util, json, math, sys, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

HERE = Path(__file__).resolve().parent
BASE_SCRIPT = HERE / "temporal_resolution_convergence.py"
PARAMS = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "scenario_parameters.csv"
STATUS = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "simulation_horizon_status.csv"
OUT = HERE / "solver_tolerance_verification"

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=0.0625)
    ap.add_argument("--max-scenarios", type=int, default=0,
                    help="Optional smoke cap; default runs all representative plus stress cases")
    args = ap.parse_args()
    base = load_module(BASE_SCRIPT, "stage8b_base_convergence")
    stage7 = base.load_stage7()
    model = stage7.load_model()
    scenarios = base.read_parameters(stage7, Path(PARAMS), Path(STATUS), args.horizon)
    medoids = base.select_representatives(scenarios, stage7.UNCERTAIN_KEYS)

    # Rank all admitted cases by initial core-outlet derivative, then add
    # the three most demanding distinct cases to the representative set.
    ranked = []
    for s in scenarios:
        plant = stage7.make_plant(model, s)
        y = np.asarray(plant.initial_state(), dtype=float)
        y[17] = float(s["generator_load_W"])
        fp, load = stage7.forcing(s, 0.0)
        dy, diag = plant.derivatives(0.0, y, fission_power_multiplier=fp,
                                     generator_load_W=load)
        ranked.append((abs(float(dy[11])), s))
    ranked.sort(key=lambda z: z[0], reverse=True)
    chosen = {str(s["sample_id"]): s for s in medoids}
    stress_added = []
    for score, s in ranked:
        sid = str(s["sample_id"])
        if sid not in chosen:
            chosen[sid] = s
            stress_added.append({"sample_id": sid,
                                 "abs_initial_core_outlet_derivative_K_s": score})
        if len(stress_added) >= 3:
            break
    selected = list(chosen.values())
    if args.max_scenarios > 0:
        selected = selected[:args.max_scenarios]

    # Same output grid and maximum internal step; only solver tolerances vary.
    tolerance_sets = [
        ("baseline", 1e-6, 1e-9),
        ("tight", 1e-8, 1e-11),
        ("very_tight", 1e-10, 1e-13),
    ]
    outdir = HERE / OUT
    outdir.mkdir(parents=True, exist_ok=True)
    rows, statuses = [], []
    start = time.time()
    print("="*76)
    print("STAGE 8B FINAL NUMERICAL CHECK")
    print(f"Scenarios: {len(selected)} | horizon: {args.horizon}s | dt: {args.dt}s")
    print("BDF tolerance sets: 1e-6/1e-9, 1e-8/1e-11, 1e-10/1e-13")
    print("="*76, flush=True)

    for ix, s in enumerate(selected, 1):
        sid = str(s["sample_id"])
        runs = {}
        try:
            for label, rtol, atol in tolerance_sets:
                t0 = time.time()
                result = base.integrate(stage7, model, s, args.horizon,
                                        args.dt, rtol, atol)
                runs[label] = result
                print(f"[{ix}/{len(selected)}] {sid} {label}: "
                      f"{len(result[0])} points, {time.time()-t0:.1f}s", flush=True)

            ref = runs["very_tight"]
            for label in ("baseline", "tight"):
                cmp_rows = base.compare(sid, args.dt, runs[label], ref, runs[label][0])
                for r in cmp_rows:
                    r["tolerance_case"] = label
                    r["reference_tolerance"] = "very_tight"
                    rows.append(r)
            statuses.append({"sample_id": sid, "status": "completed", "failure": ""})
        except Exception as exc:
            statuses.append({"sample_id": sid, "status": "failed",
                             "failure": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED {sid}: {type(exc).__name__}: {exc}", flush=True)

    def write_csv(path, data):
        if not data:
            path.write_text("", encoding="utf-8")
            return
        cols = list(dict.fromkeys(k for r in data for k in r))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader(); w.writerows(data)

    write_csv(outdir/"solver_tolerance_metrics.csv", rows)
    write_csv(outdir/"solver_tolerance_status.csv", statuses)

    aggregates = {}
    for label in ("baseline", "tight"):
        subset = [r for r in rows if r["tolerance_case"] == label]
        aggregates[label] = {
            "metric_count": len(subset),
            "median_max_relative_difference_percent":
                float(np.median([r["max_relative_difference_percent"] for r in subset])) if subset else None,
            "maximum_max_relative_difference_percent":
                float(max(r["max_relative_difference_percent"] for r in subset)) if subset else None,
            "max_absolute_difference_by_quantity": {
                q: max(float(r["max_absolute_difference"]) for r in subset if r["quantity"] == q)
                for q in sorted({r["quantity"] for r in subset})
            }
        }
    complete = sum(r["status"] == "completed" for r in statuses)
    summary = {
        "stage": "8B final solver-tolerance qualification",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_s": args.horizon, "fixed_dt_s": args.dt,
        "tolerance_sets": [{"label": n, "rtol": r, "atol": a} for n,r,a in tolerance_sets],
        "production_admitted_scenarios": len(scenarios),
        "medoid_scenarios": len(medoids),
        "additional_high_initial_core_outlet_derivative_scenarios": stress_added,
        "selected_scenarios": len(selected),
        "completed_scenarios": complete, "failed_scenarios": len(statuses)-complete,
        "aggregate_errors_vs_very_tight": aggregates,
        "scenario_status": statuses,
        "interpretation": (
            "Fixed-grid solver-tolerance sensitivity of the File 74 reduced-order model. "
            "Very-tight BDF output is a numerical comparator, not physical truth. "
            "This does not establish physical time-scale adequacy or safety."
        ),
        "elapsed_wall_time_s": time.time()-start
    }
    (outdir/"solver_tolerance_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("-"*76)
    print(f"Completed: {complete}/{len(statuses)}; failed: {len(statuses)-complete}")
    print("Outputs:", outdir)
    print("No training or source-file modification performed.")

if __name__ == "__main__":
    main()
