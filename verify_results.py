"""Read-only verification of archived numerical evidence for the manuscript."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import pandas as pd
import hexe_properties as hp

ROOT = Path(__file__).resolve().parent

def load_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))

def digest(name):
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(ROOT / name)

def main():
    qiu = pd.read_csv(ROOT / "reference_model_verification/thermophysical_property_verification/qiu_density_comparison.csv")
    pred = []
    for row in qiu.itertuples():
        mm = row.x * 4.0026 + (1 - row.x) * 131.293
        b = hp.mixture_second_virial(row.T, row.x, hp.hexe_cross_second_virial(row.T))
        c = hp.mixture_third_virial(row.T, row.x)
        pred.append(hp.virial_density_from_coefficients(row.T, row.P, b, c, mm))
    np.testing.assert_allclose(pred, qiu.rho_virial, rtol=1e-9, atol=1e-9)
    errors = np.abs((np.array(pred) - qiu.rho) / qiu.rho) * 100
    assert len(qiu) == 240
    print("Density MAPE (%):", round(float(errors.mean()), 3))
    for x in sorted(qiu.x.unique()):
        print(f"  helium fraction {x}: {errors[qiu.x == x].mean():.3f}%")

    with np.load(ROOT / "surrogate_data/normalized_surrogate_dataset.npz", allow_pickle=False) as a:
        assert a["Y"].shape == (256, 13, 19)
        print("Dataset target shape:", a["Y"].shape)
        print("Scenario allocation:", dict(zip(*np.unique(a["split"], return_counts=True))))
    comp = load_json("surrogate_data/model_comparison/surrogate_comparison_report.json")
    print("Test normalized MSE:")
    for name, model in comp["models"].items():
        print(f"  {name}: {model['test_normalized_mse']:.5f}")

    report = load_json("control_readiness/rolling_window_uncertainty_report.json")
    assets = {
        "checkpoint_sha256": "control_readiness/control_oriented_conditional_fno.pt",
        "file74_sha256": "coupled_reactor_brayton_model.py",
        "stage7_script_sha256": "transient_dataset_generation.py",
        "stage9c_architecture_script_sha256": "control_surrogate_architecture.py",
        "validation_script_sha256": "rolling_window_uncertainty_validation.py",
    }
    for key, path in assets.items():
        assert digest(path) == report[key], f"SHA-256 mismatch: {path}"
    rows = pd.read_csv(ROOT / "control_readiness/rolling_window_prediction_metrics.csv")
    assert len(rows) == 18620
    print("Rolling-window records:", len(rows))
    for policy in ("baseline", "alternating_0p5s", "block_1s"):
        for lead in ("0.5s", "5.0s"):
            for state in ("generator_electrical_power_W", "shaft_speed_rad_s"):
                part = rows[(rows.policy == policy) & (rows.lead == lead) & (rows.state == state)]
                if part.empty:
                    continue
                ev = part.loc[part.direction_evaluable]
                val = part.response_increment_relative_error.median()
                direction = ev.direction_match.mean()
                if policy == "baseline":
                    item = report["baseline_rolling_metrics"][lead][state]
                    np.testing.assert_allclose(val, item["median_response_increment_relative_error"])
                    np.testing.assert_allclose(direction, item["direction_match_fraction"])
                    assert len(part) == item["n_window_predictions"]
                print(f"{policy}, {lead}, {state}: response error {val * 100:.1f}%; direction {direction * 100:.1f}%")
    print("Archived evidence checks passed.")

if __name__ == "__main__":
    main()
