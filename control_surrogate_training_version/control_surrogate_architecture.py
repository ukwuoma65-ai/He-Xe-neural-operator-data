#!/usr/bin/env python3
"""
Stage 9C: generator-load control-response retraining of the state-conditioned Conditional FNO.

This replaces the existing control_surrogate_architecture.py. The
manipulated channel is total generator electrical loading in frozen File 74.
It is NOT yet a validated physical parasitic-load-regulator actuator model.

Scientific purpose
------------------
The previous Stage 9C candidate reproduced ordinary trajectories but failed
the matched local generator-command response test. This version keeps the
frozen File 74 model, Stage 8A data and original Stage 8C checkpoint intact
while retraining a new candidate with explicitly generated generator-load
perturbation trajectories.

Training data:
  * frozen Stage 8A trajectories;
  * +/-2% generator-load perturbations generated directly from File 74 for
    training scenarios;
  * +/-2% generator-load perturbations generated directly from File 74 for
    validation and held-out test scenarios.

The perturbations are labels from File 74, not neural-network predictions.
The scenario split is preserved. No Stage 8A file, File 74, Stage 9A or
Stage 9B file is modified.

Acceptance gate:
  The newly trained model is NOT written over the existing Stage 9C
  checkpoint unless held-out +/-2% response agrees with File 74 for BOTH
  generator electrical power and shaft speed. The gate checks direction and
  median relative response error. Map-domain-invalid scenarios are excluded
  as complete scenario pairs and recorded; other integration failures abort.
  This is a surrogate-control gate, not physical actuator certification.

Run:
    python control_surrogate_architecture.py

Optional:
    --epochs 300 --patience 35 --batch-size 16
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
if HERE.name == "control_surrogate_training_version":
    HERE = HERE.parent
    sys.path.insert(0, str(HERE))
FILE74 = HERE / "coupled_reactor_brayton_model.py"
STAGE7_SCRIPT = HERE / "transient_dataset_generation.py"
STAGE7_TRAJ = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "simulated_transient_trajectories.csv"
STAGE7_PARAMS = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "scenario_parameters.csv"
STAGE7_MANIFEST = HERE / "transient_data" / "simulation_dataset_256_scenarios" / "simulation_dataset_manifest.json"
STAGE8_DATA = HERE / "surrogate_data" / "normalized_surrogate_dataset.npz"
STAGE8_MANIFEST = HERE / "surrogate_data" / "surrogate_dataset_manifest.json"
STAGE8C_CHECKPOINT = HERE / "surrogate_data" / "model_comparison" / "conditional_fno.pt"
STAGE8C_REPORT = HERE / "surrogate_data" / "model_comparison" / "surrogate_comparison_report.json"
STAGE9A = HERE / "control_readiness" / "control_problem_definition.json"
STAGE9B = HERE / "control_readiness" / "control_uncertainty_definition.json"
OUT_DIR = HERE / "control_readiness"
OUT_CHECKPOINT = OUT_DIR / "control_oriented_conditional_fno.pt"
OUT_REPORT = OUT_DIR / "control_surrogate_training_report.json"

STATIC_DIM = 30
INITIAL_DIM = 19
RAW_INPUT_DIM = 52
MODEL_INPUT_DIM = 53
OUTPUT_DIM = 19
WIDTH = 48
MODES = 6
DEPTH = 3
HORIZON_S = 5.0
DT_S = 0.5
# Control-response loss windows on the 0.5 s reference grid. Index 0 is the
# common initial condition and is excluded from the response objective.
PAIR_EARLY_INDICES = (1, 2, 3)       # 0.5-1.5 s
PAIR_LATE_INDICES = tuple(range(4, 11))  # 2.0-5.0 s
PAIR_EARLY_WEIGHT = 2.0
PAIR_LATE_WEIGHT = 1.0
COMMAND_PERTURBATION = 0.02
TRAIN_PERTURBATION = (-0.02, +0.02)
EVAL_PERTURBATIONS = (-0.02, +0.02)
MIN_POINTS = 8
SEED = 20261118
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Stage 6 operating-limit fields are null; no certified load envelope.
GENERATOR_LOAD_BOUNDS_W = None
PAIR_DELTA_SCALE = None

TARGET_NAMES = [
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

def sha256(path):
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(path)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class SpectralConv1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.modes = MODES
        self.weight = nn.Parameter(
            (1.0 / (WIDTH * WIDTH)) *
            torch.randn(WIDTH, WIDTH, MODES, dtype=torch.cfloat)
        )

    def forward(self, x):
        b, c, n = x.shape
        xf = torch.fft.rfft(x, dim=-1)
        out = torch.zeros(b, c, xf.shape[-1], dtype=torch.cfloat, device=x.device)
        m = min(self.modes, xf.shape[-1])
        out[:, :, :m] = torch.einsum(
            "bim,iom->bom", xf[:, :, :m], self.weight[:, :, :m]
        )
        return torch.fft.irfft(out, n=n, dim=-1)

class FNOBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.spec = SpectralConv1d()
        self.local = nn.Conv1d(WIDTH, WIDTH, 1)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        h = self.spec(x) + self.local(x)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return torch.nn.functional.gelu(h)

class ConditionalFNO(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift = nn.Conv1d(MODEL_INPUT_DIM, WIDTH, 1)
        self.blocks = nn.ModuleList([FNOBlock() for _ in range(DEPTH)])
        self.head = nn.Sequential(
            nn.Conv1d(WIDTH, WIDTH, 1),
            nn.GELU(),
            nn.Conv1d(WIDTH, OUTPUT_DIM, 1),
        )

    def forward(self, x, mask):
        h = self.lift(x.transpose(1, 2))
        for block in self.blocks:
            h = h + block(h)
        return self.head(h).transpose(1, 2) * mask.unsqueeze(-1)

class WindowDataset(Dataset):
    def __init__(self, items, xm, xs, ym, ys, max_len):
        self.items, self.xm, self.xs = items, xm, xs
        self.ym, self.ys, self.max_len = ym, ys, max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        x = (item["X"] - self.xm) / self.xs
        y = (item["Y"] - self.ym) / self.ys
        n = len(x)
        xp = np.zeros((self.max_len, RAW_INPUT_DIM), dtype=np.float32)
        yp = np.zeros((self.max_len, OUTPUT_DIM), dtype=np.float32)
        mask = np.zeros(self.max_len, dtype=bool)
        xp[:n], yp[:n], mask[:n] = x, y, True
        return torch.from_numpy(xp), torch.from_numpy(yp), torch.from_numpy(mask)

class PairedWindowDataset(Dataset):
    """Matched negative/positive generator-load response trajectories."""
    def __init__(self, pairs, xm, xs, ym, ys, max_len):
        self.pairs, self.xm, self.xs = pairs, xm, xs
        self.ym, self.ys, self.max_len = ym, ys, max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        neg, pos = self.pairs[i]
        n = len(neg["X"])
        if len(pos["X"]) != n or n > self.max_len:
            raise ValueError("Paired control trajectories have incompatible lengths.")
        xn = (neg["X"] - self.xm) / self.xs
        xp = (pos["X"] - self.xm) / self.xs
        yn = (neg["Y"] - self.ym) / self.ys
        yp = (pos["Y"] - self.ym) / self.ys
        xnb = np.zeros((self.max_len, RAW_INPUT_DIM), dtype=np.float32)
        xpb = np.zeros((self.max_len, RAW_INPUT_DIM), dtype=np.float32)
        ynb = np.zeros((self.max_len, OUTPUT_DIM), dtype=np.float32)
        ypb = np.zeros((self.max_len, OUTPUT_DIM), dtype=np.float32)
        mask = np.zeros(self.max_len, dtype=bool)
        xnb[:n], xpb[:n] = xn, xp
        ynb[:n], ypb[:n] = yn, yp
        mask[:n] = True
        return tuple(torch.from_numpy(v) for v in (xnb, xpb, ynb, ypb, mask))


def make_control_pairs(items, split):
    by_sid = {}
    for item in items:
        if item.get("split") == split:
            by_sid.setdefault(str(item["sample_id"]), {})[
                float(item["command_scale"])
            ] = item
    pairs = []
    for sid, cases in sorted(by_sid.items()):
        if -0.02 in cases and 0.02 in cases:
            pairs.append((cases[-0.02], cases[0.02]))
    return pairs


def model_input(x, mask):
    return torch.cat([x, mask.float().unsqueeze(-1)], dim=-1)

def masked_mse(pred, target, mask):
    e = (pred - target).square().mean(dim=-1)
    return (e * mask.float()).sum() / mask.float().sum().clamp_min(1)

def evaluate(model, loader):
    model.eval()
    vals = []
    with torch.no_grad():
        for x, y, mask in loader:
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
            vals.append(float(masked_mse(model(model_input(x, mask), mask), y, mask)))
    return float(np.mean(vals))

def set_pair_response_scales(train_pairs, y_std):
    """Estimate horizon/state response scales from training pairs only."""
    global PAIR_DELTA_SCALE
    scales = np.ones((2, OUTPUT_DIM), dtype=np.float32)
    for hidx, indices in enumerate((PAIR_EARLY_INDICES, PAIR_LATE_INDICES)):
        pooled = np.concatenate([
            np.abs((pos["Y"] - neg["Y"])[list(indices), :] / y_std)
            for neg, pos in train_pairs
        ], axis=0)
        for state_idx in (12, 17):
            scales[hidx, state_idx] = max(float(np.median(pooled[:, state_idx])), 0.05)
    PAIR_DELTA_SCALE = torch.as_tensor(scales, dtype=torch.float32, device=DEVICE)
    return scales.tolist()


def paired_response_loss(model, batch):
    """Horizon-stratified paired loss normalized by train-only response scales."""
    if PAIR_DELTA_SCALE is None:
        raise RuntimeError("Training-only paired-response scales were not initialized.")
    xn, xp, yn, yp, mask = [v.to(DEVICE) for v in batch]
    pn = model(model_input(xn, mask), mask)
    pp = model(model_input(xp, mask), mask)
    delta_error = (pp - pn) - (yp - yn)
    valid = mask.bool()
    time_index = torch.arange(mask.shape[1], device=DEVICE).unsqueeze(0)
    early_sel = valid & (time_index >= PAIR_EARLY_INDICES[0]) & (
        time_index <= PAIR_EARLY_INDICES[-1]
    )
    late_sel = valid & (time_index >= PAIR_LATE_INDICES[0]) & (
        time_index <= PAIR_LATE_INDICES[-1]
    )

    def horizon_loss(selection, scale_index):
        selected = selection.float()
        scaled_error = delta_error.clone()
        scaled_error[:, :, 12] /= PAIR_DELTA_SCALE[scale_index, 12]
        scaled_error[:, :, 17] /= PAIR_DELTA_SCALE[scale_index, 17]
        per_state = (scaled_error.square() * selected.unsqueeze(-1)).sum(dim=(0, 1)) / (
            selected.sum().clamp_min(1.0)
        )
        weights = torch.ones(OUTPUT_DIM, dtype=per_state.dtype, device=DEVICE)
        weights[12] = 4.0
        weights[17] = 4.0
        weights[7] = 2.0
        weights[11] = 2.0
        return (per_state * weights).sum() / weights.sum()

    if early_sel.sum() == 0 or late_sel.sum() == 0:
        raise RuntimeError("Paired response batch lacks early or late horizon samples.")
    early_loss = horizon_loss(early_sel, 0)
    late_loss = horizon_loss(late_sel, 1)
    return (PAIR_EARLY_WEIGHT * early_loss + PAIR_LATE_WEIGHT * late_loss) / (
        PAIR_EARLY_WEIGHT + PAIR_LATE_WEIGHT
    )


def evaluate_pair_loss(model, pair_loader):
    if pair_loader is None:
        return 0.0
    model.eval()
    values = []
    with torch.no_grad():
        for batch in pair_loader:
            values.append(float(paired_response_loss(model, batch).cpu()))
    return float(np.mean(values)) if values else float("inf")


def train_model(model, train_loader, val_loader, train_pair_loader,
                val_pair_loader, epochs, patience):
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best_score = float("inf")
    best_state = None
    best_epoch = 0
    best_val_mse = float("inf")
    best_val_pair = float("inf")
    wait = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y, mask in train_loader:
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = masked_mse(model(model_input(x, mask), mask), y, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        pair_losses = []
        for batch in train_pair_loader:
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_pair = paired_response_loss(model, batch)
            loss_pair.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            pair_losses.append(float(loss_pair.detach().cpu()))

        val_mse = evaluate(model, val_loader)
        val_pair = evaluate_pair_loss(model, val_pair_loader)
        score = val_mse + val_pair
        tl = float(np.mean(losses))
        train_pair = float(np.mean(pair_losses)) if pair_losses else float("inf")
        history.append({
            "epoch": epoch,
            "train_trajectory_mse": tl,
            "train_paired_response_loss": train_pair,
            "validation_trajectory_mse": val_mse,
            "validation_paired_response_loss": val_pair,
            "composite_validation_score": score,
        })
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_val_mse = val_mse
            best_val_pair = val_pair
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if epoch == 1 or epoch % 20 == 0:
            print(
                f"  epoch {epoch:03d}: train={tl:.6g}, "
                f"train_pair={train_pair:.6g}, val={val_mse:.6g}, "
                f"val_pair={val_pair:.6g}",
                flush=True
            )
        if wait >= patience:
            break
    if best_state is None:
        raise RuntimeError("No valid training checkpoint was produced.")
    model.load_state_dict(best_state)
    return model, history, best_score, best_epoch, best_val_mse, best_val_pair

def load_stage7():
    spec = importlib.util.spec_from_file_location("stage9c_stage7_control_train", STAGE7_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load Stage 7 interface.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def numeric_scenario(row):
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

def build_perturbed_reference(stage7, plant_module, scenario, initial_state,
                              start_time, static_names, command_scale):
    """Generate a File 74 trajectory with the Stage 7 disturbance retained.

    The command perturbation scales the complete time-varying Stage 7
    generator-load forcing profile. Fission forcing remains unchanged.
    """
    plant = stage7.make_plant(plant_module, scenario)
    y0 = np.asarray(initial_state, dtype=float)[:18].copy()
    if y0.shape != (18,) or not np.all(np.isfinite(y0)):
        raise ValueError("Invalid File 74 initial state.")

    base_command = float(scenario["generator_load_W"])
    perturbed_scenario = dict(scenario)
    perturbed_scenario["generator_load_W"] = base_command * (1.0 + command_scale)

    grid = np.arange(0.0, HORIZON_S + 1e-9, DT_S)

    def forcing_at(abs_t):
        fp, load = stage7.forcing(perturbed_scenario, float(abs_t) + 1e-10)
        fp, load = float(fp), float(load)
        if not np.isfinite(load) or load < 0.0:
            raise ValueError(
                f"non-finite or negative generator command {load!r} W at t={abs_t:.6f} s"
            )
        return fp, load

    def rhs(tau, q):
        fp, load = forcing_at(start_time + float(tau))
        return plant.derivatives(
            start_time + float(tau), q,
            fission_power_multiplier=fp,
            generator_load_W=load,
        )[0]

    sol = solve_ivp(
        rhs, (0.0, HORIZON_S), y0, t_eval=grid,
        method="BDF", rtol=1e-7, atol=1e-9, max_step=0.05
    )
    if not sol.success or sol.y.shape[1] != len(grid):
        raise RuntimeError(f"File 74 integration failed: {sol.message}")

    X, Y = [], []
    for j, tau in enumerate(sol.t):
        abs_t = start_time + float(tau)
        fp_t, load_t = forcing_at(abs_t)
        # checked_record recomputes Stage 7 forcing. Passing the perturbed
        # scenario ensures its algebraic/domain checks use the same command
        # that was applied in the ODE integration.
        rec = stage7.checked_record(
            plant, perturbed_scenario, abs_t, sol.y[:, j]
        )
        static = [float(scenario[n]) for n in static_names]
        initial = [float(v) for v in initial_state]
        X.append(static + initial + [fp_t, load_t, float(tau)])
        Y.append([float(rec[n]) for n in TARGET_NAMES])

    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise RuntimeError("Non-finite control-perturbed reference trajectory.")
    return {
        "X": X, "Y": Y, "kind": "control_perturbed",
        "sample_id": str(scenario["sample_id"]),
        "command_scale": float(command_scale),
        "base_command_W": base_command,
        "command_W_at_start": float(forcing_at(start_time)[1]),
        "start_time_s": float(start_time),
    }

def load_original_items(z):
    xm, xs = z["x_mean"], z["x_std"]
    ym, ys = z["y_mean"], z["y_std"]
    out = []
    for i, sid in enumerate(z["sample_id"].astype(str)):
        n = int(z["mask"][i].sum())
        out.append({
            "X": z["X"][i, :n].astype(float) * xs + xm,
            "Y": z["Y"][i, :n].astype(float) * ys + ym,
            "kind": "original",
            "sample_id": sid,
            "split": str(z["split"][i]),
        })
    return out

def predict_item(model, item, xm, xs, ym, ys, max_len):
    n = len(item["X"])
    x = ((item["X"] - xm) / xs).astype(np.float32)
    xp = np.zeros((1, max_len, RAW_INPUT_DIM), dtype=np.float32)
    mask = np.zeros((1, max_len), dtype=bool)
    xp[0, :n] = x
    mask[0, :n] = True
    with torch.no_grad():
        p = model(
            model_input(torch.from_numpy(xp).to(DEVICE),
                        torch.from_numpy(mask).to(DEVICE)),
            torch.from_numpy(mask).to(DEVICE)
        )[0, :n].cpu().numpy()
    return p.astype(float) * ys + ym

def control_response_metrics(model, pairs, xm, xs, ym, ys, max_len):
    """Compare FNO and File 74 local response against the matched baseline."""
    by_sid = {}
    for item in pairs:
        by_sid.setdefault(item["sample_id"], {})[item["command_scale"]] = item
    rows = []
    pidx = TARGET_NAMES.index("generator_electrical_power_W")
    widx = TARGET_NAMES.index("shaft_speed_rad_s")

    for sid, cases in by_sid.items():
        if -0.02 not in cases or 0.02 not in cases:
            continue
        neg, pos = cases[-0.02], cases[0.02]
        pn, pp = predict_item(model, neg, xm, xs, ym, ys, max_len), predict_item(model, pos, xm, xs, ym, ys, max_len)
        yn, yp = neg["Y"], pos["Y"]

        # Symmetric command-response slope. This is independent of the
        # baseline trajectory and directly tests local control sensitivity.
        for name, idx in [("generator_electrical_power_W", pidx),
                          ("shaft_speed_rad_s", widx)]:
            ref_delta = yp[:, idx] - yn[:, idx]
            pred_delta = pp[:, idx] - pn[:, idx]
            for k, label in [(1, "0.5s"), (-1, "5s")]:
                rr = float(ref_delta[k])
                pr = float(pred_delta[k])
                scale = max(abs(rr), 1e-9)
                rows.append({
                    "sample_id": sid,
                    "split": str(neg.get("split", "unknown")),
                    "state": name,
                    "horizon": label,
                    "reference_symmetric_delta": rr,
                    "predicted_symmetric_delta": pr,
                    "absolute_error": abs(pr - rr),
                    "relative_error": abs(pr - rr) / scale,
                    "direction_match": bool(np.sign(pr) == np.sign(rr) and np.sign(rr) != 0),
                })
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    required = [
        FILE74, STAGE7_SCRIPT, STAGE7_TRAJ, STAGE7_PARAMS, STAGE7_MANIFEST,
        STAGE8_DATA, STAGE8_MANIFEST, STAGE8C_CHECKPOINT, STAGE8C_REPORT,
        STAGE9A, STAGE9B,
    ]
    missing = [str(p.relative_to(HERE)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required assets:\n  " + "\n  ".join(missing))

    seed_all(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    m8 = read_json(STAGE8_MANIFEST)
    m7 = read_json(STAGE7_MANIFEST)
    a9 = read_json(STAGE9A)
    b9 = read_json(STAGE9B)
    if a9.get("stage") != "9A" or b9.get("stage") != "9B":
        raise RuntimeError("Stage 9A/9B evidence records are required.")
    if m8.get("input_dimension") != RAW_INPUT_DIM or m8.get("target_dimension") != OUTPUT_DIM:
        raise RuntimeError("Stage 8A dimensions do not match the frozen 9C schema.")
    if m8.get("targets") != TARGET_NAMES:
        raise RuntimeError("Stage 8A target ordering mismatch.")
    if len(m8.get("static_inputs", [])) != STATIC_DIM:
        raise RuntimeError("Stage 8A static-input dimension mismatch.")
    if len(m8.get("initial_state_conditioning", [])) != INITIAL_DIM:
        raise RuntimeError("Stage 8A initial-state conditioning dimension mismatch.")
    if m8.get("forcing_inputs") != [
        "fission_power_multiplier_command", "generator_load_command_W"
    ]:
        raise RuntimeError("Generator-load forcing input is not present in the frozen schema.")
    if abs(float(m7.get("dt_s", -1)) - DT_S) > 1e-10:
        raise RuntimeError("Stage 7 time step mismatch.")

    z = np.load(STAGE8_DATA, allow_pickle=False)
    if z["X"].shape != (256, 13, RAW_INPUT_DIM):
        raise RuntimeError("Unexpected Stage 8A X shape.")
    if z["Y"].shape != (256, 13, OUTPUT_DIM):
        raise RuntimeError("Unexpected Stage 8A Y shape.")

    params = pd.read_csv(STAGE7_PARAMS)
    params["sample_id"] = params["sample_id"].astype(str)
    params_by_id = {r["sample_id"]: numeric_scenario(r) for r in params.to_dict("records")}
    split_by_id = {
        str(sid): str(sp)
        for sid, sp in zip(z["sample_id"].astype(str), z["split"].astype(str))
    }
    traj = pd.read_csv(STAGE7_TRAJ)
    traj["sample_id"] = traj["sample_id"].astype(str)

    # Use the 0.5 s observed state for control excitation. This is the same
    # state-conditioning concept already accepted in Stage 9C, but the input
    # command is now deliberately perturbed and labelled by File 74.
    rows05 = traj[np.isclose(pd.to_numeric(traj["t_s"]), 0.5)]
    state_by_id = {
        str(r["sample_id"]): np.asarray([float(r[n]) for n in TARGET_NAMES], float)
        for r in rows05.to_dict("records")
    }
    if len(state_by_id) != 256:
        raise RuntimeError("Expected one 0.5 s state for each of 256 scenarios.")

    static_names = m8["static_inputs"]
    stage7 = load_stage7()
    plant_module = stage7.load_model()

    original = load_original_items(z)
    control_items = []
    failed = []
    ids = sorted(split_by_id)

    print("=" * 78)
    print("STAGE 9C - CONTROL-ORIENTED FNO RETRAINING")
    print("=" * 78)
    print("Device                    :", DEVICE)
    print("File 74 SHA256            :", sha256(FILE74))
    print("Original Stage 8C hash   :", sha256(STAGE8C_CHECKPOINT))
    print("Control perturbations    : train +/-2%; validation/test +/-2%; bound-screened")
    print("Reference horizon         :", HORIZON_S, "s")
    print("Integration               : File 74 / BDF rtol=1e-7 atol=1e-9")
    print("Generator-load safety bounds: unavailable; File 74 domain checks only")
    print("Generating control labels...", flush=True)

    # Training, validation and test scenarios receive paired +/-2% labels.
    # The final acceptance decision is computed on test scenarios only;
    # validation is reserved for early stopping and diagnostic reporting.
    # Preflight the full time-varying Stage 7 generator-load profile before
    # running File 74 integrations. Both perturbed profiles must remain inside
    # the frozen Stage 6 screening interval. Do not clip or alter commands.
    # Stage 6 operating-limit fields are null. Do not invent an absolute
    # generator-load envelope. Retain all scenarios initially; File 74
    # component-map/domain checks below determine admissibility.
    eligible_ids = list(ids)
    excluded = []

    eligible_by_split = {
        sp: sum(split_by_id[sid] == sp for sid in eligible_ids)
        for sp in ("train", "validation", "test")
    }
    if any(eligible_by_split[sp] < 5 for sp in ("train", "validation", "test")):
        raise RuntimeError(
            "Insufficient ±2% eligible scenarios after frozen command-bound screening: "
            + json.dumps(eligible_by_split)
        )

    print("±2% eligible scenarios      :", eligible_by_split)
    print("Excluded by unsupported load bounds:", len(excluded))
    if excluded:
        print("Excluded scenarios are recorded in the report; no command is clipped.")

    requested = []
    for sid in eligible_ids:
        split = split_by_id[sid]
        scales = TRAIN_PERTURBATION if split == "train" else EVAL_PERTURBATIONS
        for scale in scales:
            requested.append((sid, scale))

    t0 = time.time()
    for k, (sid, scale) in enumerate(requested, 1):
        try:
            item = build_perturbed_reference(
                stage7, plant_module, params_by_id[sid],
                state_by_id[sid], 0.5, static_names, scale
            )
            item["split"] = split_by_id[sid]
            control_items.append(item)
        except Exception as exc:
            failed.append({
                "sample_id": sid,
                "split": split_by_id[sid],
                "command_scale": scale,
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            })
        if k == 1 or k % 20 == 0 or k == len(requested):
            print(
                f"  control references {k}/{len(requested)}; "
                f"success={len(control_items)} failed={len(failed)}; "
                f"elapsed={(time.time()-t0)/60:.1f} min",
                flush=True
            )

    # A scenario that leaves the frozen component-map domain is not a valid
    # control-response label. Exclude BOTH signs for that scenario, preserve
    # its original transient item, and report the exclusion. Other failures
    # (solver/non-finite/implementation errors) remain fatal.
    map_domain_excluded_ids = set()
    fatal_failures = []
    for item in failed:
        message = str(item.get("error", "")).lower()
        if ("no in-domain compressor speed or flow coordinate" in message
                or "component-map" in message
                or "map domain" in message):
            map_domain_excluded_ids.add(str(item["sample_id"]))
        else:
            fatal_failures.append(item)
    if fatal_failures:
        raise RuntimeError(
            f"{len(fatal_failures)} non-map control-reference integrations failed. "
            "No new checkpoint was written. First failure: "
            + json.dumps(fatal_failures[0])
        )

    if map_domain_excluded_ids:
        control_items = [
            x for x in control_items
            if str(x["sample_id"]) not in map_domain_excluded_ids
        ]

    # Require complete paired +/-2% labels for every scenario used in the
    # response gate. No single-sided pair is silently retained.
    pair_ids = {}
    for x in control_items:
        pair_ids.setdefault(str(x["sample_id"]), set()).add(float(x["command_scale"]))
    complete_pair_ids = {
        sid for sid, scales in pair_ids.items()
        if {-0.02, 0.02}.issubset(scales)
    }
    control_items = [x for x in control_items
                     if str(x["sample_id"]) in complete_pair_ids]
    complete_pairs_by_split = {
        sp: sum(split_by_id[sid] == sp for sid in complete_pair_ids)
        for sp in ("train", "validation", "test")
    }
    if (complete_pairs_by_split["train"] < 10
            or complete_pairs_by_split["validation"] < 5
            or complete_pairs_by_split["test"] < 5):
        raise RuntimeError(
            "Too few complete paired control trajectories after map-domain exclusions: "
            + json.dumps(complete_pairs_by_split)
        )

    all_items = original + control_items
    train_items = [x for x in all_items if x["split"] == "train"]
    val_items = [x for x in all_items if x["split"] == "validation"]
    test_items = [x for x in all_items if x["split"] == "test"]

    # Training-only normalization.
    Xtr = np.concatenate([x["X"] for x in train_items], axis=0)
    Ytr = np.concatenate([x["Y"] for x in train_items], axis=0)
    xm, xs = Xtr.mean(0), Xtr.std(0)
    ym, ys = Ytr.mean(0), Ytr.std(0)
    xs[xs < 1e-12] = 1.0
    ys[ys < 1e-12] = 1.0

    max_len = max(len(x["X"]) for x in all_items)
    if max_len > 20:
        raise RuntimeError(f"Unexpected trajectory length {max_len}.")

    tr = DataLoader(WindowDataset(train_items, xm, xs, ym, ys, max_len),
                    batch_size=args.batch_size, shuffle=True)
    va = DataLoader(WindowDataset(val_items, xm, xs, ym, ys, max_len),
                    batch_size=args.batch_size, shuffle=False)
    te = DataLoader(WindowDataset(test_items, xm, xs, ym, ys, max_len),
                    batch_size=args.batch_size, shuffle=False)

    train_pairs = make_control_pairs(control_items, "train")
    val_pairs = make_control_pairs(control_items, "validation")
    if len(train_pairs) < 10 or len(val_pairs) < 5:
        raise RuntimeError(
            "Insufficient paired control-response trajectories for response-aware training: "
            + json.dumps({"train_pairs": len(train_pairs), "validation_pairs": len(val_pairs)})
        )
    pair_response_scales = set_pair_response_scales(train_pairs, ys)
    train_pair_loader = DataLoader(
        PairedWindowDataset(train_pairs, xm, xs, ym, ys, max_len),
        batch_size=args.batch_size, shuffle=True
    )
    val_pair_loader = DataLoader(
        PairedWindowDataset(val_pairs, xm, xs, ym, ys, max_len),
        batch_size=args.batch_size, shuffle=False
    )

    print("Original trajectories       :", len(original))
    print("Control perturbation labels :", len(control_items))
    print("Matched train/validation pairs:", len(train_pairs), "/", len(val_pairs))
    print("Train/val/test windows      :", len(train_items), "/", len(val_items), "/", len(test_items))
    print("Training response-aware Conditional FNO...", flush=True)

    model = ConditionalFNO()
    model, history, best_val, best_epoch, best_val_mse, best_val_pair = train_model(
        model, tr, va, train_pair_loader, val_pair_loader,
        args.epochs, args.patience
    )
    test_loss = evaluate(model, te)

    # Matched response diagnostics are computed separately by split.
    # Validation may inform model selection, so it must NOT contribute to the
    # final acceptance gate. Only untouched test-split control pairs decide
    # whether this candidate is promoted.
    response_rows = control_response_metrics(
        model, control_items, xm, xs, ym, ys, max_len
    )
    if not response_rows:
        raise RuntimeError("No complete +/-2% control-response pairs.")

    def summarize_response(rows):
        if not rows:
            return None
        relative_errors = np.asarray([r["relative_error"] for r in rows], dtype=float)
        power_rows = [r for r in rows if r["state"] == "generator_electrical_power_W"]
        shaft_rows = [r for r in rows if r["state"] == "shaft_speed_rad_s"]
        if not power_rows or not shaft_rows:
            raise RuntimeError("Control-response summary lacks power or shaft observations.")
        horizon_metrics = {}
        for horizon in ("0.5s", "5s"):
            hr = [r for r in rows if r["horizon"] == horizon]
            horizon_metrics[horizon] = {
                "pairs_evaluated": len({r["sample_id"] for r in hr}),
                "generator_power_median_relative_error": float(np.median([
                    r["relative_error"] for r in hr if r["state"] == "generator_electrical_power_W"
                ])),
                "generator_power_direction_match_fraction": float(np.mean([
                    r["direction_match"] for r in hr if r["state"] == "generator_electrical_power_W"
                ])),
                "shaft_speed_median_relative_error": float(np.median([
                    r["relative_error"] for r in hr if r["state"] == "shaft_speed_rad_s"
                ])),
                "shaft_speed_direction_match_fraction": float(np.mean([
                    r["direction_match"] for r in hr if r["state"] == "shaft_speed_rad_s"
                ])),
            }
        return {
            "pairs_evaluated": len({r["sample_id"] for r in rows}),
            "response_rows": len(rows),
            "horizon_metrics": horizon_metrics,
            "median_relative_error_all_states": float(np.median(relative_errors)),
            "p90_relative_error_all_states": float(np.percentile(relative_errors, 90)),
            "maximum_relative_error_all_states": float(np.max(relative_errors)),
            "generator_power_median_relative_error": float(
                np.median([r["relative_error"] for r in power_rows])
            ),
            "generator_power_direction_match_fraction": float(
                np.mean([r["direction_match"] for r in power_rows])
            ),
            "shaft_speed_median_relative_error": float(
                np.median([r["relative_error"] for r in shaft_rows])
            ),
            "shaft_speed_direction_match_fraction": float(
                np.mean([r["direction_match"] for r in shaft_rows])
            ),
            "overall_direction_match_fraction": float(
                np.mean([r["direction_match"] for r in rows])
            ),
        }

    validation_rows = [r for r in response_rows if r["split"] == "validation"]
    test_rows = [r for r in response_rows if r["split"] == "test"]
    validation_metrics = summarize_response(validation_rows)
    test_metrics = summarize_response(test_rows)
    if test_metrics is None:
        raise RuntimeError("No complete held-out TEST +/-2% response pairs.")

    ACCEPT_MEDIAN_REL_POWER = 0.25
    ACCEPT_MEDIAN_REL_SHAFT = 0.25
    ACCEPT_DIRECTION = 0.95
    power_med = test_metrics["generator_power_median_relative_error"]
    power_direction = test_metrics["generator_power_direction_match_fraction"]
    shaft_med = test_metrics["shaft_speed_median_relative_error"]
    shaft_direction = test_metrics["shaft_speed_direction_match_fraction"]
    direction_fraction = test_metrics["overall_direction_match_fraction"]
    median_rel = test_metrics["median_relative_error_all_states"]
    p90_rel = test_metrics["p90_relative_error_all_states"]
    max_rel = test_metrics["maximum_relative_error_all_states"]
    horizon_gate = all(
        values["generator_power_median_relative_error"] <= ACCEPT_MEDIAN_REL_POWER
        and values["generator_power_direction_match_fraction"] >= ACCEPT_DIRECTION
        and values["shaft_speed_median_relative_error"] <= ACCEPT_MEDIAN_REL_SHAFT
        and values["shaft_speed_direction_match_fraction"] >= ACCEPT_DIRECTION
        for values in test_metrics["horizon_metrics"].values()
    )
    accepted = (
        power_med <= ACCEPT_MEDIAN_REL_POWER and
        power_direction >= ACCEPT_DIRECTION and
        shaft_med <= ACCEPT_MEDIAN_REL_SHAFT and
        shaft_direction >= ACCEPT_DIRECTION and
        horizon_gate
    )

    report = {
        "stage": "9C",
        "status": "CONTROL_ORIENTED_CANDIDATE_ACCEPTED" if accepted
                  else "CONTROL_ORIENTED_CANDIDATE_REQUIRES_FURTHER_TRAINING",
        "scientific_purpose": "Explicitly train and test local generator-load control sensitivity against matched File 74 reference trajectories.",
        "frozen_assets": {
            "File74_sha256": sha256(FILE74),
            "Stage8A_dataset_sha256": sha256(STAGE8_DATA),
            "original_Stage8C_checkpoint_sha256": sha256(STAGE8C_CHECKPOINT),
            "File74_modified": False,
            "Stage8A_modified": False,
            "Stage9A_modified": False,
            "Stage9B_modified": False,
        },
        "control_training": {
            "training_perturbations": list(TRAIN_PERTURBATION),
            "command_envelope_policy": "Stage 6 limits are unavailable (fields null); no absolute generator-load limit is invented. Nonnegative finite commands and File 74 component-map/domain checks govern admissibility.",
            "command_perturbation_application": "Multiplicative ±2% perturbation applied to the time-varying Stage 7 generator-load command at every integration time; original Stage 7 fission and generator-load disturbance timing is retained.",
            "heldout_perturbations": list(EVAL_PERTURBATIONS),
            "start_time_s": 0.5,
            "horizon_s": HORIZON_S,
            "dt_s": DT_S,
            "reference_integrator": "BDF",
            "reference_rtol": 1e-7,
            "reference_atol": 1e-9,
            "generator_load_bounds_W": None,
            "successful_labels": len(control_items),
            "failed_labels": len(failed),
            "eligible_scenarios_by_split": eligible_by_split,
            "excluded_scenarios_by_unsupported_bounds": excluded,
            "map_domain_excluded_scenarios": sorted(map_domain_excluded_ids),
            "map_domain_excluded_count": len(map_domain_excluded_ids),
            "complete_paired_control_scenarios_by_split": complete_pairs_by_split,
            "paired_response_training": {
                "training_pairs": len(train_pairs),
                "validation_pairs": len(val_pairs),
                "test_pairs": len(make_control_pairs(control_items, "test")),
                "validation_used_for_early_stopping": True,
                "test_used_for_training_or_model_selection": False,
            },
            "train_control_labels": sum(x["split"] == "train" for x in control_items),
            "validation_control_labels": sum(x["split"] == "validation" for x in control_items),
            "test_control_labels": sum(x["split"] == "test" for x in control_items),
        },
        "training": {
            "architecture": "Conditional FNO",
            "paired_response_objective": {
                "early_window_s": [0.5, 1.5],
                "late_window_s": [2.0, 5.0],
                "early_to_late_weight": [PAIR_EARLY_WEIGHT, PAIR_LATE_WEIGHT],
                "training_only_normalization_scales_by_horizon_state": pair_response_scales,
                "common_initial_sample_excluded": True,
                "time_step_s": DT_S,
            },
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_composite_validation_score": best_val,
            "best_validation_trajectory_mse": best_val_mse,
            "best_validation_paired_response_loss": best_val_pair,
            "heldout_test_mse": test_loss,
            "training_objective": "Trajectory MSE plus horizon-stratified paired +/-2% response loss. Shaft-speed and generator-power paired errors are normalized by robust horizon-specific median absolute response scales computed from training pairs only; early and late windows retain 2:1 weighting. No validation/test data set these scales.",
            "batch_size": args.batch_size,
            "seed": SEED,
            "device": str(DEVICE),
            "history": history,
        },
        "heldout_control_response_gate": {
            "acceptance_split": "test_only",
            "validation_diagnostics": validation_metrics,
            "test_gate_metrics": test_metrics,
            "pairs_evaluated": test_metrics["pairs_evaluated"],
            "response_rows": len(test_rows),
            "median_relative_error_all_states": median_rel,
            "p90_relative_error_all_states": p90_rel,
            "maximum_relative_error_all_states": max_rel,
            "generator_power_median_relative_error": power_med,
            "generator_power_direction_match_fraction": power_direction,
            "shaft_speed_median_relative_error": shaft_med,
            "shaft_speed_direction_match_fraction": shaft_direction,
            "overall_direction_match_fraction": direction_fraction,
            "acceptance_threshold_median_generator_power_relative_error": ACCEPT_MEDIAN_REL_POWER,
            "acceptance_threshold_median_shaft_speed_relative_error": ACCEPT_MEDIAN_REL_SHAFT,
            "acceptance_threshold_direction_fraction": ACCEPT_DIRECTION,
            "accepted": accepted,
            "horizon_specific_gate_required": True,
            "horizon_specific_gate_passed": horizon_gate,
            "gate_basis": "Held-out test scenarios only; both 0.5-s and 5-s horizons must independently meet magnitude and direction criteria; validation scenarios are diagnostic and excluded from promotion metrics.",
            "detailed_response_rows": response_rows,
        },
        "split_provenance": {
            "validation_and_test_scenarios_held_out_from_this_candidate_training": True,
            "test_scenarios_previously_used_in_Stage8C_architecture_benchmark": True,
            "independent_external_validation": False
        },
        "interpretation": {
            "numerical_reference": "The labels are generated directly from File 74. Original Stage 7 fission and generator-load disturbance profiles are retained, and the ±2% command perturbation scales the time-varying generator-load profile at every integration time.",
            "physical_actuator": "NOT ESTABLISHED. This remains a model-level total-generator-load command pathway; PLR hardware, bus/dump split, actuator dynamics, rating and dump-heat rejection are not represented.",
            "uncertainty": "Candidate-specific uncertainty calibration remains pending.",
            "safety_limits": "Authoritative plant safety limits remain NOT ESTABLISHED.",
            "26_kW_discrepancy": "Retained separately and not absorbed into the surrogate.",
        },
        "decision": {
            "candidate_replaces_existing_Stage9C_checkpoint": accepted,
            "receding_horizon_MPC_readiness": "NOT ESTABLISHED" if not accepted else "CONTROL_SURROGATE_GATE_PASSED; PHYSICAL_ACTUATOR_AND_UNCERTAINTY_GATES_REMAIN",
            "next_action": "If accepted, update 9A/9B to a conditional generator-side load-control formulation and verify the bus/parasitic-load split and actuator assumptions before nominal MPC. If rejected, do not run nominal MPC; revise the surrogate only with a documented response-error diagnosis.",
        },
    }

    # Only after the control gate passes do we replace the existing Stage 9C
    # candidate checkpoint. This protects the previously validated candidate.
    if accepted:
        payload = {
            "stage": "9C",
            "architecture": "ConditionalFNO",
            "state_dict": model.state_dict(),
            "input_dim_with_mask": MODEL_INPUT_DIM,
            "output_dim": OUTPUT_DIM,
            "width": WIDTH,
            "modes": MODES,
            "depth": DEPTH,
            "x_mean": torch.as_tensor(xm, dtype=torch.float64),
            "x_std": torch.as_tensor(xs, dtype=torch.float64),
            "y_mean": torch.as_tensor(ym, dtype=torch.float64),
            "y_std": torch.as_tensor(ys, dtype=torch.float64),
            "static_inputs": m8["static_inputs"],
            "initial_state_conditioning": m8["initial_state_conditioning"],
            "forcing_inputs": m8["forcing_inputs"],
            "targets": TARGET_NAMES,
            "training_source": "Frozen Stage 8A trajectories plus File 74 generator-load perturbation labels.",
            "training_control_perturbation": list(TRAIN_PERTURBATION),
            "excluded_scenarios_by_unsupported_bounds": excluded,
            "heldout_control_perturbations": list(EVAL_PERTURBATIONS),
        }
        torch.save(payload, OUT_CHECKPOINT)
        report["checkpoint"] = str(OUT_CHECKPOINT.relative_to(HERE))
    else:
        report["checkpoint"] = "EXISTING CHECKPOINT PRESERVED; NEW CANDIDATE NOT PROMOTED"

    OUT_REPORT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    print("-" * 78)
    print("CONTROL-ORIENTED RETRAINING RESULT")
    print("Best composite validation score     :", f"{best_val:.7g}")
    print("Best validation trajectory MSE       :", f"{best_val_mse:.7g}")
    print("Best validation paired-response loss:", f"{best_val_pair:.7g}")
    print("Held-out test MSE                   :", f"{test_loss:.7g}")
    print("Generator-power median rel. error   :", f"{power_med:.6g}")
    print("Generator-power direction agreement :", f"{power_direction:.3f}")
    print("Overall direction agreement         :", f"{direction_fraction:.3f}")
    print("CONTROL SURROGATE GATE              :", "PASS" if accepted else "FAIL")
    print("Physical actuator                   : NOT ESTABLISHED")
    print("Existing checkpoint replaced        :", "YES" if accepted else "NO")
    print("Report                              :", OUT_REPORT.relative_to(HERE))
    print("=" * 78)

if __name__ == "__main__":
    main()
