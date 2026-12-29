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
The scenario split is preserved. Response scales are estimated from training
pairs only. No Stage 8A file, File 74, Stage 9A or Stage 9B file is modified.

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
import sqlite3
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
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
OUT_CHECKPOINT = OUT_DIR / "shifted_state_control_candidate.pt"
OUT_REPORT = OUT_DIR / "shifted_state_command_history_retraining_report.json"
REFERENCE_CACHE = OUT_DIR / "shifted_state_reference_cache.sqlite3"
SHIFTED_START_TIMES = (0.5, 1.5, 2.5)
CONTROL_PROFILES = ("constant", "alternating_0p5s", "block_1s")
SCENARIO_BUDGET_BY_SPLIT = {"train": 40, "validation": 10, "test": 0}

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
GENERATOR_LOAD_BOUNDS_W = (78400.0, 117600.0)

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
    """Build mirrored command-history pairs at matched shifted initial states."""
    grouped = {}
    for item in items:
        if item.get("split") == split:
            grouped.setdefault(str(item["pair_id"]), {})[int(item["pair_sign"])] = item
    pairs = []
    for pair_id, cases in sorted(grouped.items()):
        if -1 in cases and 1 in cases:
            pairs.append((cases[-1], cases[1]))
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

def estimate_response_scales(train_pairs, y_std):
    """
    Estimate control-response scales using TRAINING pairs only.

    The ordinary target standard deviation is dominated by the full operating
    trajectory. That scale can be much larger than the shaft-speed change
    caused by a +/-2% generator-load command. Estimate separate early/late
    command-response RMS scales so the paired objective learns control effects
    rather than allowing the background trajectory variance to dilute them.
    """
    scales = np.ones((2, OUTPUT_DIM), dtype=np.float64)
    windows = (PAIR_EARLY_INDICES, PAIR_LATE_INDICES)
    for wi, indices in enumerate(windows):
        for target_idx in (12, 17):  # shaft speed and generator electrical power
            values = []
            for neg, pos in train_pairs:
                delta = (pos["Y"][:, target_idx] - neg["Y"][:, target_idx]) / max(
                    float(y_std[target_idx]), 1e-12
                )
                values.extend(delta[list(indices)].tolist())
            if not values:
                raise RuntimeError("Cannot estimate response scale from empty training pairs.")
            rms = float(np.sqrt(np.mean(np.square(values))))
            scales[wi, target_idx] = max(rms, 1e-4)
    return scales


def paired_response_loss(model, batch, response_scales):
    """
    Horizon-stratified paired loss with response-scale normalization.

    Only the two control-critical outputs are normalized by their measured
    training-pair response RMS. Other outputs retain the original global
    target normalization. Scales are estimated from training pairs only.
    """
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

    scales = torch.as_tensor(response_scales, dtype=delta_error.dtype, device=DEVICE)

    def horizon_loss(selection, scale_row):
        selected = selection.float()
        normalized_error = delta_error / scale_row.view(1, 1, -1)
        per_state = (normalized_error.square() * selected.unsqueeze(-1)).sum(dim=(0, 1)) / (
            selected.sum().clamp_min(1.0)
        )
        weights = torch.ones(OUTPUT_DIM, dtype=per_state.dtype, device=DEVICE)
        weights[12] = 4.0  # shaft speed
        weights[17] = 4.0  # generator electrical power
        weights[7] = 2.0   # fuel temperature
        weights[11] = 2.0  # core outlet temperature
        return (per_state * weights).sum() / weights.sum()

    if early_sel.sum() == 0 or late_sel.sum() == 0:
        raise RuntimeError("Paired response batch lacks early or late horizon samples.")
    early_loss = horizon_loss(early_sel, scales[0])
    late_loss = horizon_loss(late_sel, scales[1])
    return (
        PAIR_EARLY_WEIGHT * early_loss + PAIR_LATE_WEIGHT * late_loss
    ) / (PAIR_EARLY_WEIGHT + PAIR_LATE_WEIGHT)


def evaluate_pair_loss(model, pair_loader, response_scales):
    if pair_loader is None:
        return 0.0
    model.eval()
    values = []
    with torch.no_grad():
        for batch in pair_loader:
            values.append(float(paired_response_loss(model, batch, response_scales).cpu()))
    return float(np.mean(values)) if values else float("inf")


def train_model(model, train_loader, val_loader, train_pair_loader,
                val_pair_loader, response_scales, epochs, patience):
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
            loss_pair = paired_response_loss(model, batch, response_scales)
            loss_pair.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            pair_losses.append(float(loss_pair.detach().cpu()))

        val_mse = evaluate(model, val_loader)
        val_pair = evaluate_pair_loss(model, val_pair_loader, response_scales)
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

def profile_scale(profile, sign, tau):
    """Mirrored bounded command histories; sign is -1 or +1."""
    if profile == "constant":
        phase = 1.0
    elif profile == "alternating_0p5s":
        phase = 1.0 if int(np.floor((tau + 1e-9) / DT_S)) % 2 == 0 else -1.0
    elif profile == "block_1s":
        phase = 1.0 if int(np.floor((tau + 1e-9) / 1.0)) % 2 == 0 else -1.0
    else:
        raise ValueError(f"Unknown command profile: {profile}")
    return float(sign) * COMMAND_PERTURBATION * phase




def open_reference_cache():
    """Persistent, hash-guarded cache for completed File 74 control references."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(REFERENCE_CACHE)
    con.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    con.execute(
        "CREATE TABLE IF NOT EXISTS ref_cache ("
        "request_key TEXT PRIMARY KEY, item_blob BLOB NOT NULL)"
    )
    expected = {
        "file74_sha256": sha256(FILE74),
        "stage7_script_sha256": sha256(STAGE7_SCRIPT),
        "stage7_trajectories_sha256": sha256(STAGE7_TRAJ),
        "stage7_parameters_sha256": sha256(STAGE7_PARAMS),
        "stage8_dataset_sha256": sha256(STAGE8_DATA),
        "stage7_manifest_sha256": sha256(STAGE7_MANIFEST),
        "stage8_manifest_sha256": sha256(STAGE8_MANIFEST),
        "reference_algorithm_sha256": sha256(Path(__file__)),
        "reference_schema": "shifted-control-reference-v3-paircache",
    }
    existing = dict(con.execute("SELECT key,value FROM metadata").fetchall())
    if existing and existing != expected:
        con.execute("DELETE FROM ref_cache")
        con.execute("DELETE FROM metadata")
    con.executemany(
        "INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)",
        list(expected.items()),
    )
    con.commit()
    return con


def reference_cache_key(sample_id, start_time, profile, sign):
    return f"{sample_id}|{float(start_time):.1f}|{profile}|{int(sign):+d}"


def get_cached_reference(con, key):
    row = con.execute(
        "SELECT item_blob FROM ref_cache WHERE request_key=?", (key,)
    ).fetchone()
    return pickle.loads(row[0]) if row else None


def put_cached_reference(con, key, item):
    con.execute(
        "INSERT OR REPLACE INTO ref_cache(request_key,item_blob) VALUES (?,?)",
        (key, sqlite3.Binary(pickle.dumps(item, protocol=5))),
    )
    con.commit()


def classify_reference_failure(error_text):
    """Classify only explicit, known File 74 map-admissibility failures."""
    msg = str(error_text).lower()
    if "turbine map returned nonphysical temperature ratio" in msg:
        return "turbine_map_thermodynamic_admissibility"
    if ("no in-domain compressor speed or flow coordinate" in msg
            or "component-map" in msg or "map domain" in msg):
        return "component_map_domain"
    return "fatal"

def build_perturbed_reference(stage7, plant_module, scenario, initial_state,
                              start_time, static_names, profile, sign):
    """Generate a 5-s File 74 window from a shifted state under a command history.

    BDF is restarted at every 0.5-s command update and Stage 7 disturbance
    boundary. This explicitly resolves discontinuous command histories.
    """
    plant = stage7.make_plant(plant_module, scenario)
    y0 = np.asarray(initial_state, dtype=float)[:18].copy()
    if y0.shape != (18,) or not np.all(np.isfinite(y0)):
        raise ValueError("Invalid File 74 shifted initial state.")

    lo, hi = GENERATOR_LOAD_BOUNDS_W
    grid = np.arange(0.0, HORIZON_S + 1e-9, DT_S)
    # Restart only when the commanded history or a Stage 7 disturbance changes.
    command_dt = {"constant": HORIZON_S, "alternating_0p5s": DT_S,
                  "block_1s": 1.0}[profile]
    boundaries = set(float(t) for t in np.arange(0.0, HORIZON_S + 1e-9, command_dt))
    boundaries.update([0.0, HORIZON_S])
    for event_name in ("perturbation_onset_s", "perturbation_recovery_s"):
        event_t = float(scenario[event_name]) - float(start_time)
        if 0.0 < event_t < HORIZON_S:
            boundaries.add(event_t)
    boundaries = sorted(boundaries)

    y = y0.copy()
    states = {0.0: y.copy()}
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        mid = 0.5 * (left + right)
        scale = profile_scale(profile, sign, mid)
        s_mid = dict(scenario)
        s_mid["generator_load_W"] = float(scenario["generator_load_W"]) * (1.0 + scale)
        fp_mid, load_mid = stage7.forcing(s_mid, start_time + mid + 1e-10)
        if not (lo <= float(load_mid) <= hi):
            raise ValueError(
                f"time-varying generator command {load_mid:.6f} W outside "
                f"frozen screening interval [{lo}, {hi}] W at t={start_time+mid:.6f} s"
            )
        def rhs(tau, q):
            return plant.derivatives(
                start_time + float(tau), q,
                fission_power_multiplier=float(fp_mid),
                generator_load_W=float(load_mid),
            )[0]
        segment_grid = [float(t) for t in grid if left < float(t) <= right + 1e-9]
        if not segment_grid or abs(segment_grid[-1] - right) > 1e-9:
            segment_grid.append(float(right))
        sol = solve_ivp(
            rhs, (left, right), y, t_eval=segment_grid, method="BDF",
            rtol=1e-7, atol=1e-9, max_step=0.05
        )
        if not sol.success or sol.y.shape[1] != len(segment_grid):
            raise RuntimeError(f"File 74 segmented BDF integration failed: {sol.message}")
        for jj, t_saved in enumerate(segment_grid):
            if any(abs(t_saved - float(t)) < 1e-9 for t in grid):
                states[float(t_saved)] = sol.y[:, jj].copy()
        y = sol.y[:, -1].copy()

    X, Y = [], []
    initial_full = np.asarray(initial_state, dtype=float)
    for tau in grid:
        scale = profile_scale(profile, sign, float(tau))
        s_t = dict(scenario)
        s_t["generator_load_W"] = float(scenario["generator_load_W"]) * (1.0 + scale)
        abs_t = float(start_time + tau)
        fp_t, load_t = stage7.forcing(s_t, abs_t + 1e-10)
        if not (lo <= float(load_t) <= hi):
            raise ValueError(f"generator command outside frozen screening interval at t={abs_t:.6f} s")
        rec = stage7.checked_record(plant, s_t, abs_t, states[float(tau)])
        static = [float(scenario[n]) for n in static_names]
        X.append(static + initial_full.tolist() + [float(fp_t), float(load_t), float(tau)])
        Y.append([float(rec[n]) for n in TARGET_NAMES])

    X, Y = np.asarray(X, float), np.asarray(Y, float)
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise RuntimeError("Non-finite shifted control-history reference trajectory.")
    return {
        "X": X, "Y": Y, "kind": "shifted_control_history",
        "sample_id": str(scenario["sample_id"]),
        "split": None,
        "start_time_s": float(start_time),
        "profile": str(profile), "pair_sign": int(sign),
        "pair_id": f"{scenario['sample_id']}|t{start_time:.1f}|{profile}",
        "command_scale": float(sign) * COMMAND_PERTURBATION,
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
    """Matched response metrics stratified by shifted start and command profile."""
    grouped = {}
    for item in pairs:
        grouped.setdefault(str(item["pair_id"]), {})[int(item["pair_sign"])] = item
    rows = []
    pidx = TARGET_NAMES.index("generator_electrical_power_W")
    widx = TARGET_NAMES.index("shaft_speed_rad_s")
    for pair_id, cases in sorted(grouped.items()):
        if -1 not in cases or 1 not in cases:
            continue
        neg, pos = cases[-1], cases[1]
        pn = predict_item(model, neg, xm, xs, ym, ys, max_len)
        pp = predict_item(model, pos, xm, xs, ym, ys, max_len)
        for name, idx in [("generator_electrical_power_W", pidx),
                          ("shaft_speed_rad_s", widx)]:
            ref_delta = pos["Y"][:, idx] - neg["Y"][:, idx]
            pred_delta = pp[:, idx] - pn[:, idx]
            for k, label in [(1, "0.5s"), (-1, "5s")]:
                rr, pr = float(ref_delta[k]), float(pred_delta[k])
                rows.append({
                    "sample_id": str(neg["sample_id"]),
                    "split": str(neg["split"]),
                    "pair_id": pair_id,
                    "start_time_s": float(neg["start_time_s"]),
                    "profile": str(neg["profile"]),
                    "state": name, "horizon": label,
                    "reference_symmetric_delta": rr,
                    "predicted_symmetric_delta": pr,
                    "absolute_error": abs(pr-rr),
                    "relative_error": abs(pr-rr)/max(abs(rr), 1e-9),
                    "direction_match": bool(np.sign(pr)==np.sign(rr) and np.sign(rr)!=0),
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--patience", type=int, default=30)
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
    shifted_rows = traj[traj["t_s"].round(6).isin(SHIFTED_START_TIMES)]
    state_by_id_time = {
        (str(r["sample_id"]), round(float(r["t_s"]), 1)):
            np.asarray([float(r[n]) for n in TARGET_NAMES], float)
        for r in shifted_rows.to_dict("records")
    }
    shifted_state_complete_ids = {
        sid for sid in split_by_id
        if all((sid, round(float(t), 1)) in state_by_id_time for t in SHIFTED_START_TIMES)
    }
    missing_shifted_state_ids = sorted(set(split_by_id) - shifted_state_complete_ids)
    if len(shifted_state_complete_ids) < 200:
        raise RuntimeError(
            "Too few scenarios have all required shifted initial states: "
            f"{len(shifted_state_complete_ids)}."
        )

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
    print("Shifted starts            :", SHIFTED_START_TIMES)
    print("Command profiles          :", CONTROL_PROFILES)
    print("Control perturbations    : mirrored +/-2%; test split reserved for Stage 9D")
    print("Reference horizon         :", HORIZON_S, "s")
    print("Integration               : File 74 / BDF rtol=1e-7 atol=1e-9")
    print("Stage 6 screening interval :", GENERATOR_LOAD_BOUNDS_W)
    print("Generating control labels...", flush=True)

    # Only training and validation scenarios receive new paired command-history
    # labels. The original Stage 7 test scenarios remain untouched for Stage 9D.
    # Preflight the full time-varying Stage 7 generator-load profile before
    # running File 74 integrations. Both perturbed profiles must remain inside
    # the frozen Stage 6 screening interval. Do not clip or alter commands.
    eligible_ids = []
    excluded = []
    lo, hi = GENERATOR_LOAD_BOUNDS_W
    for sid in ids:
        scenario = params_by_id[sid]
        base = float(scenario["generator_load_W"])
        # Stage 7 forcing is piecewise constant. Check the complete five-second
        # interval, including both sides of the disturbance onset/recovery.
        check_times = list(np.linspace(0.5, max(SHIFTED_START_TIMES) + HORIZON_S, 141))
        for boundary_name in ("perturbation_onset_s", "perturbation_recovery_s"):
            boundary = float(scenario[boundary_name])
            if 0.5 <= boundary <= max(SHIFTED_START_TIMES) + HORIZON_S:
                check_times.extend([boundary - 1e-9, boundary + 1e-9])
        profile_loads = []
        for t_check in sorted(set(check_times)):
            _, load_value = stage7.forcing(scenario, float(t_check) + 1e-10)
            profile_loads.append(float(load_value))
        scaled_loads = [
            load_value * (1.0 + sign * COMMAND_PERTURBATION)
            for load_value in profile_loads for sign in (-1.0, 1.0)
        ]
        if min(scaled_loads) >= lo and max(scaled_loads) <= hi:
            eligible_ids.append(sid)
        else:
            excluded.append({
                "sample_id": sid,
                "split": split_by_id[sid],
                "base_command_W": base,
                "profile_min_W": min(profile_loads),
                "profile_max_W": max(profile_loads),
                "minus_2pct_profile_min_W": min(profile_loads) * (1.0 - COMMAND_PERTURBATION),
                "plus_2pct_profile_max_W": max(profile_loads) * (1.0 + COMMAND_PERTURBATION),
                "scaled_profile_min_W": min(scaled_loads),
                "scaled_profile_max_W": max(scaled_loads),
                "reason": "time-varying Stage 7 generator-load profile with ±2% command perturbation exceeds frozen Stage 6 screening interval",
            })

    # Scenarios without all three reference states are excluded from shifted
    # label generation, not repaired or interpolated.
    eligible_ids = [sid for sid in eligible_ids if sid in shifted_state_complete_ids]
    eligible_by_split_full = {
        sp: sum(split_by_id[sid] == sp for sid in eligible_ids)
        for sp in ("train", "validation", "test")
    }
    # A deterministic, stratified subset keeps the File 74 label-generation
    # workload practical while retaining the frozen train/validation split.
    # Original Stage 8A trajectories from all 256 scenarios remain in the
    # trajectory objective; only expensive shifted command-history labels are
    # budgeted here.
    def balanced_subset(split_name, budget):
        groups = {}
        for sid in eligible_ids:
            if split_by_id[sid] != split_name:
                continue
            row = params_by_id[sid]
            key = (str(row.get("scenario_origin", "unknown")),
                   str(row.get("forcing_profile", "unknown")))
            groups.setdefault(key, []).append(sid)
        rng = random.Random(SEED + {"train": 101, "validation": 211, "test": 307}[split_name])
        for values in groups.values():
            rng.shuffle(values)
        chosen = []
        keys = sorted(groups)
        while len(chosen) < min(budget, sum(len(v) for v in groups.values())):
            added = False
            for key in keys:
                if groups[key] and len(chosen) < budget:
                    chosen.append(groups[key].pop())
                    added = True
            if not added:
                break
        return chosen

    selected_ids = []
    for split_name, budget in SCENARIO_BUDGET_BY_SPLIT.items():
        selected_ids.extend(balanced_subset(split_name, budget))
    eligible_ids = sorted(selected_ids)
    eligible_by_split = {
        sp: sum(split_by_id[sid] == sp for sid in eligible_ids)
        for sp in ("train", "validation", "test")
    }
    if eligible_by_split["train"] < 10 or eligible_by_split["validation"] < 5:
        raise RuntimeError(
            "Insufficient ±2% eligible scenarios after frozen command-bound screening: "
            + json.dumps(eligible_by_split)
        )

    print("±2% eligible scenarios      :", eligible_by_split_full)
    print("Selected label scenarios    :", eligible_by_split)
    print("Label budget per split      :", SCENARIO_BUDGET_BY_SPLIT)
    print("Excluded by frozen bounds   :", len(excluded))
    if excluded:
        print("Excluded scenarios are recorded in the report; no command is clipped.")

    # Assign profile types in a balanced deterministic cycle within each split.
    # Every scenario contributes all three shifted start states, while the
    # constant/alternating/block profiles are balanced across scenarios.
    profile_assignment = {}
    for split_name in ("train", "validation", "test"):
        split_ids = sorted(sid for sid in eligible_ids if split_by_id[sid] == split_name)
        rng = random.Random(SEED + {"train": 11, "validation": 23, "test": 37}[split_name])
        shuffled = split_ids.copy()
        rng.shuffle(shuffled)
        for j, sid in enumerate(shuffled):
            for start_idx, start_time in enumerate(SHIFTED_START_TIMES):
                profile_assignment[(sid, start_time)] = CONTROL_PROFILES[(j + start_idx) % len(CONTROL_PROFILES)]

    requested = []
    for sid in eligible_ids:
        split = split_by_id[sid]
        for start_time in SHIFTED_START_TIMES:
            profile = profile_assignment[(sid, start_time)]
            for sign in (-1, 1):
                requested.append((sid, start_time, profile, sign))

    t0 = time.time()
    cache = open_reference_cache()
    cache_hits = 0
    cache_misses = 0
    turbine_map_failures = []
    map_domain_excluded_ids = set()
    fatal_failures = []

    for k, (sid, start_time, profile, sign) in enumerate(requested, 1):
        key = reference_cache_key(sid, start_time, profile, sign)
        try:
            item = get_cached_reference(cache, key)
            if item is not None:
                cache_hits += 1
            else:
                cache_misses += 1
                item = build_perturbed_reference(
                    stage7, plant_module, params_by_id[sid],
                    state_by_id_time[(sid, round(start_time, 1))],
                    start_time, static_names, profile, sign
                )
                put_cached_reference(cache, key, item)

            item["split"] = split_by_id[sid]
            control_items.append(item)

        except Exception as exc:
            failure = {
                "sample_id": sid, "split": split_by_id[sid],
                "start_time_s": start_time, "profile": profile,
                "pair_sign": sign, "pair_id": f"{sid}|t{start_time:.1f}|{profile}",
                "error_type": type(exc).__name__, "error": str(exc)[:500],
            }
            failed.append(failure)
            category = classify_reference_failure(failure["error"])
            failure["classification"] = category
            if category == "turbine_map_thermodynamic_admissibility":
                # The turbine polynomial returns T-ratio < 1 even though its
                # coordinates lie inside the nominal rectangular map window.
                # This is a map-output admissibility failure, not a solver crash.
                # Exclude only the matched +/- command pair for this start/profile.
                turbine_map_failures.append(failure)
            elif category == "component_map_domain":
                map_domain_excluded_ids.add(str(sid))
            else:
                fatal_failures.append(failure)

        if k == 1 or k % 20 == 0 or k == len(requested):
            print(
                f"  shifted control references {k}/{len(requested)}; "
                f"cache_hits={cache_hits}; generated={cache_misses}; "
                f"success={len(control_items)} failed={len(failed)}; "
                f"elapsed={(time.time()-t0)/60:.1f} min", flush=True
            )

    # Remove complete scenarios only for explicit compressor/component map
    # coordinate-domain failures. Do not remove unrelated shifted windows.
    if map_domain_excluded_ids:
        control_items = [
            x for x in control_items
            if str(x["sample_id"]) not in map_domain_excluded_ids
        ]

    # Remove only the mirrored pair associated with each turbine-map
    # thermodynamic-admissibility failure. The opposite command sign is not a
    # valid paired label once its counterpart is physically inadmissible.
    turbine_bad_pair_ids = {str(x["pair_id"]) for x in turbine_map_failures}
    if turbine_bad_pair_ids:
        control_items = [
            x for x in control_items
            if str(x["pair_id"]) not in turbine_bad_pair_ids
        ]

    if fatal_failures:
        cache.close()
        raise RuntimeError(
            f"{len(fatal_failures)} unexpected control-reference integrations failed. "
            "Completed references are safely cached; rerunning will reuse them. "
            "First failure: " + json.dumps(fatal_failures[0])
        )

    cache_completed_requests = int(
        cache.execute("SELECT COUNT(*) FROM ref_cache").fetchone()[0]
    )
    cache.close()

    # Require complete paired +/-2% labels for every scenario used in the
    # response gate. No single-sided pair is silently retained.
    pair_signs = {}
    for x in control_items:
        pair_signs.setdefault(str(x["pair_id"]), set()).add(int(x["pair_sign"]))
    complete_pair_ids = {pid for pid, signs in pair_signs.items() if {-1, 1}.issubset(signs)}
    control_items = [x for x in control_items if str(x["pair_id"]) in complete_pair_ids]
    complete_pairs_by_split = {
        sp: sum(x["split"] == sp for x in control_items if x["pair_sign"] == -1)
        for sp in ("train", "validation", "test")
    }
    if (complete_pairs_by_split["train"] < 10
            or complete_pairs_by_split["validation"] < 5):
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
    print("Training response-aware Conditional FNO with response-scale normalization...", flush=True)

    response_scales = estimate_response_scales(train_pairs, ys)
    response_scale_physical = {
        "early_0p5_to_1p5s": {
            "shaft_speed_rad_s": float(response_scales[0, 12] * ys[12]),
            "generator_electrical_power_W": float(response_scales[0, 17] * ys[17]),
        },
        "late_2p0_to_5p0s": {
            "shaft_speed_rad_s": float(response_scales[1, 12] * ys[12]),
            "generator_electrical_power_W": float(response_scales[1, 17] * ys[17]),
        },
    }
    print("Training-only control-response RMS scales:", response_scale_physical, flush=True)

    model = ConditionalFNO()
    model, history, best_val, best_epoch, best_val_mse, best_val_pair = train_model(
        model, tr, va, train_pair_loader, val_pair_loader, response_scales,
        args.epochs, args.patience
    )
    test_loss = evaluate(model, te)

    # Matched response diagnostics are computed separately by split.
    # This run generates no new test-split control labels. The validation
    # response metrics are a preliminary candidate screen only; a saved
    # candidate still requires the separate Stage 9D held-out assessment.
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
        return {
            "pairs_evaluated": len({r["sample_id"] for r in rows}),
            "response_rows": len(rows),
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
    if validation_metrics is None:
        raise RuntimeError("No complete VALIDATION +/-2% response pairs.")

    # This is only a preliminary candidate screen. The untouched Stage 7 test
    # scenarios are deliberately not labelled or used here; Stage 9D performs
    # the final held-out shifted-window assessment on that test split.
    ACCEPT_MEDIAN_REL_POWER = 0.25
    ACCEPT_MEDIAN_REL_SHAFT = 0.25
    ACCEPT_DIRECTION = 0.95
    power_med = validation_metrics["generator_power_median_relative_error"]
    power_direction = validation_metrics["generator_power_direction_match_fraction"]
    shaft_med = validation_metrics["shaft_speed_median_relative_error"]
    shaft_direction = validation_metrics["shaft_speed_direction_match_fraction"]
    direction_fraction = validation_metrics["overall_direction_match_fraction"]
    median_rel = validation_metrics["median_relative_error_all_states"]
    p90_rel = validation_metrics["p90_relative_error_all_states"]
    max_rel = validation_metrics["maximum_relative_error_all_states"]
    accepted = (
        power_med <= ACCEPT_MEDIAN_REL_POWER and
        power_direction >= ACCEPT_DIRECTION and
        shaft_med <= ACCEPT_MEDIAN_REL_SHAFT and
        shaft_direction >= ACCEPT_DIRECTION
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
            "shifted_initial_state_training": True,
            "profile_assignment": "deterministic balanced profile allocation across scenarios and shifted start times within each frozen split",
            "command_envelope_policy": "The complete time-varying Stage 7 generator-load forcing profile is multiplied by (1±0.02); only scenarios whose full perturbed profile remains inside the frozen Stage 6 screening interval are used; no clipping.",
            "command_perturbation_application": "Mirrored ±2% constant, 0.5-s alternating, or 1-s block generator-load command histories are applied to the time-varying Stage 7 generator-load profile. Each scenario is represented at shifted initial states 0.5, 1.5 and 2.5 s. Original Stage 7 fission forcing is retained.",
            "heldout_perturbations": list(EVAL_PERTURBATIONS),
            "shifted_start_times_s": list(SHIFTED_START_TIMES),
            "command_history_profiles": list(CONTROL_PROFILES),
            "horizon_s": HORIZON_S,
            "dt_s": DT_S,
            "reference_integrator": "BDF",
            "reference_rtol": 1e-7,
            "reference_atol": 1e-9,
            "generator_load_bounds_W": list(GENERATOR_LOAD_BOUNDS_W),
            "successful_labels": len(control_items),
            "failed_labels": len(failed),
            "reference_cache": str(REFERENCE_CACHE.relative_to(HERE)),
            "reference_cache_completed_requests": cache_completed_requests,
            "reference_cache_hits_this_run": cache_hits,
            "reference_cache_generated_this_run": cache_misses,
            "turbine_map_admissibility_failures": turbine_map_failures,
            "turbine_map_admissibility_excluded_pair_count": len(turbine_bad_pair_ids),
            "eligible_scenarios_by_split_before_label_budget": eligible_by_split_full,
            "selected_label_scenarios_by_split": eligible_by_split,
            "label_scenario_budget_by_split": SCENARIO_BUDGET_BY_SPLIT,
            "excluded_scenarios_missing_shifted_initial_states": missing_shifted_state_ids,
            "excluded_scenarios_by_frozen_bounds": excluded,
            "map_domain_excluded_scenarios": sorted(map_domain_excluded_ids),
            "map_domain_excluded_count": len(map_domain_excluded_ids),
            "fatal_reference_failures": fatal_failures,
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
                "common_initial_sample_excluded": True,
                "time_step_s": DT_S,
            },
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_composite_validation_score": best_val,
            "best_validation_trajectory_mse": best_val_mse,
            "best_validation_paired_response_loss": best_val_pair,
            "heldout_test_mse": test_loss,
            "training_objective": "Trajectory MSE plus horizon-stratified paired response loss over matched mirrored constant, 0.5-s alternating and 1-s block generator-load histories from shifted initial states at 0.5, 1.5 and 2.5 s. Shaft-speed and generator-power paired errors are normalized by separate early/late RMS command-response scales estimated exclusively from training pairs; the early response retains twice the aggregate weight of the late response. Shaft speed and generator electrical power retain fourfold state weights; fuel and core-outlet temperatures retain twofold weights.",
            "training_only_response_rms_scales_physical_units": response_scale_physical,
            "response_scale_estimation": "RMS of normalized mirrored-pair reference differences over early indices 0.5-1.5 s and late indices 2.0-5.0 s, calculated using training pairs only; no validation or test data enter scale estimation.",
            "batch_size": args.batch_size,
            "seed": SEED,
            "device": str(DEVICE),
            "paired_response_scales_normalized": response_scales.tolist(),
            "paired_response_scales_physical_units": response_scale_physical,
            "paired_response_scale_source": "training pairs only",
            "history": history,
        },
        "heldout_control_response_gate": {
            "acceptance_split": "validation_preliminary_screen_only",
            "validation_screen_metrics": validation_metrics,
            "test_gate_metrics": None,
            "test_control_labels_generated": False,
            "pairs_evaluated": validation_metrics["pairs_evaluated"],
            "response_rows": len(validation_rows),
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
            "gate_basis": "Validation scenarios are used for early stopping and this preliminary candidate screen. No Stage 7 test-scenario command labels are generated; the untouched test split is reserved for Stage 9D final assessment.",
            "detailed_response_rows": response_rows,
        },
        "split_provenance": {
            "validation_scenarios_used_for_early_stopping_and_preliminary_candidate_screen": True,
            "test_scenarios_held_out_from_candidate_training_and_stage9c_screen": True,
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
            "candidate_replaces_existing_Stage9C_checkpoint": False,
            "candidate_saved_pending_Stage9D_validation": bool(accepted),
            "receding_horizon_MPC_readiness": "NOT ESTABLISHED; STAGE 9D VALIDATION REQUIRED" if accepted else "NOT ESTABLISHED; STAGE 9C CONTROL-RESPONSE GATE FAILED",
            "next_action": "If the Stage 9C matched-response gate passes, run Stage9D_ShiftedCandidate_Validation.py against the separately saved candidate. Promote it only if the shifted-window response and uncertainty assessment is acceptable. If the Stage 9C gate fails, preserve the existing checkpoint and review the candidate report. Do not run nominal MPC yet.",
        },
    }

    # Save a separate candidate only after the preliminary validation screen
    # passes. The established Stage 9C checkpoint is never overwritten here.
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
            "training_source": "Frozen Stage 8A trajectories plus File 74 shifted-state and piecewise generator-load command-history labels.",
            "training_control_perturbation": list(TRAIN_PERTURBATION),
            "shifted_start_times_s": list(SHIFTED_START_TIMES),
            "command_history_profiles": list(CONTROL_PROFILES),
            "excluded_scenarios_by_frozen_bounds": excluded,
            "heldout_control_perturbations": list(EVAL_PERTURBATIONS),
            "paired_response_scales_normalized": response_scales.tolist(),
            "paired_response_scales_physical_units": response_scale_physical,
        }
        torch.save(payload, OUT_CHECKPOINT)
        report["checkpoint"] = str(OUT_CHECKPOINT.relative_to(HERE))
        report["promotion_status"] = "CANDIDATE ONLY; NOT PROMOTED UNTIL STAGE 9D PASSES"
    else:
        report["checkpoint"] = "NO CANDIDATE SAVED; EXISTING CHECKPOINT PRESERVED"
        report["promotion_status"] = "NOT PROMOTED"

    OUT_REPORT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    print("-" * 78)
    print("CONTROL-ORIENTED RETRAINING RESULT")
    print("Best composite validation score     :", f"{best_val:.7g}")
    print("Best validation trajectory MSE       :", f"{best_val_mse:.7g}")
    print("Best validation paired-response loss:", f"{best_val_pair:.7g}")
    print("Held-out test MSE                   :", f"{test_loss:.7g}")
    print("Validation generator-power median rel. error:", f"{power_med:.6g}")
    print("Validation generator-power direction agreement:", f"{power_direction:.3f}")
    print("Validation overall direction agreement:", f"{direction_fraction:.3f}")
    print("PRELIMINARY CANDIDATE SCREEN        :", "PASS" if accepted else "FAIL")
    print("Physical actuator                   : NOT ESTABLISHED")
    print("Existing checkpoint replaced        :", "YES" if accepted else "NO")
    print("Report                              :", OUT_REPORT.relative_to(HERE))
    print("=" * 78)

if __name__ == "__main__":
    main()
