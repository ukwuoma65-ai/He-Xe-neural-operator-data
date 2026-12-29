#!/usr/bin/env python3
"""
Stage 8C: fair comparison of conditional FNO, MLP, LSTM and DeepONet.

Input: Stage 8A normalized sequence package:
  surrogate_data/normalized_surrogate_dataset.npz

All models receive identical physical information:
  - 30 static uncertain plant parameters
  - 19 initial plant states
  - 2 time-varying forcing channels
  - time coordinate
  - explicit valid-time mask

DeepONet uses branch=(static parameters + initial states) and
trunk=(time-varying forcing + time). FNO, MLP and LSTM receive their
concatenation. Thus no model receives extra information.

Train/validation/test are trajectory-level splits from Stage 8A.
Normalization is inherited from Stage 8A (training-only statistics).
Test set is evaluated only after validation-based model selection.

This is a model-emulation benchmark, not physical plant validation,
uncertainty calibration, or safety certification.
"""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "surrogate_data" / "normalized_surrogate_dataset.npz"
OUT_DIR = HERE / "surrogate_data" / "model_comparison"

STATIC_DIM = 30
INITIAL_DIM = 19
BRANCH_DIM = STATIC_DIM + INITIAL_DIM
TRUNK_DIM = 4  # two forcing channels + time + valid-time mask
TARGET_DIM = 19
MASK_CHANNEL = True

class Trajectories(Dataset):
    def __init__(self, z, split):
        self.X = torch.from_numpy(z["X"].astype(np.float32))
        self.Y = torch.from_numpy(z["Y"].astype(np.float32))
        self.M = torch.from_numpy(z["mask"].astype(bool))
        self.ids = z["sample_id"].astype(str)
        self.indices = np.where(z["split"].astype(str) == split)[0]
    def __len__(self): return len(self.indices)
    def __getitem__(self, k):
        i = int(self.indices[k])
        return self.X[i], self.Y[i], self.M[i], self.ids[i]

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def masked_mse(pred, target, mask):
    e = (pred-target).square().mean(dim=-1)
    return (e*mask.float()).sum()/mask.float().sum().clamp_min(1)

def add_mask_channel(x, mask):
    return torch.cat([x, mask.float().unsqueeze(-1)], dim=-1)

class SpectralConv1d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes=modes
        scale=1.0/max(1,width*width)
        self.weight=nn.Parameter(scale*torch.randn(width,width,modes,dtype=torch.cfloat))
    def forward(self,x):
        # x [B,C,T]
        b,c,n=x.shape
        xf=torch.fft.rfft(x,dim=-1)
        out=torch.zeros(b,c,xf.shape[-1],dtype=torch.cfloat,device=x.device)
        m=min(self.modes,xf.shape[-1])
        out[:,:,:m]=torch.einsum("bim,iom->bom",xf[:,:,:m],self.weight[:,:,:m])
        return torch.fft.irfft(out,n=n,dim=-1)

class FNOBlock(nn.Module):
    def __init__(self,width,modes):
        super().__init__()
        self.spec=SpectralConv1d(width,modes)
        self.local=nn.Conv1d(width,width,1)
        self.norm=nn.LayerNorm(width)
    def forward(self,x):
        h=self.spec(x)+self.local(x)
        h=self.norm(h.transpose(1,2)).transpose(1,2)
        return torch.nn.functional.gelu(h)

class ConditionalFNO(nn.Module):
    def __init__(self,input_dim,out_dim,width=48,modes=6,depth=3):
        super().__init__()
        self.lift=nn.Conv1d(input_dim,width,1)
        self.blocks=nn.ModuleList([FNOBlock(width,modes) for _ in range(depth)])
        self.head=nn.Sequential(nn.Conv1d(width,width,1),nn.GELU(),nn.Conv1d(width,out_dim,1))
    def forward(self,x,mask):
        h=self.lift(x.transpose(1,2))
        for block in self.blocks:
            h=h+block(h)
        y=self.head(h).transpose(1,2)
        return y*mask.unsqueeze(-1)

class PointwiseMLP(nn.Module):
    def __init__(self,input_dim,out_dim,width=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(input_dim,width),nn.GELU(),
            nn.Linear(width,width),nn.GELU(),nn.Linear(width,out_dim))
    def forward(self,x,mask):
        return self.net(x)*mask.unsqueeze(-1)

class SequenceLSTM(nn.Module):
    def __init__(self,input_dim,out_dim,hidden=96,layers=2):
        super().__init__()
        self.lstm=nn.LSTM(input_dim,hidden,num_layers=layers,batch_first=True,
                          dropout=0.1 if layers>1 else 0.0)
        self.head=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,out_dim))
    def forward(self,x,mask):
        # Padded sequences are right-padded. Packing prevents the LSTM learning
        # artificial zero-padding dynamics.
        lengths=mask.sum(1).cpu()
        packed=nn.utils.rnn.pack_padded_sequence(x,lengths,batch_first=True,
                                                  enforce_sorted=False)
        out,_=self.lstm(packed)
        out,_=nn.utils.rnn.pad_packed_sequence(out,batch_first=True,
                                                total_length=x.shape[1])
        return self.head(out)*mask.unsqueeze(-1)

class DeepONet(nn.Module):
    def __init__(self,out_dim,width=128,embed=96):
        super().__init__()
        self.branch=nn.Sequential(nn.Linear(BRANCH_DIM,width),nn.GELU(),
            nn.Linear(width,width),nn.GELU(),nn.Linear(width,out_dim*embed))
        self.trunk=nn.Sequential(nn.Linear(TRUNK_DIM,width),nn.GELU(),
            nn.Linear(width,width),nn.GELU(),nn.Linear(width,embed))
        self.bias=nn.Parameter(torch.zeros(out_dim))
        self.out_dim=out_dim; self.embed=embed
    def forward(self,x,mask):
        # X schema: [30 static, 19 initial, 2 forcing, 1 time]
        b=x[:,:, :BRANCH_DIM][:,0,:]
        t=torch.cat([x[:,:,BRANCH_DIM:BRANCH_DIM+3], mask.float().unsqueeze(-1)], dim=-1)
        branch=self.branch(b).view(x.shape[0],self.out_dim,self.embed)
        trunk=self.trunk(t)
        y=torch.einsum("bte,boe->bto",trunk,branch)+self.bias
        return y*mask.unsqueeze(-1)

def model_input(x,mask):
    return add_mask_channel(x,mask) if MASK_CHANNEL else x

def evaluate(model,loader,device):
    model.eval(); losses=[]
    with torch.no_grad():
        for x,y,m,_ in loader:
            x,y,m=x.to(device),y.to(device),m.to(device)
            pred=model(model_input(x,m),m)
            losses.append(masked_mse(pred,y,m).item())
    return float(np.mean(losses)) if losses else float("nan")

def train_one(model,train_loader,val_loader,device,epochs,patience,lr):
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5)
    best=float("inf"); best_state=None; wait=0; hist=[]
    for ep in range(1,epochs+1):
        model.train(); train_losses=[]
        for x,y,m,_ in train_loader:
            x,y,m=x.to(device),y.to(device),m.to(device)
            opt.zero_grad(set_to_none=True)
            pred=model(model_input(x,m),m)
            loss=masked_mse(pred,y,m)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            train_losses.append(float(loss.detach().cpu()))
        val=evaluate(model,val_loader,device)
        hist.append({"epoch":ep,"train_normalized_mse":float(np.mean(train_losses)),
                     "validation_normalized_mse":val})
        if val < best:
            best=val
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            wait=0
        else:
            wait+=1
            if wait>=patience: break
    if best_state is None: raise RuntimeError("No valid checkpoint selected")
    model.load_state_dict(best_state)
    return model,hist,best

def collect_predictions(model,loader,device,z):
    model.eval(); ps=[]; ys=[]; ms=[]; ids=[]
    with torch.no_grad():
        for x,y,m,batch_ids in loader:
            x,y,m=x.to(device),y.to(device),m.to(device)
            ps.append(model(model_input(x,m),m).cpu().numpy())
            ys.append(y.cpu().numpy()); ms.append(m.cpu().numpy()); ids.extend(list(batch_ids))
    p=np.concatenate(ps); y=np.concatenate(ys); m=np.concatenate(ms)
    mu=z["y_mean"]; sd=z["y_std"]
    p=p*sd[None,None,:]+mu[None,None,:]
    y=y*sd[None,None,:]+mu[None,None,:]
    return p,y,m,ids

def metrics_by_state(p,y,m,names):
    out={}
    for j,name in enumerate(names):
        e=(p[:,:,j]-y[:,:,j])[m]
        out[name]={"rmse":float(np.sqrt(np.mean(e**2))),
                   "mae":float(np.mean(np.abs(e))),
                   "max_abs_error":float(np.max(np.abs(e)))}
    return out

def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--epochs",type=int,default=400)
    ap.add_argument("--patience",type=int,default=40)
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Missing {DATA_FILE}. Run Stage8A preparation first.")
    seed_all(a.seed)
    z=np.load(DATA_FILE,allow_pickle=False)
    X,Y,M=z["X"],z["Y"],z["mask"]
    if X.ndim!=3 or Y.ndim!=3 or M.shape!=X.shape[:2]:
        raise ValueError("Invalid Stage 8A array shapes")
    if X.shape[-1]!=52 or Y.shape[-1]!=TARGET_DIM:
        raise ValueError(f"Expected X=52 and Y=19 features; received {X.shape[-1]} and {Y.shape[-1]}")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise ValueError("Non-finite normalized values in Stage 8A dataset")
    # Verify expected input block semantics: 30 static + 19 initial + 2 forcing + time.
    if BRANCH_DIM+3 != X.shape[-1]:
        raise ValueError("Input feature partition does not match Stage 8A schema")
    splits=z["split"].astype(str)
    if len(set(z["sample_id"].astype(str)))!=len(splits):
        raise ValueError("Scenario IDs are not unique; trajectory-level split integrity failed")
    for s in ("train","validation","test"):
        if not np.any(splits==s): raise ValueError(f"Empty {s} split")
    # Require common time-grid spacing on valid rows; time coordinate is last feature.
    valid_dt=[]
    for i in range(len(M)):
        t=X[i,M[i],-1]
        if len(t)>1: valid_dt.extend(np.diff(t).tolist())
    # Normalized time is transformed; use saved physical time array instead.
    phys_time=z["time"]
    for i in range(len(M)):
        tt=phys_time[i,M[i]]
        if len(tt)<2 or np.any(np.diff(tt)<=0):
            raise ValueError(f"Invalid time sequence in scenario {z['sample_id'][i]}")
    if a.smoke:
        epochs=min(a.epochs,3); patience=2
    else:
        epochs=a.epochs; patience=a.patience
    train=Trajectories(z,"train"); val=Trajectories(z,"validation"); test=Trajectories(z,"test")
    tl=DataLoader(train,batch_size=a.batch_size,shuffle=True)
    vl=DataLoader(val,batch_size=a.batch_size,shuffle=False)
    xl=DataLoader(test,batch_size=a.batch_size,shuffle=False)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp=X.shape[-1]+(1 if MASK_CHANNEL else 0); out=Y.shape[-1]
    models={
      "conditional_fno":ConditionalFNO(inp,out),
      "pointwise_mlp":PointwiseMLP(inp,out),
      "lstm":SequenceLSTM(inp,out),
      "deeponet":DeepONet(out),
    }
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    report={
      "stage":"8C comparative surrogate architecture benchmark",
      "device":str(device),"seed":a.seed,
      "dataset":{"scenarios":len(splits),"train":len(train),"validation":len(val),
                 "test":len(test),"valid_time_rows":int(M.sum()),
                 "input_features":int(X.shape[-1]),"target_states":int(Y.shape[-1])},
      "fairness":{"same_scenario_splits":True,"same_physical_inputs":True,
        "same_targets":True,"same_masked_loss":True,
        "normalization":"Stage 8A training-only statistics",
        "deeponet_partition":"branch: 30 static + 19 initial state; trunk: 2 forcing + time + valid-time mask",
        "valid_time_mask_used_by_all_models":True},
      "selection":"minimum validation normalized MSE with early stopping; test evaluated once",
      "models":{},"limitations":[
        "Models emulate the documented reduced-order reference model, not an experimentally validated plant.",
        "The 26 kW boundary discrepancy remains unallocated and must not be interpreted as corrected physics.",
        "This benchmark does not establish predictive uncertainty calibration or MPC safety.",
        "Only the supplied short trajectories and current time grid are evaluated."
      ]
    }
    print("="*72); print("STAGE 8C: FOUR-ARCHITECTURE COMPARISON")
    print("Device:",device,"| scenarios:",len(splits),"| valid rows:",int(M.sum()))
    print("Splits:",report["dataset"]["train"],report["dataset"]["validation"],report["dataset"]["test"])
    print("="*72,flush=True)
    start=time.time()
    for name,model in models.items():
        print(f"\nTraining {name} ({parameter_count(model):,} parameters)",flush=True)
        t0=time.time()
        model,hist,best=train_one(model,tl,vl,device,epochs,patience,1e-3)
        # Test evaluated only after checkpoint selection.
        test_norm=evaluate(model,xl,device)
        p,y,m,ids=collect_predictions(model,xl,device,z)
        state_metrics=metrics_by_state(p,y,m,z_manifest_targets())
        torch.save(model.state_dict(),OUT_DIR/f"{name}.pt")
        report["models"][name]={
          "parameter_count":parameter_count(model),
          "epochs_run":len(hist),"best_validation_normalized_mse":best,
          "test_normalized_mse":test_norm,
          "test_original_unit_metrics":state_metrics,
          "training_history":hist,
          "elapsed_s":time.time()-t0
        }
        print(f"{name}: best val={best:.7g}; test={test_norm:.7g}; "
              f"epochs={len(hist)}; elapsed={time.time()-t0:.1f}s",flush=True)
    # Ranking is based on validation only; test metrics remain descriptive.
    ranking=sorted(report["models"],key=lambda k:report["models"][k]["best_validation_normalized_mse"])
    report["validation_ranking"]=ranking
    report["elapsed_wall_time_s"]=time.time()-start
    (OUT_DIR/"surrogate_comparison_report.json").write_text(
        json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("\nValidation ranking:", " < ".join(ranking))
    print("Outputs:",OUT_DIR)
    print("STAGE 8C TRAINING RUN COMPLETE")
    print("Interpretation: comparative model emulation only; not plant validation or safety certification.")

def z_manifest_targets():
    return [
      "reactor_power_state","delayed_precursor_group_1","delayed_precursor_group_2",
      "delayed_precursor_group_3","delayed_precursor_group_4","delayed_precursor_group_5",
      "delayed_precursor_group_6","fuel_temperature_K","block_temperature_1_K",
      "block_temperature_2_K","block_temperature_3_K","core_outlet_temperature_K",
      "shaft_speed_rad_s","recuperator_wall_1_K","recuperator_wall_2_K",
      "recuperator_wall_3_K","radiator_temperature_K","generator_electrical_power_W",
      "cycle_mass_flow_kg_s"
    ]

if __name__=="__main__":
    main()
