#!/usr/bin/env python3
"""Stage 9C: *conditional model-level* generator-loading nominal MPC baseline.

Replaces the existing exploratory_receding_horizon_trial.py. Keeps the existing JSON report.
Does not change File 74, Stage 8A/8C assets or the promoted Stage 9C checkpoint.

Boundary of inference: the generator_load_W File 74 input has a first-order
Pgen equation and model-level shaft-loading coupling. There is NO independently
specified physical generator converter, actuator rate limit, load-dump path,
real demand dynamics, or source-supported nuclear safety constraint. This is
therefore a numerical/model-level research case, not safety-constrained MPC.

Training of the new checkpoint used ±2% generator-load commands held over 5 s
from Stage 7 initial states at t=0.5 s. Receding-horizon sequences and arbitrary
actuator histories have NOT been independently validated. An attempted multi-step
experiment is explicitly marked preliminary and cannot imply deployment readiness.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent
A9 = ROOT/'control_readiness/control_problem_definition.json'
B9 = ROOT/'control_readiness/control_uncertainty_definition.json'
R9 = ROOT/'control_readiness/control_surrogate_training_report.json'
C9 = ROOT/'control_readiness/control_oriented_conditional_fno.pt'
OUT = ROOT/'control_readiness/exploratory_receding_horizon_trial_report.json'
M8 = ROOT/'surrogate_data/surrogate_dataset_manifest.json'
FILE74 = ROOT/'coupled_reactor_brayton_model.py'
P7 = ROOT/'transient_data/simulation_dataset_256_scenarios/scenario_parameters.csv'
T7 = ROOT/'transient_data/simulation_dataset_256_scenarios/simulated_transient_trajectories.csv'
S7 = ROOT/'transient_dataset_generation.py'

HORIZON_S = 5.0
DT_S = 0.5
N_UPDATES = 4
START_S = 0.5
MAX_POINTS = 13
COMMAND_SCREEN_W = None  # No authoritative absolute generator-load limits are supplied.
RATIOS = (-0.02, -0.015, -0.01, -0.005, 0., 0.005, 0.01, 0.015, 0.02)
SELECTED_SCENARIO_ID = '33'  # validation; within the retraining ±2% design screen
# Analyst-selected performance normalization and cost weights (not validated controller tuning).
WEIGHTS = {'shaft_speed':0.25, 'electrical_service':1.0, 'command_deviation':0.02, 'control_move':0.02}
SPEED_SCALE = 500.0
POWER_SCALE = 10000.0
COMMAND_SCALE = 0.02


def sha(path):
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(path)


def load_json(path):return json.loads(path.read_text(encoding='utf-8'))


def load_module(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj


class SpectralConv1d(nn.Module):
    def __init__(self,width,modes):
        super().__init__()
        self.modes=modes
        self.weight=nn.Parameter(torch.randn(width,width,modes,dtype=torch.cfloat)/(width*width))
    def forward(self,x):
        b,c,n=x.shape
        xf=torch.fft.rfft(x,dim=-1)
        of=torch.zeros(b,c,xf.shape[-1],dtype=torch.cfloat,device=x.device)
        m=min(self.modes,xf.shape[-1])
        of[:,:,:m]=torch.einsum('bim,iom->bom',xf[:,:,:m],self.weight[:,:,:m])
        return torch.fft.irfft(of,n=n,dim=-1)


class FNOBlock(nn.Module):
    def __init__(self,width,modes):
        super().__init__()
        self.spec=SpectralConv1d(width,modes)
        self.local=nn.Conv1d(width,width,1)
        self.norm=nn.LayerNorm(width)
    def forward(self,x):
        h=self.spec(x)+self.local(x)
        return torch.nn.functional.gelu(self.norm(h.transpose(1,2)).transpose(1,2))


class ConditionalFNO(nn.Module):
    def __init__(self,nin,nout,width,modes,depth):
        super().__init__()
        self.lift=nn.Conv1d(nin,width,1)
        self.blocks=nn.ModuleList([FNOBlock(width,modes) for _ in range(depth)])
        self.head=nn.Sequential(nn.Conv1d(width,width,1),nn.GELU(),nn.Conv1d(width,nout,1))
    def forward(self,x,mask):
        h=self.lift(x.transpose(1,2))
        for block in self.blocks:h=h+block(h)
        return self.head(h).transpose(1,2)*mask.unsqueeze(-1)


def checked_state(stage7, plant, t, y, fp, cmd):
    """Use exactly the applied command for diagnostics; no unperturbed forcing."""
    if np.asarray(y).shape!=(18,) or not np.all(np.isfinite(y)):
        raise ValueError('Invalid 18-state reference vector')
    dy,d=plant.derivatives(t,np.asarray(y,float),
         fission_power_multiplier=float(fp),generator_load_W=float(cmd))
    if not np.all(np.isfinite(dy)):
        raise ValueError('Nonfinite File74 derivatives')
    if not d.get('algebraic_cycle_iteration_converged',False):
        raise ValueError('Flow/pressure closure did not converge')
    if not d.get('compressor_map_in_domain',False) or not d.get('turbine_map_in_domain',False):
        raise ValueError('Compressor/turbine map domain not established')
    margins=[]
    for name,(lo,hi) in stage7.MAP_BOUNDS.items():
        v=float(d[name])
        if not (math.isfinite(v) and lo < v <= hi):
            raise ValueError(f'{name} outside comparison map: {v}')
        margins.append(min((v-lo)/(hi-lo),(hi-v)/(hi-lo)))
    state=np.array(list(np.asarray(y,float))+[float(d['cycle_mass_flow_kg_s'])],float)
    if not np.all(np.isfinite(state)):raise ValueError('Nonfinite observable')
    return state,float(min(margins))


def integrate_half_s(plant,t,y,fp,cmd):
    """One actual applied, piecewise-constant controller command."""
    sol=solve_ivp(
        lambda abs_t,q:plant.derivatives(abs_t,q,fission_power_multiplier=fp,generator_load_W=cmd)[0],
        (float(t),float(t+DT_S)),np.asarray(y,float),method='BDF',
        t_eval=[float(t+DT_S)],rtol=1e-7,atol=1e-9,max_step=0.05,
    )
    if not sol.success or sol.y.shape!=(18,1):
        raise RuntimeError('File74 numerical integration failed: '+str(sol.message))
    return np.asarray(sol.y[:,-1],float)


def main():
    required=[A9,B9,R9,C9,M8,FILE74,P7,T7,S7]
    missing=[str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:raise FileNotFoundError('Missing inputs: '+', '.join(missing))
    a,b,r,m=map(load_json,(A9,B9,R9,M8))
    assert a['stage']=='9A' and b['stage']=='9B' and r['stage']=='9C'
    formulation='GENERATOR_SIDE_MODEL_LEVEL_CANDIDATE_SURROGATE_GATE_PASSED_PHYSICAL_ACTUATOR_PENDING'
    if a.get('control_formulation_decision')!=formulation:
        raise RuntimeError('Stage 9A generator-side interface not installed. Run revised Stage 9A first.')
    if b['control_formulation_binding'].get('candidate_input')!='generator_load_command_W':
        raise RuntimeError('Stage 9B is not bound to the generator command. Run revised Stage 9B.')
    if a['stage9C_promoted_surrogate']['checkpoint_sha256']!=sha(C9) or a['stage9C_promoted_surrogate']['report_sha256']!=sha(R9):
        raise RuntimeError('Promoted checkpoint/report provenance differs from revised Stage9A')
    if b['frozen_inputs']['stage9C_checkpoint_sha256']!=sha(C9) or b['frozen_inputs']['stage9C_control_report_sha256']!=sha(R9):
        raise RuntimeError('Promoted checkpoint/report provenance differs from revised Stage9B')
    if b['frozen_inputs']['stage9A_interface_sha256']!=sha(A9):
        raise RuntimeError('Stage 9A/9B hash mismatch')
    if r['status']!='CONTROL_ORIENTED_CANDIDATE_ACCEPTED' or not r['heldout_control_response_gate']['accepted']:
        raise RuntimeError('Promoted surrogate acceptance record absent')
    if sha(FILE74)!=r['frozen_assets']['File74_sha256']:
        raise RuntimeError('Frozen File74 SHA mismatch')
    if sha(FILE74)!=a['frozen_assets']['hashes']['file74_sha256']:
        raise RuntimeError('Stage9A File74 SHA mismatch')
    if tuple(m['targets'])!=tuple(a['mpc_definition']['measured_or_estimated_state_vector']):
        raise RuntimeError('Target ordering differs between manifest and controller interface')
    if a['mpc_definition']['manipulated_variable']['name']!='generator_load_command_W':
        raise RuntimeError('Manipulated variable mismatch')
    if a['constraints']['certified_or_source_supported_plant_safety_constraints']['numeric_limits']:
        raise RuntimeError('Unexpected numerical plant safety limits appeared in Stage9A')
    if b['control_formulation_binding']['Stage8E_intervals_transfer_to_current_stage9C_FNO'] is not False:
        raise RuntimeError('Historic Stage8E intervals cannot be applied to this checkpoint')

    if not a.get('receding_horizon_surrogate_readiness', {}).get('shifted_window_validation_passed', False):
        raise RuntimeError('MPC blocked: shifted-window/reconditioning and switched-control-history validation has not passed. Complete that validation before MPC.')

    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    payload=torch.load(C9,map_location='cpu',weights_only=True)
    for k in ('stage','architecture','static_inputs','initial_state_conditioning','forcing_inputs','targets','x_mean','x_std','y_mean','y_std','state_dict'):
        if k not in payload:raise RuntimeError('Checkpoint missing '+k)
    if payload['stage']!='9C' or payload['architecture']!='ConditionalFNO':
        raise RuntimeError('Invalid promoted Stage9C checkpoint')
    if (payload['static_inputs']!=m['static_inputs'] or
        payload['initial_state_conditioning']!=m['initial_state_conditioning'] or
        payload['forcing_inputs']!=m['forcing_inputs'] or payload['targets']!=m['targets']):
        raise RuntimeError('Checkpoint feature/target ordering disagrees with frozen Stage8A manifest')
    if payload['forcing_inputs']!=['fission_power_multiplier_command','generator_load_command_W']:
        raise RuntimeError('Incompatible forcing-channel roles')
    xm=payload['x_mean'].cpu().numpy().astype(float)
    xs=payload['x_std'].cpu().numpy().astype(float)
    ym=payload['y_mean'].cpu().numpy().astype(float)
    ys=payload['y_std'].cpu().numpy().astype(float)
    if xm.shape!=(52,) or ym.shape!=(19,) or np.any(xs<=0) or np.any(ys<=0):
        raise RuntimeError('Unexpected or degenerate checkpoint normalization')
    if payload['input_dim_with_mask']!=53 or payload['output_dim']!=19:
        raise RuntimeError('Architecture shape mismatch')
    model=ConditionalFNO(int(payload['input_dim_with_mask']),int(payload['output_dim']),int(payload['width']),int(payload['modes']),int(payload['depth'])).to(device)
    model.load_state_dict(payload['state_dict'],strict=True)
    model.eval()
    ix={key:i for i,key in enumerate(payload['targets'])}

    ptab=pd.read_csv(P7); ttab=pd.read_csv(T7)
    ptab['sample_id']=ptab['sample_id'].astype(str);ttab['sample_id']=ttab['sample_id'].astype(str)
    exclusions={str(d['sample_id']) for d in r['control_training'].get('excluded_scenarios_by_unsupported_bounds', [])}
    exclusions|={str(d['sample_id']) for d in r['control_training']['map_domain_excluded_scenarios']}
    rows=ptab[(ptab['sample_id']==SELECTED_SCENARIO_ID)&(ptab['split']=='validation')]
    if len(rows)!=1 or SELECTED_SCENARIO_ID in exclusions:
        raise RuntimeError('Demonstrator scenario unavailable in valid development-validation domain')
    rec=ttab[(ttab['sample_id']==SELECTED_SCENARIO_ID)&np.isclose(ttab['t_s'].to_numpy(dtype=float),START_S)]
    if len(rec)!=1:raise RuntimeError('Source-state row ambiguous')
    stage7=load_module(S7,'stage9c_nominal_stage7_reference')
    plant_mod=stage7.load_model()
    sc=rows.iloc[0].to_dict()
    for k,v in list(sc.items()):
        if k not in ('sample_id','scenario_origin','forcing_profile','split','legacy_multiplier_mapping','legacy_multiplier_overlap_warning','rated_equilibrium_status'):
            try:sc[k]=float(v)
            except (ValueError,TypeError):pass
    state_names=list(stage7.STATE_NAMES)
    if state_names!=payload['targets'][:18]:raise RuntimeError('State ordering mismatch')
    initial=rec.iloc[0][state_names].to_numpy(dtype=float)
    fp,base_command=stage7.forcing(sc,START_S+1e-10)
    base_command=float(base_command);fp=float(fp)
    # No certified absolute command bounds exist. Use only the locally trained ±2% perturbation envelope.
    lo, hi = base_command * 0.98, base_command * 1.02
    # Demand reference is defined independently BEFORE any controller optimization.
    # Holding the Stage7 effective command is an analyst-defined fixed numerical
    # electrical-service reference, NOT an independent physical demand equation.
    demand_reference_W=float(base_command)
    speed_ref=float(sc['shaft_speed_reference_rad_s'])
    model_plant=stage7.make_plant(plant_mod,sc)
    base_plant=stage7.make_plant(plant_mod,sc)
    static=np.array([float(sc[k]) for k in payload['static_inputs']],float)
    rel_times=np.arange(0.,HORIZON_S+1e-10,DT_S)
    assert len(rel_times)==11
    if len(rel_times)>MAX_POINTS:raise RuntimeError('FNO temporal grid exceeds training-compatible shape')

    def predict(y19,cmd):
        rows=np.array([list(static)+list(y19)+[fp,float(cmd),float(dt)] for dt in rel_times],float)
        if rows.shape!=(11,52):raise RuntimeError('Input shape mismatch')
        norm=(rows-xm)/xs
        padded=np.zeros((1,MAX_POINTS,53),np.float32)
        padded[0,:11,:52]=norm.astype(np.float32)
        padded[0,:11,52]=1
        mask=torch.zeros((1,MAX_POINTS),device=device,dtype=torch.bool)
        mask[0,:11]=True
        with torch.no_grad():
            y=model(torch.from_numpy(padded).to(device),mask)[0,:11].cpu().numpy().astype(float)
        pred=y*ys+ym
        if not np.isfinite(pred).all():raise ValueError('Non-finite FNO output')
        init_err=float(np.sqrt(np.mean(((pred[0]-y19)/ys)**2)))
        return pred,init_err

    def objective(pred,cmd,last_cmd):
        # Independent service reference: not optimized to match cmd.
        terms={
            'shaft_speed':float(np.mean(((pred[1:,ix['shaft_speed_rad_s']]-speed_ref)/SPEED_SCALE)**2)),
            'electrical_service':float(np.mean(((pred[1:,ix['generator_electrical_power_W']]-demand_reference_W)/POWER_SCALE)**2)),
            'command_deviation':float(((cmd/base_command-1.)/COMMAND_SCALE)**2),
            'control_move':float(((cmd-last_cmd)/base_command/COMMAND_SCALE)**2),
        }
        weighted={key:float(WEIGHTS[key]*terms[key]) for key in terms}
        return {'raw':terms,'weighted':weighted,'total':float(sum(weighted.values()))}

    def state_guard(pred):
        # Training-response extrema are numerical OOD guards ONLY.
        ranges=a['constraints']['training_trajectory_state_support']['ranges']
        for name in ('shaft_speed_rad_s','generator_electrical_power_W','fuel_temperature_K','core_outlet_temperature_K'):
            mn=float(ranges[name]['min']); mx=float(ranges[name]['max'])
            vals=pred[1:,ix[name]]
            if not (np.isfinite(vals).all() and (vals>=mn).all() and (vals<=mx).all()):
                return False,name
        return True,None

    yctl=initial.copy();ybase=initial.copy();t=START_S;last_cmd=base_command
    steps=[];landscapes=[];stops=[]
    start=time.perf_counter()
    print('='*76)
    print('STAGE 9C NOMINAL MPC: GENERATOR-LOADING MODEL-LEVEL RESEARCH DEMONSTRATOR')
    print('='*76)
    print('Checkpoint SHA256:',sha(C9))
    print('File74 SHA256:',sha(FILE74))
    print('Scenario:',SELECTED_SCENARIO_ID,'(development-validation; not independent final holdout)')
    print('Frozen synthetic demand reference W:',f'{demand_reference_W:.3f}')
    print('Physical generator actuator: NOT ESTABLISHED')
    print('Commanded control histories: NOT INDEPENDENTLY VALIDATED')
    for step in range(N_UPDATES):
        yc19,margin_before=checked_state(stage7,model_plant,t,yctl,fp,last_cmd)
        yb19,_=checked_state(stage7,base_plant,t,ybase,fp,base_command)
        options=[]
        for ratio in RATIOS:
            cmd=float(base_command*(1.+ratio))
            if not (lo <= cmd <= hi): continue
            pred,initial_err=predict(yc19,cmd)
            if initial_err>1.0:continue
            valid,why=state_guard(pred)
            if not valid:continue
            cost=objective(pred,cmd,last_cmd)
            options.append({'ratio':float(ratio),'command_W':cmd,'predicted_objective':cost,
                            'initial_state_NRMSE':initial_err,
                            'predicted_0p5s_shaft_rad_s':float(pred[1,ix['shaft_speed_rad_s']]),
                            'predicted_0p5s_generator_W':float(pred[1,ix['generator_electrical_power_W']]),
                            '_prediction':pred})
        zero=next((o for o in options if abs(o['ratio'])<1e-9),None)
        if zero is None:
            stops.append({'step':step,'reason':'Baseline command prediction not feasible under OOD/initial-state guard'})
            break
        best=min(options,key=lambda q:q['predicted_objective']['total'])
        chosen=best if best['predicted_objective']['total']+1e-12<zero['predicted_objective']['total'] else zero
        applied=float(chosen['command_W'])
        # Actual model plant sees the chosen command; baseline sees the fixed
        # predeclared demand reference. Same File74, start state, and FP forcing.
        try:
            yctl_next=integrate_half_s(model_plant,t,yctl,fp,applied)
            ybase_next=integrate_half_s(base_plant,t,ybase,fp,base_command)
            next19,after_margin=checked_state(stage7,model_plant,t+DT_S,yctl_next,fp,applied)
            base19,_=checked_state(stage7,base_plant,t+DT_S,ybase_next,fp,base_command)
        except Exception as exc:
            stops.append({'step':step,'reason':str(exc),'candidate_command_W':applied})
            break
        pred=chosen['_prediction']
        one_step_nrmse=float(np.sqrt(np.mean(((pred[1]-next19)/ys)**2)))
        row={'step':step,'time_start_s':float(t),'time_end_s':float(t+DT_S),
             'model_command_W':applied,'no_action_command_W':base_command,
             'relative_command_vs_original':applied/base_command-1.,
             'independent_synthetic_electrical_demand_reference_W':demand_reference_W,
             'selected_predicted_objective':chosen['predicted_objective']['total'],
             'baseline_predicted_objective':zero['predicted_objective']['total'],
             'prediction_initial_state_NRMSE':chosen['initial_state_NRMSE'],
             'one_step_prediction_NRMSE':one_step_nrmse,
             'one_step_shaft_prediction_error_rad_s':float(pred[1,ix['shaft_speed_rad_s']]-next19[ix['shaft_speed_rad_s']]),
             'one_step_generator_prediction_error_W':float(pred[1,ix['generator_electrical_power_W']]-next19[ix['generator_electrical_power_W']]),
             'controlled_shaft_rad_s':float(next19[ix['shaft_speed_rad_s']]),
             'baseline_shaft_rad_s':float(base19[ix['shaft_speed_rad_s']]),
             'controlled_generator_W':float(next19[ix['generator_electrical_power_W']]),
             'baseline_generator_W':float(base19[ix['generator_electrical_power_W']]),
             'controlled_fuel_K':float(next19[ix['fuel_temperature_K']]),
             'controlled_outlet_K':float(next19[ix['core_outlet_temperature_K']]),
             'component_map_margin':after_margin}
        steps.append(row)
        landscapes.append({'step':step,'candidate_count':len(options),'candidates':[
            {k:v for k,v in option.items() if not k.startswith('_')} for option in options
        ]})
        yctl=yctl_next;ybase=ybase_next;t+=DT_S;last_cmd=applied
        print(f'  step {step+1}/{N_UPDATES} t={t:.2f}s load_cmd={applied:.2f}W one_step_NRMSE={one_step_nrmse:.4f}',flush=True)

    def rmse(arr):return float(np.sqrt(np.mean(np.asarray(arr,dtype=float)**2))) if arr else None
    cmp={}
    if steps:
        controlled_speed=rmse([x['controlled_shaft_rad_s']-speed_ref for x in steps])
        baseline_speed=rmse([x['baseline_shaft_rad_s']-speed_ref for x in steps])
        controlled_service=rmse([x['controlled_generator_W']-demand_reference_W for x in steps])
        baseline_service=rmse([x['baseline_generator_W']-demand_reference_W for x in steps])
        cmp={'controller_shaft_tracking_RMSE_rad_s':controlled_speed,
             'baseline_shaft_tracking_RMSE_rad_s':baseline_speed,
             'controller_electrical_service_RMSE_W':controlled_service,
             'baseline_electrical_service_RMSE_W':baseline_service,
             'shaft_improvement_fraction':((baseline_speed-controlled_speed)/baseline_speed if baseline_speed else None),
             'electrical_service_improvement_fraction':((baseline_service-controlled_service)/baseline_service if baseline_service else None),
             'mean_one_step_prediction_NRMSE':float(np.mean([x['one_step_prediction_NRMSE'] for x in steps])),
             'control_changed':any(abs(x['relative_command_vs_original'])>1e-9 for x in steps)}
    # Controller acceptance requires a defensible trade-off, not a positive
    # shaft metric obtained merely by violating the electrical-service goal.
    # The acceptance judgement below is descriptive, not a certified limit.
    if len(steps) != N_UPDATES:
        result='INCOMPLETE_OR_NUMERICALLY_INADMISSIBLE'
    elif (cmp['control_changed'] and cmp['controller_electrical_service_RMSE_W'] >
          cmp['baseline_electrical_service_RMSE_W']+1e-6):
        result='MODEL_LEVEL_ACTION_WITH_ELECTRICAL_SERVICE_DEGRADATION_NOT_ACCEPTED'
    elif not cmp['control_changed']:
        result='MODEL_LEVEL_NO_CONTROL_ACTION_NO_PERFORMANCE_GAIN'
    elif cmp['controller_shaft_tracking_RMSE_rad_s'] >= cmp['baseline_shaft_tracking_RMSE_rad_s']:
        result='MODEL_LEVEL_ACTION_WITHOUT_SHAFT_IMPROVEMENT_NOT_ACCEPTED'
    else:
        result='MODEL_LEVEL_EXPLORATORY_IMPROVEMENT_MORE_VALIDATION_REQUIRED' 
    report={
        'stage':'9C_nominal_MPC','status':result,
        'scientific_scope':'CONDITIONAL MODEL-LEVEL numerical loading policy ONLY; NOT real-plant MPC or safety-constrained control',
        'source_assets':{'File74_sha256':sha(FILE74),'promoted_Stage9C_checkpoint_sha256':sha(C9),
                         'Stage9A_sha256':sha(A9),'Stage9B_sha256':sha(B9),'training_report_status':r['status']},
        'case':{'scenario_id':SELECTED_SCENARIO_ID,'source_split':'validation','start_s':START_S,'update_s':DT_S,
                'prediction_horizon_s':HORIZON_S,'completed_updates':len(steps),'planned_updates':N_UPDATES,
                'fission_forcing_held_at_initial_value':fp,
                'synthetic_demand_reference_fixed_before_control_W':demand_reference_W},
        'control':{'name':'generator_load_command_W','screen_W':list(COMMAND_SCREEN_W),
                   'screen_class':'Stage6 design-domain screening ONLY; not certified actuator limit',
                   'ratios_relative_to_initial':list(RATIOS),
                   'forecast_command_history':'single constant command held over full 5s prediction window',
                   'actual_policy':'reoptimized at 0.5s intervals, yielding potentially switched command histories',
                   'arbitrary_switched_control_history_validated':False,
                   'physical_actuator_validated':False,
                   'physical_command_rate_limits_available':False},
        'objective':{'weights':WEIGHTS,'speed_scale_rad_s':SPEED_SCALE,'power_scale_W':POWER_SCALE,
                     'command_fraction_scale':COMMAND_SCALE,
                     'label':'electrical power is the primary tracking objective; shaft speed is a secondary performance term; analyst-selected model-level weights, not validated control tuning or safety guarantee'},
        'performance_acceptance':{
            'accepted':False,
            'reason':'The current simulator alone cannot establish physical actuator or safety validity; any electrical-service degradation is additionally unacceptable for this exploratory comparison.',
            'absolute_peak_one_step_prediction_NRMSE':(max(x['one_step_prediction_NRMSE'] for x in steps) if steps else None),
            'no_candidate_specific_uncertainty_calibration':True,
        },
        'baseline_comparison':cmp,'trace':steps,'candidate_objective_landscapes':landscapes,
        'failure_records':stops,
        'uncertainty_and_safety':{
           'old_Stage8E_intervals_reused':False,'new_checkpoint_residual_intervals_calibrated':False,
           'authoritative_plant_safety_limits_established':False,'chance_constraint_guarantee':False,
           'structural_26kW_discrepancy':'retained separate; not propagated or absorbed',
           'test_split_used_for_checkpoint_gate':'YES; Stage9C held-out test was used for candidate promotion',
           'independent_final_controller_validation':'NOT YET PERFORMED',
           'no_plant_safety_certification':True},
        'limitations':[
            'Generator-load command is a model input with assumed first-order Pgen response, not independently validated generator electronics.',
            'Synthetic demand reference is frozen independent of controller action, but no separate physical electrical-load dynamics are represented.',
            'Held-command perturbations were trained only from t=0.5s; arbitrary switched control histories and rolling midtransient reconditioning are not validated.',
            'Validation scenario and checkpoint-promotion test responses are development evidence, not independent final test evidence.',
            'Training response extrema are OOD guards, not reactor/actuator safety limits.',
            'The old Stage8E bands apply to a different checkpoint and are not transferable.',
            'The 26kW unallocated reference boundary discrepancy remains unquantified state-wise.',
            'No source-supported fuel, shaft, generator, or reactor operating safety limits exist.',
            'An MPC score improvement does not establish actuator feasibility or safety-constrained control.'
        ],
        'next_gate':'Independent control-history validation, candidate-specific residual calibration, physical generator-side actuator/load interpretation, and source-supported safety constraints before any robust/safety MPC claims',
        'execution_time_s':time.perf_counter()-start,
        'checkpoints_modified':False,
    }
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('-'*76)
    print('NOMINAL MODEL-LEVEL MPC STATUS:',result)
    print('Finished updates:',len(steps),'/',N_UPDATES)
    print('Comparison:',cmp)
    print('Physical actuator: NOT ESTABLISHED; safety guarantees: NONE')
    print('Original Stage8E residual bands: NOT APPLIED')
    print('Report:',OUT.relative_to(ROOT))


if __name__=='__main__':
    main()
