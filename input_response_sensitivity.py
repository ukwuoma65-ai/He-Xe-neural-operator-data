#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 9C replacement: joint reactivity/generator-load control-authority assessment.

Uses frozen File 74 and six held-out Stage 7 scenarios. Tests a 3x3 factorial
of external-reactivity probes and generator-load-command scaling, retaining each
scenario's original disturbance profile. BDF and Radau are both used. This is
an open-loop model-level assessment, NOT actuator certification or safety MPC.

Run from project root:
    python Stage9C_Reactivity_Control_Authority_Assessment.txt

Overwrites only control_readiness/input_response_sensitivity_report.json.
"""
from __future__ import annotations
import hashlib, importlib.util, json, math, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
FILE74 = HERE / 'coupled_reactor_brayton_model.py'
STAGE7_SCRIPT = HERE / 'transient_dataset_generation.py'
DATA = HERE / 'transient_data' / 'simulation_dataset_256_scenarios'
PARAMS = DATA / 'scenario_parameters.csv'
TRAJ = DATA / 'simulated_transient_trajectories.csv'
STATUS = DATA / 'simulation_horizon_status.csv'
MANIFEST = DATA / 'simulation_dataset_manifest.json'
OUT = HERE / 'control_readiness' / 'input_response_sensitivity_report.json'
EXPECTED_FILE74_SHA256 = 'dc05253177bbdf15ec6d49d987806249d1e0166b9d4e7fdb6c232fdd77cc94f8'
START, HORIZON, DT = 0.5, 5.0, 0.05
RTOL, ATOL, MAX_STEP = 1e-7, 1e-9, 0.25
RHO_LEVELS = (-1.0e-4, 0.0, 1.0e-4)  # numerical probes only, not actuator limits
LOAD_SCALES = (0.98, 1.0, 1.02)      # numerical perturbations only, not actuator ratings
METHODS = ('BDF', 'Radau')
SCENARIOS = {
 'load_up': '89', 'load_down': 'S7P_SYN_0008',
 'fission_up': '51', 'fission_down': 'S7P_SYN_0073',
 'combined_same': '46', 'combined_opposite': 'S7P_SYN_0085',
}
OUTPUTS = {
 'reactor_power_state': 0, 'fuel_temperature_K': 7,
 'block_temperature_mean_K': None, 'core_outlet_temperature_K': 11,
 'shaft_speed_rad_s': 12, 'radiator_temperature_K': 16,
 'generator_electrical_power_W': 17,
}

def sha(path):
    from repository_provenance import historical_artifact_sha256
    return historical_artifact_sha256(path)

def load_stage7():
 spec=importlib.util.spec_from_file_location('stage9c_stage7_joint_authority',STAGE7_SCRIPT)
 if spec is None or spec.loader is None: raise ImportError('Cannot load Stage 7 interface')
 mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
 return mod

def as_scenario(row):
 d=row.to_dict()
 for k,v in list(d.items()):
  if k not in ('sample_id','scenario_origin','forcing_profile','split'):
   try: d[k]=float(v)
   except (TypeError,ValueError): pass
 d['sample_id']=str(d['sample_id']); return d

def forcing(stage7, scenario, t):
 return stage7.forcing(scenario,float(t)+1e-10)

def integrate(stage7, plant, scenario, y0, rho, load_scale, method):
 end=START+HORIZON
 base=np.arange(START,end+DT*0.5,DT)
 if abs(base[-1]-end)>1e-8: base=np.append(base,end)
 bounds=[START,end]
 for k in ('perturbation_onset_s','perturbation_recovery_s'):
  v=float(scenario[k])
  if START<v<end: bounds.append(v)
 bounds=sorted(set(bounds)); grid=np.unique(np.round(np.r_[base,bounds],10))
 ts=[START]; ys=[np.asarray(y0,float).copy()]; y=np.asarray(y0,float).copy(); nfev=njev=nlu=0
 for a,b in zip(bounds[:-1],bounds[1:]):
  fm,gl=forcing(stage7,scenario,0.5*(a+b)); gl=float(gl)*load_scale
  te=grid[(grid>a+1e-10)&(grid<b-1e-10)]; te=np.asarray(sorted(set(np.r_[te,b])),float)
  def rhs(t,state):
   return plant.derivatives(float(t),state,external_reactivity=float(rho),
      fission_power_multiplier=float(fm),generator_load_W=float(gl))[0]
  sol=solve_ivp(rhs,(a,b),y,method=method,t_eval=te,rtol=RTOL,atol=ATOL,max_step=MAX_STEP)
  if not sol.success or sol.y.shape[1]!=len(te): raise RuntimeError(f'{method}: {sol.message}')
  nfev+=sol.nfev; njev+=getattr(sol,'njev',0) or 0; nlu+=getattr(sol,'nlu',0) or 0
  ts.extend(sol.t.tolist()); ys.extend(sol.y.T.copy()); y=sol.y[:,-1].copy()
 ts=np.asarray(ts); ys=np.asarray(ys); order=np.argsort(ts); ts=ts[order]; ys=ys[order]
 tu,ix=np.unique(np.round(ts,10),return_index=True); ts=tu; ys=ys[ix]
 if abs(ts[0]-START)>1e-8 or abs(ts[-1]-end)>1e-8: raise RuntimeError('Incorrect integration interval')
 # Domain checks at each 0.5 s and final time.
 checks=np.unique(np.r_[np.arange(START,end+0.25,0.5),end]); failures=[]; margins=[]; residual=0.0
 for t in checks:
  i=int(np.argmin(abs(ts-t))); state=ys[i]
  if abs(ts[i]-t)>1e-6: failures.append(f'missing diagnostic state at {t}'); continue
  if not np.all(np.isfinite(state)) or state[0]<=0 or np.min(state[1:7])<0 or np.min(state[7:12])<=0 or state[12]<=0 or state[17]<0:
   failures.append(f'invalid state at {t}'); continue
  if not (500<=state[7]<=2500) or not (500<=np.mean(state[8:11])<=1900): failures.append(f'thermal feedback domain at {t}')
  fm,gl=forcing(stage7,scenario,t); gl=float(gl)*load_scale
  try: der,diag=plant.derivatives(float(t),state,external_reactivity=float(rho),fission_power_multiplier=float(fm),generator_load_W=gl)
  except Exception as e: failures.append(f'derivative diagnostic at {t}: {e}'); continue
  if not np.all(np.isfinite(der)): failures.append(f'nonfinite derivative at {t}')
  for flag in ('algebraic_cycle_iteration_converged','compressor_map_in_domain','turbine_map_in_domain'):
   if not bool(diag.get(flag,False)): failures.append(f'{flag} false at {t}')
  for name,(lo,hi) in stage7.MAP_BOUNDS.items():
   v=float(diag.get(name,float('nan')))
   if not math.isfinite(v) or not lo<v<=hi: failures.append(f'{name} outside map at {t}')
   else: margins.append(min((v-lo)/(hi-lo),(hi-v)/(hi-lo)))
  rv=diag.get('whole_plant_energy_residual_W')
  if rv is not None and math.isfinite(float(rv)): residual=max(residual,abs(float(rv)))
 unique=list(dict.fromkeys(failures))
 series={k:(np.mean(ys[:,8:11],axis=1) if i is None else ys[:,i]) for k,i in OUTPUTS.items()}
 fm=np.asarray([forcing(stage7,scenario,t)[0] for t in ts])
 series['fission_power_W']=ys[:,0]*float(stage7.FISSION_REFERENCE_W)*fm
 return {'times':ts-START,'series':series,'nfev':int(nfev),'njev':int(njev),'nlu':int(nlu),
  'domain_pass':not unique,'domain_failures':unique[:20],
  'minimum_normalized_map_margin':float(min(margins)) if margins else None,
  'max_abs_energy_residual_W':float(residual)}

def metric(y,base,t):
 d=np.asarray(y)-np.asarray(base); j=int(np.argmax(abs(d)))
 return {'final_delta':float(d[-1]),'peak_abs_delta':float(abs(d[j])),
  'time_of_peak_s':float(t[j]),'peak_percent_of_baseline':float(100*abs(d[j])/max(abs(base[j]),1e-12))}

def main():
 required=[FILE74,STAGE7_SCRIPT,PARAMS,TRAJ,STATUS,MANIFEST]
 miss=[str(p) for p in required if not p.is_file()]
 if miss: raise FileNotFoundError('Missing frozen assets: '+', '.join(miss))
 fh=sha(FILE74)
 if fh!=EXPECTED_FILE74_SHA256: raise RuntimeError(f'File 74 hash mismatch: {fh}')
 manifest=json.loads(MANIFEST.read_text())
 if manifest.get('file74_sha256')!=fh or int(manifest.get('scenario_count',-1))!=256: raise RuntimeError('Stage 7 manifest/File 74 mismatch')
 s7=load_stage7(); pm=s7.load_model()
 p=pd.read_csv(PARAMS,dtype={'sample_id':str}); tr=pd.read_csv(TRAJ,dtype={'sample_id':str}); hs=pd.read_csv(STATUS,dtype={'sample_id':str})
 if len(p)!=256: raise RuntimeError(f'Expected 256 Stage 7 scenarios, found {len(p)}')
 byid={str(r.sample_id):as_scenario(r) for _,r in p.iterrows()}
 selected=[]
 for profile,sid in SCENARIOS.items():
  sc=byid[sid]
  if sc.get('forcing_profile')!=profile or sc.get('split')!='test': raise RuntimeError(f'Scenario/split mismatch: {sid}')
  st=hs[(hs.sample_id.astype(str)==sid)&np.isclose(pd.to_numeric(hs.horizon_s),HORIZON)]
  if len(st)!=1 or str(st.iloc[0].admitted).lower() not in ('true','1','yes'): raise RuntimeError(f'{sid} not admitted at 5 s')
  row=tr[(tr.sample_id.astype(str)==sid)&np.isclose(pd.to_numeric(tr.t_s),START)]
  if len(row)!=1: raise RuntimeError(f'Missing unique t=0.5 state for {sid}')
  y0=row.iloc[0][list(s7.STATE_NAMES)].to_numpy(float)
  if y0.shape!=(18,) or not np.all(np.isfinite(y0)): raise RuntimeError(f'Invalid initial state {sid}')
  selected.append((sc,y0))
 OUT.parent.mkdir(parents=True,exist_ok=True)
 expected=len(selected)*len(RHO_LEVELS)*len(LOAD_SCALES)*len(METHODS); done=0; runs={}; records=[]; t0=time.time()
 print('='*78); print('STAGE 9C: JOINT ELECTRICAL-POWER CONTROL-AUTHORITY ASSESSMENT'); print('='*78)
 print('Scenarios:',len(selected),' | factorial cases:',len(RHO_LEVELS)*len(LOAD_SCALES),' | solvers:',METHODS,' | integrations:',expected)
 print('Reactivity probes:',RHO_LEVELS,' | generator-load scaling:',LOAD_SCALES)
 print('These are numerical probes, not physical actuator bounds or ratings.'); print('-'*78,flush=True)
 for sc,y0 in selected:
  sid=sc['sample_id']; plant=s7.make_plant(pm,sc); runs[sid]={}
  for rho in RHO_LEVELS:
   for scale in LOAD_SCALES:
    key=f'rho={rho:+.1e}|load_scale={scale:.3f}'; runs[sid][key]={}
    for method in METHODS:
     done+=1; st=time.time()
     try:
      r=integrate(s7,plant,sc,y0,rho,scale,method); r['success']=True
      r['elapsed_s']=time.time()-st; runs[sid][key][method]=r
      print(f'[{done:03d}/{expected}] {sid:>14s} rho={rho:+.1e} loadx={scale:.3f} {method:<5s} PASS nfev={r["nfev"]} {r["elapsed_s"]:.1f}s',flush=True)
     except Exception as e:
      runs[sid][key][method]={'success':False,'error':f'{type(e).__name__}: {e}'}
      print(f'[{done:03d}/{expected}] {sid:>14s} rho={rho:+.1e} loadx={scale:.3f} {method:<5s} FAIL {type(e).__name__}: {e}',flush=True)
  records.append({'sample_id':sid,'forcing_profile':sc['forcing_profile'],'scenario_origin':sc['scenario_origin'],'split':sc['split']})
 # Analyze BDF trajectories relative to each scenario's unperturbed baseline.
 detail=[]; success=domain=True; count=0; response_bundles={k:[] for k in OUTPUTS}
 for rec in records:
  sid=rec['sample_id']; basekey='rho=+0.0e+00|load_scale=1.000'; base=runs[sid][basekey].get('BDF',{})
  item={**rec,'baseline_available':bool(base.get('success')),'factorial_responses':{},'solver_comparison':{}}
  if not base.get('success'): success=False; domain=False; detail.append(item); continue
  for rho in RHO_LEVELS:
   for scale in LOAD_SCALES:
    key=f'rho={rho:+.1e}|load_scale={scale:.3f}'; b=runs[sid][key].get('BDF',{}); q=runs[sid][key].get('Radau',{})
    if not b.get('success') or not q.get('success'): success=False; domain=False; continue
    count+=2; domain=domain and b['domain_pass'] and q['domain_pass']
    item['factorial_responses'][key]={}
    for name in OUTPUTS:
     item['factorial_responses'][key][name]=metric(b['series'][name],base['series'][name],b['times'])
     if name in response_bundles: response_bundles[name].append(item['factorial_responses'][key][name]['peak_abs_delta'])
    # BDF/Radau maximum normalized trajectory discrepancy for key outputs
    item['solver_comparison'][key]={}
    for name in ('generator_electrical_power_W','shaft_speed_rad_s','fuel_temperature_K','core_outlet_temperature_K'):
     d=np.asarray(b['series'][name])-np.asarray(q['series'][name]); den=np.maximum(np.maximum(abs(b['series'][name]),abs(q['series'][name])),1e-12)
     item['solver_comparison'][key][name]={'max_abs_difference':float(max(abs(d))),'max_relative_difference_percent':float(100*max(abs(d)/den))}
  detail.append(item)
 # Factorial contrasts on BDF: electrical output effect of generator command, reactivity, and interaction.
 contrasts={}
 for output in OUTPUTS:
  rows=[]
  for rec in detail:
   sid=rec['sample_id']; f=rec.get('factorial_responses',{})
   if not f: continue
   def peak(rho,scale): return f[f'rho={rho:+.1e}|load_scale={scale:.3f}'][output]['peak_abs_delta']
   # Finite-difference main effects at zero on the opposite input's baseline.
   rows.append({'sample_id':sid,
    'reactivity_minus_peak_delta':peak(-1e-4,1.0),'reactivity_plus_peak_delta':peak(1e-4,1.0),
    'generator_load_minus2pct_peak_delta':peak(0.0,0.98),'generator_load_plus2pct_peak_delta':peak(0.0,1.02),
    'combined_minus_minus_peak_delta':peak(-1e-4,0.98),'combined_plus_plus_peak_delta':peak(1e-4,1.02),
    'combined_opposed_minus_plus_peak_delta':peak(-1e-4,1.02),'combined_opposed_plus_minus_peak_delta':peak(1e-4,0.98)})
  contrasts[output]=rows
 report={
  'stage':'9C_joint_electrical_power_control_authority_assessment',
  'created_utc':datetime.now(timezone.utc).isoformat(),
  'status':'COMPLETE_NUMERICALLY_AND_DOMAIN_VALID' if success and domain else ('INTEGRATION_FAILURE' if not success else 'MODEL_DOMAIN_FAILURE'),
  'objective_hierarchy':{'primary':'generator_electrical_power_W','secondary_constrained':['shaft_speed_rad_s','reactor_power_state','fuel_temperature_K','block_temperature_mean_K','core_outlet_temperature_K','radiator_temperature_K']},
  'scientific_scope':'Open-loop factorial sensitivity of generator electrical power and coupled reactor/thermal/shaft states to external reactivity and generator-load-command perturbations in frozen File 74, under six held-out Stage 7 disturbance scenarios.',
  'frozen_assets':{'File74_sha256':fh,'File74_modified':False,'Stage7_data_modified':False,'Stage8_data_or_checkpoints_modified':False,'Stage9A_or_Stage9B_modified':False,'surrogate_retrained':False},
  'design':{'scenario_count':len(selected),'scenarios':records,'start_time_s':START,'horizon_s':HORIZON,'reactivity_probes_delta_k_over_k':list(RHO_LEVELS),'generator_load_command_scale':list(LOAD_SCALES),'factorial_design':'3x3 full factorial, including reactivity-only, generator-load-only and combined in-phase/opposed perturbations','solvers':list(METHODS),'rtol':RTOL,'atol':ATOL,'max_step_s':MAX_STEP,'output_interval_s':DT,'interpretation_of_probes':'Analyst-selected numerical perturbations only. Reactivity values are not rod-worth or actuator limits; generator-load scaling is not a generator/converter rating or qualified actuator range.'},
  'aggregate':{'expected_integrations':expected,'successful_integrations':sum(1 for sid in runs for key in runs[sid] for m in METHODS if runs[sid][key].get(m,{}).get('success')),'failed_integrations':sum(1 for sid in runs for key in runs[sid] for m in METHODS if not runs[sid][key].get(m,{}).get('success')),'all_integrations_successful':success,'all_model_domain_checks_passed':domain,'elapsed_wall_time_s':time.time()-t0},
  'factorial_contrasts':contrasts,
  'decision':{'electrical_power_control_authority':'Evaluate from measured generator-power response to generator-load command; this model-level direct pathway does not certify physical actuator implementation.','reactivity_role':'Potential slower reactor-side coordination input; assess its influence on electrical output and thermal constraints separately from direct generator-load effects.','combined_control':'Factorial contrasts quantify whether combined inputs are additive, reinforcing or opposing within the tested model and horizon.','physical_actuator_dynamics_and_limits':'NOT ESTABLISHED','authoritative_plant_safety_limits':'NOT ESTABLISHED','surrogate_candidate_uncertainty_for_this_control_domain':'NOT CALIBRATED','MPC_authorization':'NOT ESTABLISHED BY THIS OPEN-LOOP ASSESSMENT','26_kW_thermal_reference_difference':'Unresolved and kept separate from these input-response results.'},
  'scenario_results':detail}
 OUT.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
 print('-'*78); print('ASSESSMENT COMPLETE' if success and domain else 'ASSESSMENT INCOMPLETE')
 print('Successful integrations:',report['aggregate']['successful_integrations'],'/',expected)
 print('All integrations successful:',success,' | all model-domain checks passed:',domain)
 print('Report:',OUT.relative_to(HERE)); print('='*78)

if __name__=='__main__': main()
