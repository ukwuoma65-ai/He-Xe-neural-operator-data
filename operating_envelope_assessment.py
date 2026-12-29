#!/usr/bin/env python3
"""Paper 2: consolidated Stage 6 operating-envelope / failure classification.

Requires beside this script:
  coupled_reactor_brayton_model.py (the USER-VERIFIED domain-corrected copy)
  parameter_uncertainty/initial_parameter_ensemble.csv (corrected Stage 6B)
  extended_transient_assessment/extended_transient_results.csv (latest Stage 6D)

Output: operating_envelope/{operating_envelope_summary.json,
                              operating_envelope_failed_cases.csv,
                              operating_envelope_record.txt}

NO plant-file modification, no fitting, no clipping, no invented safety limits.
The map bounds are comparison-polynomial SUPPORT, not certified equipment limits.
Past successful cases are NOT re-integrated. Only failed cases are re-run to
capture the first thrown exception and the last successful dynamic state.
"""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
PLANT = HERE / 'coupled_reactor_brayton_model.py'
INITIAL = HERE / 'parameter_uncertainty' / 'initial_parameter_ensemble.csv'
TRANS = HERE / 'extended_transient_assessment' / 'extended_transient_results.csv'
OUT = HERE / 'operating_envelope'
OUT.mkdir(exist_ok=True)
N_DESIGN = 16
HORIZON_S = 10.0
COMPARISON_COORDINATE_LIMITS = {
    'compressor': {'x_low_open': 0.0, 'x_high': 0.08,
                   'y_low_open': 0.0, 'y_high': 0.45},
    'turbine': {'x_low_open': 0.0, 'x_high': 0.045,
                'y_low_open': 0.0, 'y_high': 0.30},
}
REACTOR_KEYS = {'G_fuel_coolant_W_K', 'G_fuel_block_W_K',
                'G_block_radial_W_K', 'G_block_coolant_W_K_each'}
PLANT_KEYS = {'mass_flow_kg_s', 'compressor_inlet_pressure_MPa',
              'shaft_speed_reference_rad_s', 'compressor_map_flow_scale',
              'turbine_map_flow_scale', 'compressor_isentropic_efficiency',
              'turbine_isentropic_efficiency', 'recuperator_UA_W_K',
              'recuperator_mass_kg', 'recuperator_cp_J_kgK',
              'radiator_mass_kg', 'radiator_cp_J_kgK',
              'radiator_area_m2', 'radiator_gas_UA_W_K',
              'radiator_emissivity', 'space_temperature_K',
              'shaft_inertia_kg_m2', 'generator_time_constant_s',
              'generator_efficiency', 'generator_load_W',
              'shaft_mechanical_loss_fraction'}


def csv_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f'Required existing project output missing: {path}')
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    if not columns:
        path.write_text('No failed cases\n', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def load_plant():
    if not PLANT.is_file():
        raise FileNotFoundError(f'Required corrected File 74 missing: {PLANT}')
    spec = importlib.util.spec_from_file_location('stage6_final_file74', PLANT)
    if spec is None or spec.loader is None:
        raise ImportError('Cannot import File 74')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def new_plant(mod, row):
    r = {k: float(row[k]) for k in REACTOR_KEYS}
    p = {k: float(row[k]) for k in PLANT_KEYS}
    thermal = float(row['thermal_network_model_form_factor'])
    scaling = float(row['component_map_model_form_factor'])
    r = {k: v*thermal for k, v in r.items()}
    p['compressor_map_flow_scale'] *= scaling
    p['turbine_map_flow_scale'] *= scaling
    return mod.CoupledDynamicPlantModel(reactor_parameters=r,
                                         plant_parameters=p)


def map_margin(d):
    vals = {}
    for machine in ('compressor', 'turbine'):
        x = float(d[f'{machine}_map_x'])
        y = float(d[f'{machine}_map_y'])
        bounds = COMPARISON_COORDINATE_LIMITS[machine]
        vals[machine+'_x'] = x
        vals[machine+'_y'] = y
        vals[machine+'_x_upper_fraction'] = x / bounds['x_high']
        vals[machine+'_y_upper_fraction'] = y / bounds['y_high']
        vals[machine+'_x_upper_margin'] = bounds['x_high'] - x
        vals[machine+'_y_upper_margin'] = bounds['y_high'] - y
    vals['mass_flow_kg_s'] = float(d['cycle_mass_flow_kg_s'])
    vals['shaft_speed_rad_s'] = float(d['shaft_speed_rad_s'])
    vals['comp_map_flag'] = bool(d['compressor_map_in_domain'])
    vals['turb_map_flag'] = bool(d['turbine_map_in_domain'])
    vals['cycle_iteration_flag'] = bool(d['algebraic_cycle_iteration_converged'])
    vals['whole_plant_energy_residual_W'] = float(d['whole_plant_energy_residual_W'])
    return vals


def reason_class(message, state=None):
    m = str(message).lower()
    if 'compressor speed or flow coordinate' in m:
        return 'compressor_coordinate_boundary'
    if 'no quasi-steady loop-flow root within both declared' in m or 'no admissible quasi-steady' in m:
        return 'no_map_bounded_pressure_root_unresolved_cause'
    if 'nonphysical pressure ratio' in m or 'nonphysical temperature ratio' in m:
        return 'nonphysical_component_polynomial_output'
    if 'positive' in m and ('shaft' in m or 'structure' in m):
        return 'nonpositive_state'
    if 'root' in m or 'bracket' in m:
        return 'thermodynamic_or_algebraic_root_failure'
    if 'required step size' in m or 'integration' in m:
        return 'numerical_integrator_failure'
    return 'unclassified_exception'


def diagnose_failure(mod, sample_row, prior_record, case_id):
    """Only re-run cases already failed in Stage6D; capture failure state.

    This is diagnostic integration with matching Stage6D solver options.
    An exception in RHS is *not* a proof of a physical stability boundary.
    """
    entry = {'case_id': case_id, 'stage6b_sample_id': sample_row['sample_id'],
             'prior_failure_class': prior_record.get('failure_class', ''),
             'prior_message': prior_record.get('message', ''),
             'recheck_status': 'NOT_STARTED'}
    plant = new_plant(mod, sample_row)
    y0 = plant.initial_state()
    y0[17] = 98000.0
    fission = float(sample_row['fission_power_multiplier'])
    last = {'time_s': None, 'y': None, 'd': None}
    failures = []
    def rhs(t, y):
        try:
            dy, d = plant.derivatives(t, y, fission_power_multiplier=fission)
            last.update(time_s=float(t), y=np.array(y).copy(), d=d)
            return dy
        except Exception as exc:
            failures.append({'time_s': float(t), 'y': np.array(y).copy(),
                             'exception': f'{type(exc).__name__}: {exc}'})
            raise
    try:
        sol = solve_ivp(rhs, (0.0, HORIZON_S), y0, method='BDF',
                        t_eval=np.linspace(0, HORIZON_S, 41),
                        rtol=1e-3, atol=1e-6, max_step=0.25)
        entry['recheck_status'] = 'COMPLETED' if sol.success else 'INTEGRATION_FAILED'
        entry['recheck_message'] = str(sol.message)
        entry['recheck_last_time_s'] = float(sol.t[-1]) if len(sol.t) else 0.0
    except Exception as exc:
        entry['recheck_status'] = 'EXCEPTION'
        entry['recheck_message'] = f'{type(exc).__name__}: {exc}'
    entry['failure_cause_class'] = ('not_reproduced_on_recheck' if entry['recheck_status'] == 'COMPLETED' else reason_class(entry['recheck_message']))
    entry['last_successful_rhs_time_s'] = last['time_s']
    if last['y'] is not None:
        entry['last_successful_shaft_rad_s'] = float(last['y'][12])
        entry['last_successful_core_outlet_K'] = float(last['y'][11])
        entry['last_successful_fuel_K'] = float(last['y'][7])
    if last['d'] is not None:
        for k, v in map_margin(last['d']).items():
            entry['last_'+k] = v
    if failures:
        hit = failures[0]
        entry['exception_time_s'] = hit['time_s']
        entry['exception_shaft_rad_s'] = float(hit['y'][12])
        entry['exception_core_outlet_K'] = float(hit['y'][11])
        entry['exception_text'] = hit['exception']
        entry['failure_cause_class'] = reason_class(hit['exception'])
        # At any failure from compressor x/y, the compressor speed coordinate
        # can be evaluated without solving pressure closure. We do not infer
        # the turbine x/y from a nonconverged pressure state.
        try:
            p = plant.parameters
            _, ycomp = mod._map_coordinates(1.0, 304.8,
                p['compressor_inlet_pressure_MPa']*1e6,
                float(hit['y'][12]), p['compressor_tip_radius_m'])
            entry['exception_compressor_speed_map_y_at_T1_304p8K'] = float(ycomp)
            entry['exception_compressor_speed_upper_limit'] = 0.45
            entry['exception_compressor_speed_above_bound'] = bool(ycomp > 0.45)
        except Exception as exc:
            entry['speed_coordinate_diagnostic_error'] = str(exc)
    return entry


def main():
    stage6b = csv_rows(INITIAL)
    stage6d = csv_rows(TRANS)
    if len(stage6b) != 128:
        raise RuntimeError('Expected corrected 128-sample Stage6B. Found '+str(len(stage6b)))
    valid = [r for r in stage6b if r.get('valid_initial','').lower() == 'true']
    if len(valid) != 128:
        raise RuntimeError('Corrected Stage6B must have 128 valid initial samples; '
                           f'found {len(valid)}. Run corrected Stage6B first.')
    if len(stage6d) != N_DESIGN:
        raise RuntimeError(f'Expected {N_DESIGN} rows in latest Stage6D CSV; found {len(stage6d)}')
    planned = [valid[i] for i in np.linspace(0, len(valid)-1, N_DESIGN, dtype=int)]
    for idx, (design, prior) in enumerate(zip(planned, stage6d), 1):
        if str(prior.get('stage6b_sample_id')) != str(design.get('sample_id')):
            raise RuntimeError(f'Stage6D dataset mismatch at case {idx}: '
                               'do not combine outputs generated from different Stage6B versions')
    mod = load_plant()
    from repository_provenance import historical_artifact_sha256
    file_hash = historical_artifact_sha256(PLANT)
    failures = [(i, row, prev) for i, (row, prev) in
                enumerate(zip(planned, stage6d), 1)
                if prev.get('valid','').lower() != 'true']
    diagnostics = []
    for index, row, previous in failures:
        print(f'Diagnosing previously failed 10-second case {index}/{N_DESIGN}', flush=True)
        diagnostics.append(diagnose_failure(mod, row, previous, index))
        print('  '+str(diagnostics[-1]['failure_cause_class'])+
              ' near t='+str(diagnostics[-1].get('exception_time_s','unresolved')),
              flush=True)
    write_csv(OUT/'operating_envelope_failed_cases.csv', diagnostics)
    prior_ok = [r for r in stage6d if r.get('valid','').lower() == 'true']
    limits = {}
    # Approved/design limits are not fabricated; report their existence only.
    path = HERE/'operating_limits.json'
    if path.exists():
        try:
            limits = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            limits = {'error':'unreadable limits file'}
    source_status = {
       'compressor_map': 'C-30 comparison map polynomial, not NuHeXSys-certified operating range',
       'turbine_map': 'C-30 comparison map polynomial, not NuHeXSys-certified operating range',
       '500K_heat_pipe_reference': 'Liu et al. (2025), water heat pipe only: NOT directly represented in 18-state File 74; do not apply to lumped radiator temperature',
       'shaft_6000rad_s': 'comparison speed, not an allowable overspeed threshold',
       'generator_98kWe': 'reference electric output, not protection threshold',
       'independent_caloric': 'cross-model enthalpy comparison only; experimental validation not established',
       'core_416vs390kW': '26kW unallocated source boundary; physical cause unresolved',
    }
    summary = {
      'study':'Paper2 Stage6 final operating-envelope characterization',
      'corrected_file74_sha256':file_hash,
      'stage6b_initial_total':len(stage6b),
      'stage6b_initial_valid':len(valid),
      'stage6d_10sec_total':len(stage6d),
      'stage6d_10sec_prior_valid':len(prior_ok),
      'stage6d_10sec_prior_failures':len(failures),
      'rechecked_failed_cases':len(diagnostics),
      'recheck_cause_counts':dict(Counter(r['failure_cause_class'] for r in diagnostics)),
      'map_coordinate_support_not_safety_limits':COMPARISON_COORDINATE_LIMITS,
      'sampled_parameter_ranges':{
          k:{'minimum':min(float(r[k]) for r in valid),
             'maximum':max(float(r[k]) for r in valid)}
          for k in sorted(REACTOR_KEYS|PLANT_KEYS) if all(k in r for r in valid)
      },
      'literature_and_limit_status':source_status,
      'user_limits_file_detected':path.exists(),
      'user_limits_approval_status':limits.get('approval_status'),
      'safety_limit_decision':'NOT APPROVED unless source-supported, architecture-compatible and reviewed',
      'thermophysical_evidence': {
        'Qiu_2026':'published density tables, composition-specific; not caloric experimental data',
        'Zhao_2026_EMD':'416 supplied numerical points, computational cross-model comparison; non-peer-reviewed preprint',
        'experimental_caloric_validation':'not established',
        'temperature_pressure_extrapolation':'not justified by EOS density comparisons alone',
      },
      'physical_validation':'NOT ESTABLISHED',
      'scientific_stage6_closeout':'CONDITIONAL SCREENING FREEZE ONLY',
      'notes':[
        '128 initial samples are all numerically evaluable after the bounded root-search fix.',
        'Published comparative map domain is a model-validity boundary, not a nuclear safety limit.',
        'Only 13/16 original Stage6D 10-second trajectories succeeded; follow-up rechecks record failure mechanisms.',
        'A failing BDF step is not necessarily a physical instability.',
        'A 10-second successful model trajectory is not evidence of a rated thermal equilibrium.',
        'Do not rerun EOS validation or repeat Stage6A-E; preserve outputs and archive scripts.',
      ],
    }
    (OUT/'operating_envelope_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report = [
       'STAGE 6 FINAL ENGINEERING EVIDENCE / OPERATING ENVELOPE',
       'Paper 2: uncertainty-aware safety-constrained MPC of compact nuclear power systems',
       '',
       f'File 74 sha256: {file_hash}',
       f'Initial ensemble: {len(valid)}/{len(stage6b)} valid',
       f'Original 10-second ensemble: {len(prior_ok)}/{len(stage6d)} valid',
       f'Previously failed cases diagnosed: {len(diagnostics)}',
       f'Recheck cause classes: {summary["recheck_cause_counts"]}',
       '',
       'COMPONENT-MAP COORDINATE SUPPORT (comparison polynomial only)',
       'Compressor: 0 < x <= 0.08; 0 < y <= 0.45',
       'Turbine:    0 < x <= 0.045; 0 < y <= 0.30',
       'These inequalities are software/model scope, not certified mechanical constraints.',
       'Do NOT widen these bounds, extrapolate the fitted polynomials or treat their',
       'numeric coordinates as transferable rated limits for NuHeXSys equipment.',
       '',
       'FAILED TRAJECTORY CLASSIFICATION',
    ]
    for r in diagnostics:
        report += [f'Case {r["case_id"]}, Stage6B sample {r["stage6b_sample_id"]}: '
                   f'{r["failure_cause_class"]}',
                   '  '+str(r.get('recheck_message','')),
                   '  Last valid RHS time: '+str(r.get('last_successful_rhs_time_s')),
                   '  First exception time: '+str(r.get('exception_time_s'))]
    report += [
       '', 'ENGINEERING SAFETY-CONSTRAINT POLICY',
       '1. Enforce thermodynamic positivity, conservation, and model-support bounds.',
       '2. Treat unsupported plant design limits as unknown, not as unconstrained or zero risk.',
       '3. Liu et al. 500 K applies to water heat-pipe operation, which File 74 does not resolve.',
       '4. Reactor fuel, coolant, turbine and shaft certified limits are not established.',
       '5. Reference 6000 rad/s / 98 kWe are NOT safety limits.',
       '6. For surrogate training, record map-support flags; exclude trajectories that',
       '   leave the source comparison-map support rather than extrapolating.',
       '7. Future MPC shall enforce both operational design constraints and surrogate-validity',
       '   constraints with separate labels. No calculated exceedance probability claimed.',
       '', 'STAGE FREEZE',
       'Stage 6 screening evidence can be frozen with explicit applicability limits.',
       'Physical model validation, independent experimental caloric validation and',
       'plant-specific nuclear safety certification are NOT established.',
       'Retain the rated-equilibrium FAIL and 26 kW source-boundary discrepancy.',
       'Stage 7 model training should use an equilibrium-qualified, map-supported',
       'reference region, or clearly label its trajectories as non-equilibrium stress tests.',
       '', 'FILE MANAGEMENT',
       'Keep File 74, hexe_properties.py and its model dependencies.',
       'Keep parameter_uncertainty_propagation.py only for future dataset regeneration.',
       'Archive Stage6C, Stage6D and Stage6E scripts together with their generated evidence.',
       'Keep parameter_uncertainty and extended_transient_assessment as frozen audit records.',
       'This script is a final consolidation tool, not a new authoritative plant model.',
    ]
    (OUT/'operating_envelope_record.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('='*70)
    print('STAGE 6 FINAL OPERATING-ENVELOPE CHARACTERIZATION')
    print('='*70)
    print(f'Corrected Stage6B initial valid   : {len(valid)}/128')
    print(f'Existing Stage6D 10-second valid : {len(prior_ok)}/16')
    print(f'Failed trajectories rechecked     : {len(diagnostics)}')
    print('Causes:',summary['recheck_cause_counts'])
    print('Certified safety limits          : NOT ESTABLISHED')
    print('Plant physical validation        : NOT ESTABLISHED')
    print('Stage6 decision                  : CONDITIONAL SCREENING FREEZE')
    print(f'Outputs                          : {OUT}')

if __name__ == '__main__':
    main()
