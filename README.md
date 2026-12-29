# Research data and computational code

**Article:** Uncertainty-Aware Neural Operator Surrogates for He–Xe Space Nuclear Power Systems: Transient Prediction and Control-Readiness Assessment

**Authors:** Chibueze D. Ukwuoma, Chiagoziem C. Ukwuoma, Chinedu I. Otuka, Daniel S. Olughu, and Dongsheng Cai

**Affiliation:** Chengdu University of Technology, Chengdu, Sichuan, China

## Description

This repository accompanies the article and contains the numerical simulation dataset, computational methods, trained surrogate models, and archived evidence supporting the reported comparisons. The data describe a reduced-order helium–xenon reactor coupled to a recuperated closed Brayton cycle. They are simulation data rather than measurements from an operating reactor. The control-oriented results characterize local command-response fidelity, prediction uncertainty and its limitations under repeated reinitialization. They do not establish physical actuator performance, closed-loop control readiness or nuclear safety certification.

## Files and correspondence with the article

File and directory names describe their scientific purpose. Executable source references have been updated to match. Historical identifiers inside immutable result reports, metadata, source comments and schema keys are retained where needed for traceability; the provenance mapping relates them to the descriptive repository names.

| Article location | Supporting files |
|---|---|
| Sections 2, 5.1; Fig. 4 | `hexe_properties.py`; coupled-model and component modules; `reference_model_verification/thermophysical_property_verification/qiu_density_comparison.csv`; `qiu_error_by_condition.csv`; nominal state and energy-balance audit records |
| Section 3.1; Table 3 | `transient_dataset_generation.py`; all five files under `transient_data/simulation_dataset_256_scenarios/`; upstream operating-domain evidence under `parameter_uncertainty/`, `operating_envelope/` and `extended_transient_assessment/` |
| Section 3.2 | `surrogate_dataset_preparation.py`; `surrogate_data/normalized_surrogate_dataset.npz`; `surrogate_data/surrogate_dataset_manifest.json` |
| Section 5.1; Fig. 5 | `temporal_resolution_convergence.py`; `solver_tolerance_verification.py`; `temporal_convergence/`; `solver_tolerance_verification/` |
| Section 5.1; Fig. 6 | `input_response_sensitivity.py`; `control_readiness/input_response_sensitivity_report.json` |
| Section 5.2; Table 5 | `surrogate_model_training_comparison.py`; four model files and comparison report under `surrogate_data/model_comparison/` |
| Section 5.3; Fig. 7 | `surrogate_generalization_assessment.py`; `surrogate_data/generalization_assessment/` |
| Section 5.4; Fig. 8 | `trajectory_prediction_uncertainty.py`; `surrogate_data/trajectory_prediction_uncertainty/trajectory_uncertainty_report.json` |
| Sections 4, 5.5; Table 6 | `control_problem_formulation.py`; `control_uncertainty_formulation.py`; accepted checkpoint `control_readiness/control_oriented_conditional_fno.pt`; its training and matched-response report `control_surrogate_training_report.json`; training source in `control_surrogate_training_version/` |
| Sections 5.4, 5.6; Figs. 9–12; Tables 7–8 | `rolling_window_uncertainty_validation.py`; `control_readiness/rolling_window_uncertainty_report.json`; `control_readiness/rolling_window_prediction_metrics.csv` |
| Section 5.5, later retraining attempt | `shifted_state_command_history_retraining.py`; `control_readiness/shifted_state_command_history_retraining_report.json` |
| Section 5.6, exploratory policy trial | `exploratory_receding_horizon_trial.py`; `control_readiness/exploratory_receding_horizon_trial_report.json` |

The principal archived data are:

* **Production dataset:** 256 simulated scenarios, allocated by scenario into 178 training, 36 validation and 42 test cases. The CSV files contain the physical-unit trajectories, scenario parameters and integration status. The NPZ contains the padded input, output and diagnostic arrays, valid-row mask, sample identifiers, split, time coordinates and normalization statistics. The corresponding manifest lists the 52 input features, 19 target quantities, units or state identifiers, and normalization conventions.
* **Four trajectory surrogates:** archived PyTorch checkpoints and numerical comparison report. The conditional FNO used for the original trajectory benchmark is distinct from the control-oriented checkpoint.
* **Control-oriented checkpoint:** accepted after 174 training epochs (selected epoch 139). Its report includes matched-response diagnostics. Acceptance here refers to the local matched-response screen only.
* **Rolling-window data:** 18,620 records for baseline rolling forecasts and alternating/blockwise command-history stress tests. Columns include sample ID, command policy, window start, forecast lead, state identifier, reference and predicted values, absolute and relative errors, response increments and direction indicators. The paired calibration/evaluation results and conditioning-distribution diagnostics are recorded in the JSON report. The 41 evaluable held-out scenarios were divided into 20 calibration and 21 evaluation scenarios.
* **Subsequent retraining:** the 300-epoch shifted-state/control-history attempt is represented by the saved training and screening report. No replacement candidate checkpoint was produced. The exploratory receding-horizon policy report records a rejected numerical trial, not a successful controller.

## Software and use

Python 3.11 is recommended. Required third-party packages are listed in `requirements.txt`. The principal training records indicate CUDA use for the control-oriented model; the rolling-window validation was performed on CPU. Exact original package version pins were not recorded in the supplied computational records, so the dependency file is not an exact environment lock. Results of new training may vary with software and hardware.

Extract the archive and change to the directory containing this README. Create a fresh environment:

```text
python -m venv .venv
```

Activate it according to the operating system and install the requirements:

```text
python -m pip install -r requirements.txt
```

### Verify the archived findings

```text
python verify_results.py
```

This read-only check recomputes the archived density comparison using the original property module, checks the dataset dimensions and scenario allocation, displays the recorded model comparison and recomputes selected rolling-window and changed-command response statistics from the original row-level CSV. It verifies the five historical file identities recorded for rolling-window validation using the archived source versions and their mapped repository checksums. This check does not run a new neural-network training session or a new coupled-system integration.

The observed verification values include density MAPE of 1.372%, original conditional-FNO normalized test MSE of 0.02676, and baseline rolling-window generator-power response-increment errors of 852.8% and 658.0% at 0.5 and 5 s, respectively.

### Computational workflow

The supplied archived outputs can be examined directly without rerunning the numerical workflow. Computational scripts may overwrite output paths; execute any rerun only in a disposable copy of the extracted repository, preserving the archived original.

The generator, preparation and evaluation scripts retain the original scientific computations with descriptive filenames and updated path references. For full computational reconstruction, use the production scenario data and recorded settings. The preprocessing script is `surrogate_dataset_preparation.py`; the four-model training script is `surrogate_model_training_comparison.py`, followed by `surrogate_generalization_assessment.py` and `trajectory_prediction_uncertainty.py`. The two numerical consistency scripts implement the recorded convergence checks. Upstream operating-domain records include the frozen inputs used by the generator. The full historical property-audit suite and every intermediate operating-envelope script are not part of this focused repository.

Two versions of the state-conditioned surrogate source are intentionally retained. The root file `control_surrogate_architecture.py` is the path-normalized version of the architecture dependency recorded in the rolling-window report. The byte-exact original is included in the provenance archive and its historical SHA-256 matches that report. The later training source supplied with the accepted training report is stored under `control_surrogate_training_version/` to avoid overriding this dependency. Its repository-root resolution has been updated so it can be executed from that location in a disposable copy. Do not substitute a newly trained model for the archived accepted checkpoint without identifying it as a new run.

The rolling-window script is `rolling_window_uncertainty_validation.py`. Its archived report and metrics correspond to the accepted checkpoint included here, not to an unpromoted later shifted-state candidate. The separate candidate-validation script that targets a nonexistent replacement checkpoint is not included. The subsequent 300-epoch training script is retained to document the rejected screening attempt. No checkpoint is implied for that attempt.

PyTorch model files are original computational artifacts; only load them from a trusted copy of this repository.

## Scope and provenance

The numerical comparison against published measurements uses data from Qiu et al. (2026), *Density Measurements for High-Temperature Helium–Xenon Mixtures*, Journal of Chemical & Engineering Data 71(6), 2637–2644, DOI: 10.1021/acs.jced.6c00134. The included CSV is the study's comparison output, with calculated and published density values separately identified. Source-measurement attribution and the original publications' applicable reuse terms remain in force. The unrelated full EMD supplementary dataset and the historical audit script embedding it are excluded; the read-only density check uses the original property implementation and comparison CSV. Other retained historical audit summaries may reference additional files not included in this focused deposit.

Section 5.5 also describes an earlier 268-epoch shifted-state retraining attempt. The original standalone run report for that attempt is not included in the available records. Its numerical summary is therefore reported in the article only; the later 300-epoch report and the recovered rolling-window report must not be treated as evidence for that earlier attempt. The primary rolling-window results are independently checkable using their archived metrics and hash-matched checkpoint.

Raw intermediate calculation caches, superseded scripts and reports, compiled Python caches, older figure exports, third-party publication copies and the manuscript itself are not included. All archived numerical data, model checkpoints, and result reports are byte-for-byte unchanged; only their filenames and locations have been normalized. The Python source changes are limited to file/module references, repository-root resolution and historical checksum resolution. The source originals are retained in `provenance/original_computational_sources.zip` under descriptive names. The accompanying `provenance/file_name_and_checksum_mapping.csv` records both historical and current paths and SHA-256 digests. Archived reports retain historical identifiers and local path strings for provenance; these are not required to access the data in the repository. The helper `repository_provenance.py` returns a historical source digest only when the current content matches its recorded normalized digest and the preserved original bytes match the historical digest. For an altered source, its actual digest is returned. The data/report digests are not rewritten. The read-only evidence checks and import of the coupled reference model were repeated after path normalization. The full training and integration workflow was not rerun, and PyTorch-dependent imports were not tested in the verification environment because PyTorch was not installed there.

The SHA-256 inventory in `SHA256SUMS.txt` records the actual current bytes of all included files other than the inventory itself. Run `python -c "from repository_provenance import verify_mapping; verify_mapping()"` to check every mapped data file and both source versions. The repository does not confer ownership or reuse permissions over third-party reference data. Public release and the repository's reuse license should be consistent with institutional approvals and applicable source terms.
