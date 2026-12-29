"""
coupled_reactor_brayton_model.py

Paper 2 local copy of the coupled transient reference model.

The legacy MasterCoupledReferenceModel is retained as a diagnostic baseline.
A separate energy-conserving reduced-order reference model is implemented
below with explicit effective conductance screening parameters. Neither model
is claimed as experimentally validated or control-ready. The full
kinetics-derived fission power enters the fuel equation.
The published 390 kW coolant-side reference is retained separately; the
26 kW difference is reported as an unresolved reference-point residual and
is never subtracted from fission power. Known limitations include simplified
lumped reactor heat transfer, fixed pressure and mass-flow conditions,
quasi-steady Brayton coupling, and legacy heat-transfer calibration.

Couples:
- six-group reactor point kinetics
- reconstructed NuHeXSys fuel/block reactivity feedback
- fuel thermal inertia
- block thermal inertia
- He-Xe core coolant energy balance
- compressor
- turbine
- recuperator
- quasi-steady Brayton thermal feedback to core inlet

This first executable master model is intended for coupled
transients around rated operation.

Startup/shutdown control envelopes are defined later in
Methodology Step 4.

No new arbitrary physical constants are introduced.
"""

import importlib.util
import sys
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

# Resolve component modules relative to this file, not the caller's
# current working directory. This makes the Paper 2 copy portable.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# ============================================================
# Module loader
# ============================================================

def load_module(name, filename):

    module_path = BASE_DIR / filename
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Required Paper 2 model dependency is missing: {module_path}"
        )

    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load model dependency: {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


compressor_module = load_module(
    "compressor_74",
    "compressor_model.py"
)

turbine_module = load_module(
    "turbine_74",
    "turbine_model.py"
)

recuperator_module = load_module(
    "recuperator_74",
    "recuperator_model.py"
)

kinetics_module = load_module(
    "kinetics_74",
    "reactor_point_kinetics.py"
)

solid_module = load_module(
    "solid_74",
    "core_solid_properties.py"
)

flow_module = load_module(
    "flow_74",
    "core_heat_transfer.py"
)


# ============================================================
# Classes
# ============================================================

CompressorInput = (
    compressor_module.CompressorInput
)

CompressorModel = (
    compressor_module.CompressorModel
)

TurbineInput = (
    turbine_module.TurbineInput
)

TurbineModel = (
    turbine_module.TurbineModel
)

RecuperatorInput = (
    recuperator_module.RecuperatorInput
)

RecuperatorModel = (
    recuperator_module.RecuperatorModel
)

ReferenceReactorKinetics = (
    kinetics_module.ReferenceReactorKinetics
)


# ============================================================
# Rated reference quantities
# ============================================================

FISSION_POWER_REF = (
    416.0e3
)  # W

CORE_HEAT_TO_GAS_REF = (
    390.0e3
)  # W

# The published fission source and coolant-side reference observation are
# retained as DISTINCT quantities. Their 26 kW difference is an unresolved
# reference-point energy residual, not a physical loss and NOT a correction
# to the fission source. It must never be subtracted from fission power.
MODEL_FORM_DISCREPANCY_REF = FISSION_POWER_REF - CORE_HEAT_TO_GAS_REF  # W
UNACCOUNTED_SOURCE_BOUNDARY_REF = MODEL_FORM_DISCREPANCY_REF
SOURCE_ENERGY_ACCOUNTING_VALIDATED = False


M_DOT = 3.31  # kg/s

CP_HEXE = 519.654  # J/(kg K)


# Published full-power average fuel temperature
T_FUEL_REF = 1056.0  # K


# ============================================================
# Brayton fixed rated-pressure state
# ============================================================

P_COMP_IN = 1.50e6
P_COMP_OUT = 2.79e6

P_TURB_IN = 2.74e6
P_TURB_OUT = 1.51e6

T_COMP_IN = 304.8


ETA_COMP = 0.700482
ETA_TURB = 0.949725

EPSILON_RECUP = 0.977845


# ============================================================
# Instantiate components
# ============================================================

compressor = CompressorModel()
turbine = TurbineModel()
recuperator = RecuperatorModel()


# ============================================================
# Core geometric quantities
# ============================================================

N_PINS = 288

ACTIVE_LENGTH = 0.608

R_FUEL = 0.009095
R_GAP_OUTER = 0.009315
R_CLAD_OUTER = 0.009825
R_COOLANT_OUTER = 0.011985

CORE_VOLUME = 0.1356

SAFETY_RADIUS = 0.0636


FUEL_VOLUME = (
    N_PINS
    * math.pi
    * R_FUEL**2
    * ACTIVE_LENGTH
)


GAP_VOLUME = (
    N_PINS
    * math.pi
    * (
        R_GAP_OUTER**2
        - R_FUEL**2
    )
    * ACTIVE_LENGTH
)


CLAD_VOLUME = (
    N_PINS
    * math.pi
    * (
        R_CLAD_OUTER**2
        - R_GAP_OUTER**2
    )
    * ACTIVE_LENGTH
)


COOLANT_VOLUME = (
    N_PINS
    * math.pi
    * (
        R_COOLANT_OUTER**2
        - R_CLAD_OUTER**2
    )
    * ACTIVE_LENGTH
)


SAFETY_VOLUME = (
    math.pi
    * SAFETY_RADIUS**2
    * ACTIVE_LENGTH
)


BLOCK_VOLUME = (
    CORE_VOLUME
    - FUEL_VOLUME
    - GAP_VOLUME
    - CLAD_VOLUME
    - COOLANT_VOLUME
    - SAFETY_VOLUME
)


if BLOCK_VOLUME <= 0.0:

    raise RuntimeError(
        "Derived block volume is nonphysical."
    )


FUEL_MASS = (
    FUEL_VOLUME
    * solid_module.RHO_UO2
)


BLOCK_MASS = (
    BLOCK_VOLUME
    * solid_module.RHO_MORE
)


INNER_HEAT_AREA = (
    N_PINS
    * 2.0
    * math.pi
    * R_CLAD_OUTER
    * ACTIVE_LENGTH
)


OUTER_HEAT_AREA = (
    N_PINS
    * 2.0
    * math.pi
    * R_COOLANT_OUTER
    * ACTIVE_LENGTH
)


# ============================================================
# Brayton algebraic coupling
# ============================================================

def brayton_from_core_outlet(
    T_core_out
):

    compressor_state = CompressorInput(
        T_in=T_COMP_IN,
        P_in=P_COMP_IN,
        P_out=P_COMP_OUT,
        m_dot=M_DOT
    )


    compressor_result = compressor.predict(
        state=compressor_state,
        isentropic_efficiency=ETA_COMP
    )


    turbine_state = TurbineInput(
        T_in=T_core_out,
        P_in=P_TURB_IN,
        P_out=P_TURB_OUT,
        m_dot=M_DOT
    )


    turbine_result = turbine.predict(
        state=turbine_state,
        isentropic_efficiency=ETA_TURB
    )


    recuperator_state = RecuperatorInput(
        T_cold_in=compressor_result.T_out_actual,
        T_hot_in=turbine_result.T_out_actual,
        m_dot_cold=M_DOT,
        m_dot_hot=M_DOT
    )


    recuperator_result = recuperator.predict(
        state=recuperator_state,
        effectiveness=EPSILON_RECUP
    )


    return {
        "core_inlet_temperature":
            recuperator_result.T_cold_out,

        "compressor":
            compressor_result,

        "turbine":
            turbine_result,

        "recuperator":
            recuperator_result
    }


# ============================================================
# Rated coupled thermal equilibrium
# ============================================================

def core_energy_residual(
    T_core_out
):

    cycle = brayton_from_core_outlet(
        T_core_out
    )


    T_core_in = (
        cycle[
            "core_inlet_temperature"
        ]
    )


    return (
        M_DOT
        * CP_HEXE
        * (
            T_core_out
            - T_core_in
        )
        - CORE_HEAT_TO_GAS_REF
    )


T_CORE_OUT_REF = brentq(
    core_energy_residual,
    900.0,
    1250.0
)


REFERENCE_CYCLE = (
    brayton_from_core_outlet(
        T_CORE_OUT_REF
    )
)


T_CORE_IN_REF = (
    REFERENCE_CYCLE[
        "core_inlet_temperature"
    ]
)


T_BULK_REF = (
    0.5
    * (
        T_CORE_IN_REF
        + T_CORE_OUT_REF
    )
)


# Block temperature is referenced to the steady coolant bulk
# state because no independent published block-average
# temperature is available.

T_BLOCK_REF = (
    T_BULK_REF
)


# ============================================================
# Heat-transfer calibration
#
# Correlation shape comes from NuHeXSys.
# One scalar forces exact rated heat balance.
# ============================================================

def raw_heat_transfer_coefficient(
    T_wall,
    T_bulk
):

    transport = (
        flow_module.HeXeTransportProperties()
    )


    mu = transport.viscosity(
        T_bulk
    )

    k = transport.thermal_conductivity(
        T_bulk
    )

    Pr = transport.prandtl(
        T_bulk
    )


    Re = flow_module.reynolds_number(
        flow_module.CHANNEL_MASS_FLOW,
        mu
    )


    Nu, h = (
        flow_module.heat_transfer_coefficient(
            Re=Re,
            Pr=Pr,
            thermal_conductivity=k,
            T_wall=T_wall,
            T_bulk=T_bulk
        )
    )


    return (
        h,
        Re,
        Pr,
        Nu
    )


H_REF, _, _, _ = (
    raw_heat_transfer_coefficient(
        T_FUEL_REF,
        T_BULK_REF
    )
)


UA_RAW_REF = (
    H_REF
    * INNER_HEAT_AREA
)


UA_REQUIRED_REF = (
    CORE_HEAT_TO_GAS_REF
    / (
        T_FUEL_REF
        - T_BULK_REF
    )
)


HEAT_TRANSFER_SCALE = (
    UA_REQUIRED_REF
    / UA_RAW_REF
)


# ============================================================
# Coolant inventory
# ============================================================

R_HEXE = 207.86

P_CORE_MEAN = (
    0.5
    * (
        2.78e6
        + 2.72e6
    )
)


RHO_COOLANT_REF = (
    P_CORE_MEAN
    / (
        R_HEXE
        * T_BULK_REF
    )
)


COOLANT_MASS_REF = (
    RHO_COOLANT_REF
    * COOLANT_VOLUME
)


COOLANT_HEAT_CAPACITY = (
    COOLANT_MASS_REF
    * CP_HEXE
)


# ============================================================
# Master model
# ============================================================

class MasterCoupledReferenceModel:

    def __init__(self):

        self.kinetics = (
            ReferenceReactorKinetics(
                T_fuel_reference=T_FUEL_REF,
                T_block_reference=T_BLOCK_REF
            )
        )


        self.external_reactivity = (
            lambda t: 0.0
        )


    def set_external_reactivity(
        self,
        function
    ):

        self.external_reactivity = (
            function
        )


    @staticmethod
    def core_cycle_from_bulk(
        T_bulk
    ):
        """
        Solve the algebraic Brayton/core relation:

        T_bulk = 0.5 * (T_core_in + T_core_out)
        """

        def residual(
            T_core_out
        ):

            cycle = (
                brayton_from_core_outlet(
                    T_core_out
                )
            )

            T_core_in = (
                cycle[
                    "core_inlet_temperature"
                ]
            )

            return (
                0.5
                * (
                    T_core_in
                    + T_core_out
                )
                - T_bulk
            )


        T_core_out = brentq(
            residual,
            max(
                T_bulk,
                600.0
            ),
            1500.0
        )


        cycle = (
            brayton_from_core_outlet(
                T_core_out
            )
        )


        return (
            T_core_out,
            cycle
        )


    def reference_state(self):

        P0 = 1.0

        C0 = (
            self.kinetics.steady_state_precursors(
                P0
            )
        )


        return np.concatenate(
            [
                np.array(
                    [P0]
                ),

                C0,

                np.array(
                    [
                        T_FUEL_REF,
                        T_BLOCK_REF,
                        T_BULK_REF
                    ]
                )
            ]
        )


    def derivatives(
        self,
        t,
        y
    ):

        P = y[0]

        C = y[1:7]

        T_fuel = y[7]

        T_block = y[8]

        T_bulk = y[9]


        # --------------------------------------------
        # Reactor kinetics
        # --------------------------------------------

        rho_external = (
            self.external_reactivity(
                t
            )
        )


        (
            dP_dt,
            dC_dt,
            rho_total,
            rho_fuel,
            rho_block
        ) = self.kinetics.derivatives(

            power_normalized=P,

            precursors=C,

            T_fuel=T_fuel,

            T_block=T_block,

            rho_external=rho_external
        )


        fission_power = (
            P
            * FISSION_POWER_REF
        )


        # Li et al.'s fission source enters the fuel energy equation in full.
        # The 26 kW reference-point difference is diagnostic metadata only:
        # it is NOT subtracted here and is NOT assigned to a physical pathway.
        # The model may therefore fail to reproduce the published nominal
        # equilibrium until the missing thermal pathway/model boundary is
        # independently resolved. That failure must remain visible.
        model_form_discrepancy = MODEL_FORM_DISCREPANCY_REF
        fuel_heat_source = fission_power


        # --------------------------------------------
        # Brayton/core algebraic coupling
        # --------------------------------------------

        (
            T_core_out,
            cycle
        ) = self.core_cycle_from_bulk(
            T_bulk
        )


        T_core_in = (
            cycle[
                "core_inlet_temperature"
            ]
        )


        # --------------------------------------------
        # Fuel -> coolant heat transfer
        # --------------------------------------------

        h_inner, _, _, _ = (
            raw_heat_transfer_coefficient(
                T_fuel,
                T_bulk
            )
        )


        UA_inner = (
            HEAT_TRANSFER_SCALE
            * h_inner
            * INNER_HEAT_AREA
        )


        Q_fuel_to_coolant = (
            UA_inner
            * (
                T_fuel
                - T_bulk
            )
        )


        # --------------------------------------------
        # Block -> coolant
        # --------------------------------------------

        h_outer, _, _, _ = (
            raw_heat_transfer_coefficient(
                T_block,
                T_bulk
            )
        )


        UA_outer = (
            h_outer
            * OUTER_HEAT_AREA
        )


        Q_block_to_coolant = (
            UA_outer
            * (
                T_block
                - T_bulk
            )
        )


        # --------------------------------------------
        # Thermal capacitances
        # --------------------------------------------

        C_fuel = (
            FUEL_MASS
            * solid_module.uo2_cp(
                T_fuel
            )
        )


        C_block = (
            BLOCK_MASS
            * solid_module.CP_MORE
        )


        # --------------------------------------------
        # Thermal derivatives
        # --------------------------------------------

        dT_fuel_dt = (

            fuel_heat_source
            - Q_fuel_to_coolant

        ) / C_fuel


        dT_block_dt = (

            -Q_block_to_coolant

        ) / C_block


        Q_flow_out = (

            M_DOT
            * CP_HEXE
            * (
                T_core_out
                - T_core_in
            )
        )


        dT_bulk_dt = (

            Q_fuel_to_coolant
            + Q_block_to_coolant
            - Q_flow_out

        ) / COOLANT_HEAT_CAPACITY


        return np.concatenate(
            [
                np.array(
                    [dP_dt]
                ),

                dC_dt,

                np.array(
                    [
                        dT_fuel_dt,
                        dT_block_dt,
                        dT_bulk_dt
                    ]
                )
            ]
        )


# ============================================================
# Radial core thermal-path feasibility AUDIT (not production dynamics)
#
# Li et al. (2025), Eqs. (3), (7), (9), and Fig. 6 show
# fuel -> gap -> cladding -> coolant, with a separate
# block -> coolant wall. The equations below are a reduced
# cylindrical *mean-fuel-temperature* approximation,
# not an exact reproduction of the spatial NuHeXSys PDE.
#
# No gap or cladding conductivity is manufactured. Their
# resistances are evaluated only when explicitly supplied.
# The legacy calibrated heat-transfer path is left intact
# so previous results remain reproducible.
# ============================================================

def radial_thermal_path_audit(k_gap=None, k_cladding=None,
                              h_multiplier=None):
    """Assess whether the rated lumped fuel-to-coolant path is feasible.

    Conductivities, when supplied, are in W/(m K). ``None`` means
    unavailable, not zero thermal resistance. A lower-bound resistance
    is calculated with gap/cladding resistances excluded, clearly
    designated as optimistic and not an actual circuit.

    Uniform heat-generation and constant fuel conductivity at rated
    mean fuel temperature are diagnostic assumptions. Spatial effects
    and varying k(T) are not inferred from this calculation.
    """
    for label, value in (("k_gap", k_gap), ("k_cladding", k_cladding)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{label} must be positive and finite")
    if h_multiplier is None:
        h_multiplier = HEAT_TRANSFER_SCALE
    if not math.isfinite(h_multiplier) or h_multiplier <= 0:
        raise ValueError("h_multiplier must be positive and finite")

    fuel_k = solid_module.uo2_thermal_conductivity(T_FUEL_REF)
    # Uniformly heated solid cylinder: mean-to-surface temperature
    # difference Q/(8*pi*k*L*N) for the total N parallel fuel rods.
    r_fuel = 1.0/(8.0*math.pi*fuel_k*ACTIVE_LENGTH*N_PINS)
    r_conv = 1.0/(h_multiplier*H_REF*INNER_HEAT_AREA)
    r_required = (T_FUEL_REF-T_BULK_REF)/CORE_HEAT_TO_GAS_REF
    r_gap = (math.log(R_GAP_OUTER/R_FUEL)
             /(2.0*math.pi*k_gap*ACTIVE_LENGTH*N_PINS)
             if k_gap is not None else None)
    r_clad = (math.log(R_CLAD_OUTER/R_GAP_OUTER)
              /(2.0*math.pi*k_cladding*ACTIVE_LENGTH*N_PINS)
              if k_cladding is not None else None)

    r_min = r_fuel+r_conv
    # Higher resistance means the quoted average temperatures cannot
    # transfer the quoted Q with the stated model parameters.
    optimistic_possible = r_min <= r_required
    r_known = r_min + (r_gap or 0.) + (r_clad or 0.)
    complete = (r_gap is not None and r_clad is not None)
    lower_h_scale = (1.0/(H_REF*INNER_HEAT_AREA)
                     /(r_required-r_fuel)) if r_required>r_fuel else math.inf
    result = {
        "assumption":"uniform generation, constant fuel k at rated mean T; radial lumped approximation",
        "fuel_k_W_mK":fuel_k,
        "fuel_internal_R_K_W":r_fuel,
        "gap_R_K_W":r_gap,
        "cladding_R_K_W":r_clad,
        "convection_R_K_W":r_conv,
        "required_total_R_K_W":r_required,
        "optimistic_minimum_R_K_W":r_min,
        "optimistic_capacity_W":(T_FUEL_REF-T_BULK_REF)/r_min,
        "available_deltaT_K":T_FUEL_REF-T_BULK_REF,
        "fuel_internal_deltaT_at_rated_K":CORE_HEAT_TO_GAS_REF*r_fuel,
        "available_for_other_paths_deltaT_K":CORE_HEAT_TO_GAS_REF*(r_required-r_fuel),
        "legacy_h_multiplier":HEAT_TRANSFER_SCALE,
        "minimum_h_multiplier_without_gap_cladding":lower_h_scale,
        "complete_material_inputs":complete,
        "optimistic_topology_feasible":optimistic_possible,
        "full_topology_feasible_if_inputs_supplied": (r_known <= r_required if complete else None),
        "physical_validation":False,
    }
    return result


# ============================================================
# Independent real-gas Brayton DIAGNOSTIC (not production dynamics)
# Uses the audited third-order virial EOS with consistent h(T,p), s(T,p).
# The existing ideal-gas transient baseline is preserved unchanged.
# Fixed component efficiencies are legacy INFERRED isentropic values; Li
# et al. Eq.(13) instead uses speed/flow-dependent turbomachinery maps.
# Recuperator enthalpy effectiveness is a diagnostic approximation and
# does not substitute for the published dynamic recuperator model.
# ============================================================

def real_gas_cycle_diagnostic(heat_input_W=CORE_HEAT_TO_GAS_REF):
    hp = load_module("hexe_caloric_74", "hexe_properties.py")
    H = lambda t, p: hp.hexe_enthalpy(t, p)
    S = lambda t, p: hp.hexe_entropy(t, p)
    pc1, pc2, pcore1, pt1, pt2, phot2 = (
        P_COMP_IN/1e6, P_COMP_OUT/1e6, 2.78, P_TURB_IN/1e6,
        P_TURB_OUT/1e6, 1.50)
    t1 = T_COMP_IN
    t2s = brentq(lambda t: S(t, pc2)-S(t1,pc1), t1, 700.0)
    h2 = H(t1,pc1)+(H(t2s,pc2)-H(t1,pc1))/ETA_COMP
    t2 = brentq(lambda t: H(t,pc2)-h2, t2s, 900.0)

    def cycle(t4):
        t5s = brentq(lambda t: S(t,pt2)-S(t4,pt1), 450.,t4)
        h5 = H(t4,pt1)-ETA_TURB*(H(t4,pt1)-H(t5s,pt2))
        t5 = brentq(lambda t: H(t,pt2)-h5, 450.,t4)
        # Maximum transfer computed from both enthalpy-limited sides.
        q_max = min(M_DOT*(H(t5,pt2)-H(t2,pt2)),
                    M_DOT*(H(t5,pc2)-H(t2,pc2)))
        q_recup = EPSILON_RECUP*q_max
        t3 = brentq(lambda t: H(t,pcore1)-H(t2,pc2)-q_recup/M_DOT,
                    t2,t5)
        t6 = brentq(lambda t: H(t,phot2)-h5+q_recup/M_DOT,t2,t5)
        q_core = M_DOT*(H(t4,pt1)-H(t3,pcore1))
        w_turb = M_DOT*(H(t4,pt1)-h5)
        w_comp = M_DOT*(h2-H(t1,pc1))
        q_cooler = M_DOT*(H(t6,phot2)-H(t1,pc1))
        return {"T_comp_out_K": t2, "T_turb_in_K": t4,
                "T_turb_out_K": t5, "T_core_in_K": t3,
                "T_cooler_in_K": t6, "T_recup_cold_in_K": t2,
                "q_core_W": q_core, "q_recup_W": q_recup,
                "w_turb_W": w_turb,"w_comp_W": w_comp,
                "shaft_net_W": w_turb-w_comp, "q_cooler_W":q_cooler,
                "cycle_closure_residual_W":q_core-q_cooler-(w_turb-w_comp)}

    t4 = brentq(lambda t: cycle(t)["q_core_W"]-heat_input_W,850.,1250.)
    result = cycle(t4)
    result.update({"power_boundary_input_W":heat_input_W,
                   "reactor_source_power_W":FISSION_POWER_REF,
                   "unallocated_source_power_W":FISSION_POWER_REF-heat_input_W,
                   "source_energy_accounting_validated":False,
                   "physically_validated_dynamic_plant":False,
                   "property_status":"VIRIAL_MODEL_DIAGNOSTIC_ONLY",
                   "match_status":"NOT_A_MATCHED_LI_2025_REFERENCE_STATE"})
    if abs(result["cycle_closure_residual_W"])>1e-4:
        raise RuntimeError("Real-gas Brayton diagnostic failed energy closure")
    return result




# ============================================================
# Reduced-order, energy-conserving reference model (Stage 4 candidate)
# ============================================================
# This model is deliberately separate from MasterCoupledReferenceModel,
# which is retained unchanged as the diagnostic baseline.
#
# The ROM uses:
#   - full kinetics-derived fission power in the fuel control volume;
#   - an effective fuel-to-coolant conductance;
#   - three lumped moderator/block radial zones;
#   - fuel-to-block and inter-zone conductances;
#   - block-to-coolant convection;
#   - real-gas enthalpy for coolant flow energy removal.
#
# Conductances are effective reduced-order parameters. They do not identify
# gap gas, cladding alloy, or undocumented NuHeXSys channel dimensions.
# The screening values below are computational scenarios for testing and
# sensitivity only; they are NOT claimed as measured or literature-derived
# material properties and must be replaced/refined when source evidence exists.

ROM_SCREENING_PARAMETERS = {
    "G_fuel_coolant_W_K": 2200.0,
    "G_fuel_block_W_K": 250.0,
    "G_block_radial_W_K": 120.0,
    "G_block_coolant_W_K_each": 650.0,
    "inlet_temperature_K": 885.0,
    "coolant_pressure_MPa": 2.75,
    "mass_flow_kg_s": M_DOT,
    "block_power_fraction_for_sensitivity_only": 0.0,
}


_ROM_HEXE_PROPERTIES = load_module("hexe_caloric_rom", "hexe_properties.py")


def real_gas_enthalpy_J_kg(T_K, P_MPa):
    """He-Xe specific enthalpy from the project's virial caloric backend."""
    return float(_ROM_HEXE_PROPERTIES.hexe_enthalpy(float(T_K), float(P_MPa)))


def real_gas_cp_J_kgK(T_K, P_MPa, step_K=0.05):
    """Numerical dh/dT at constant pressure; diagnostic/model-derived Cp."""
    if T_K <= step_K:
        raise ValueError("Temperature must exceed the differentiation step")
    hp = _ROM_HEXE_PROPERTIES
    h_plus = hp.hexe_enthalpy(T_K + step_K, P_MPa)
    h_minus = hp.hexe_enthalpy(T_K - step_K, P_MPa)
    cp = (h_plus - h_minus) / (2.0 * step_K)
    if not math.isfinite(cp) or cp <= 0:
        raise ValueError("Real-gas caloric backend returned non-positive Cp")
    return float(cp)


class ReducedOrderReferenceModel:
    """Conservative reduced-order reactor-core/coolant model.

    State vector:
      [normalized_power, C1..C6, T_fuel, T_block_1..3, T_coolant_out]
    The coolant outlet node is a well-mixed equivalent control volume.
    The inlet temperature, pressure and mass flow are fixed boundary
    conditions in this Stage 4 reduced model. Pressure/flow dynamics are
    explicitly outside this ROM's current validity scope.
    """

    def __init__(self, parameters=None):
        self.parameters = dict(ROM_SCREENING_PARAMETERS)
        if parameters:
            self.parameters.update(parameters)
        required = (
            "G_fuel_coolant_W_K", "G_fuel_block_W_K",
            "G_block_radial_W_K", "G_block_coolant_W_K_each",
            "inlet_temperature_K", "coolant_pressure_MPa",
            "mass_flow_kg_s"
        )
        for key in required:
            val = self.parameters[key]
            if not math.isfinite(float(val)) or float(val) < 0:
                raise ValueError(f"ROM parameter {key} must be finite and non-negative")
        if self.parameters["mass_flow_kg_s"] <= 0:
            raise ValueError("ROM mass flow must be positive")
        self.kinetics = ReferenceReactorKinetics(
            T_fuel_reference=T_FUEL_REF,
            T_block_reference=T_BLOCK_REF
        )

    def initial_state(self):
        P0 = 1.0
        C0 = self.kinetics.steady_state_precursors(P0)
        # Start near the published core temperature region, but do not claim
        # that this is an equilibrium state for the current caloric backend.
        Tcool = 960.0
        Tblock = 960.0
        return np.concatenate((
            np.array([P0]), np.asarray(C0, dtype=float),
            np.array([T_FUEL_REF, Tblock, Tblock, Tblock, Tcool])
        ))

    def derivatives(self, t, y, external_reactivity=0.0,
                    coolant_inlet_temperature_K=None,
                    coolant_inlet_pressure_MPa=None,
                    coolant_outlet_pressure_MPa=None,
                    mass_flow_kg_s=None,
                    fission_power_multiplier=1.0):
        y = np.asarray(y, dtype=float)
        if y.shape != (12,):
            raise ValueError("ROM state must contain 12 entries")
        P = max(float(y[0]), 0.0)
        C = y[1:7]
        Tfuel = float(y[7])
        Tblocks = np.asarray(y[8:11], dtype=float)
        Tcool = float(y[11])
        Tblock_mean = float(np.mean(Tblocks))

        dP, dC, rho_total, rho_fuel, rho_block = self.kinetics.derivatives(
            power_normalized=P, precursors=C, T_fuel=Tfuel,
            T_block=Tblock_mean, rho_external=float(external_reactivity)
        )
        if (not math.isfinite(float(fission_power_multiplier))
                or float(fission_power_multiplier) <= 0.0):
            raise ValueError("Fission power multiplier must be finite and positive")
        Pfission = P * FISSION_POWER_REF * float(fission_power_multiplier)

        prm = self.parameters
        Tin = float(prm["inlet_temperature_K"] if coolant_inlet_temperature_K is None
                     else coolant_inlet_temperature_K)
        pressure_in = float(prm["coolant_pressure_MPa"] if coolant_inlet_pressure_MPa is None
                             else coolant_inlet_pressure_MPa)
        pressure_out = float(prm["coolant_pressure_MPa"] if coolant_outlet_pressure_MPa is None
                              else coolant_outlet_pressure_MPa)
        mdot = float(prm["mass_flow_kg_s"] if mass_flow_kg_s is None
                     else mass_flow_kg_s)
        if Tin <= 0.0 or pressure_in <= 0.0 or pressure_out <= 0.0 or mdot <= 0.0:
            raise ValueError("Stage-5 coolant boundary T, p and mass flow must be positive")

        # Parallel heat paths are explicit effective conductances.
        Q_fuel_cool = prm["G_fuel_coolant_W_K"] * (Tfuel - Tcool)
        Q_fuel_block_total = prm["G_fuel_block_W_K"] * (
            Tfuel - Tblock_mean
        )
        Q_fuel_block = np.full(3, Q_fuel_block_total / 3.0)

        # Symmetric three-zone radial block conduction. Internal exchanges
        # cancel exactly when summed over the block control volumes.
        Q12 = prm["G_block_radial_W_K"] * (Tblocks[0] - Tblocks[1])
        Q23 = prm["G_block_radial_W_K"] * (Tblocks[1] - Tblocks[2])
        Q_radial = np.array([-Q12, Q12 - Q23, Q23])

        Gbc = prm["G_block_coolant_W_K_each"]
        Q_block_cool = Gbc * (Tblocks - Tcool)

        Cfuel = FUEL_MASS * solid_module.uo2_cp(Tfuel)
        Cblock_each = BLOCK_MASS * solid_module.CP_MORE / 3.0
        # Real-gas enthalpy flow from fixed inlet boundary to coolant outlet.
        h_in = real_gas_enthalpy_J_kg(Tin, pressure_in)
        h_out = real_gas_enthalpy_J_kg(Tcool, pressure_out)
        Q_flow = mdot * (h_out - h_in)
        Ccoolant = COOLANT_MASS_REF * real_gas_cp_J_kgK(Tcool, pressure_out)

        dTfuel = (Pfission - Q_fuel_cool - np.sum(Q_fuel_block)) / Cfuel
        dTblocks = (
            Q_fuel_block + Q_radial - Q_block_cool
        ) / Cblock_each
        dTcool = (
            Q_fuel_cool + np.sum(Q_block_cool) - Q_flow
        ) / Ccoolant

        diagnostics = {
            "fission_power_W": Pfission,
            "fuel_to_coolant_W": Q_fuel_cool,
            "fuel_to_block_W": float(np.sum(Q_fuel_block)),
            "block_to_coolant_W": float(np.sum(Q_block_cool)),
            "coolant_enthalpy_flow_W": Q_flow,
            "whole_core_energy_residual_W": (
                Pfission - Q_flow
                - (Cfuel*dTfuel
                   + Cblock_each*np.sum(dTblocks)
                   + Ccoolant*dTcool)
            ),
            "reactivity_total": rho_total,
            "reactivity_fuel": rho_fuel,
            "reactivity_block": rho_block,
            "real_gas_cp_J_kgK": Ccoolant / COOLANT_MASS_REF,
            "coolant_inlet_temperature_K": Tin,
            "coolant_inlet_pressure_MPa": pressure_in,
            "coolant_outlet_pressure_MPa": pressure_out,
            "coolant_mass_flow_kg_s": mdot,
            "core_energy_storage_rate_W": float(
                Cfuel*dTfuel + Cblock_each*np.sum(dTblocks) + Ccoolant*dTcool
            ),
        }
        deriv = np.concatenate((
            np.array([dP]), np.asarray(dC),
            np.array([dTfuel]), dTblocks, np.array([dTcool])
        ))
        return deriv, diagnostics

    def rhs(self, t, y):
        return self.derivatives(t, y)[0]


def run_rom_verification():
    """Run conservation, finite-state and short transient regression tests."""
    from scipy.integrate import solve_ivp
    model = ReducedOrderReferenceModel()
    y0 = model.initial_state()
    dy0, d0 = model.derivatives(0.0, y0)

    # 1. Exact internal energy bookkeeping identity (up to floating precision).
    energy_residual = abs(d0["whole_core_energy_residual_W"])
    brayton_reference = real_gas_cycle_diagnostic(
        heat_input_W=CORE_HEAT_TO_GAS_REF
    )
    brayton_residual = abs(brayton_reference["cycle_closure_residual_W"])
    # 2. All state derivatives and heat rates must be finite.
    finite_test = bool(np.all(np.isfinite(dy0)) and
                       all(math.isfinite(v) for v in d0.values()))
    # 3. Conductance monotonicity: increasing a positive transfer conductance
    # must increase its heat flow for a fixed positive temperature difference.
    low_model = ReducedOrderReferenceModel({
        "G_fuel_coolant_W_K": 1000.0
    })
    high_model = ReducedOrderReferenceModel({
        "G_fuel_coolant_W_K": 2000.0
    })
    _, low_diag = low_model.derivatives(0.0, y0)
    _, high_diag = high_model.derivatives(0.0, y0)
    q_low = low_diag["fuel_to_coolant_W"]
    q_high = high_diag["fuel_to_coolant_W"]
    monotonic_test = q_high > q_low > 0.0
    # 4. Short transient integration and positive absolute temperatures.
    sol = solve_ivp(model.rhs, (0.0, 2.0), y0, method="RK45",
                    rtol=1e-7, atol=1e-9, max_step=0.05)
    transient_test = bool(
        sol.success and np.all(np.isfinite(sol.y)) and
        np.min(sol.y[7:]) > 0.0
    )
    trajectory_residuals = []
    if sol.success:
        for j, tj in enumerate(sol.t):
            _, dj = model.derivatives(float(tj), sol.y[:, j])
            trajectory_residuals.append(
                abs(dj["whole_core_energy_residual_W"])
            )
    trajectory_energy_residual = (
        max(trajectory_residuals) if trajectory_residuals else math.inf
    )
    scenario_energy_residuals = []
    for scenario in (
        {"G_fuel_coolant_W_K": 1000.0, "G_fuel_block_W_K": 100.0},
        {"G_fuel_coolant_W_K": 2200.0, "G_fuel_block_W_K": 250.0},
        {"G_fuel_coolant_W_K": 3500.0, "G_fuel_block_W_K": 500.0},
    ):
        scenario_model = ReducedOrderReferenceModel(scenario)
        _, scenario_diag = scenario_model.derivatives(
            0.0, scenario_model.initial_state()
        )
        scenario_energy_residuals.append(
            abs(scenario_diag["whole_core_energy_residual_W"])
        )
    scenario_energy_test = max(scenario_energy_residuals) < 1e-6
    results = {
        "rom_compilation": True,
        "finite_initial_derivatives": finite_test,
        "whole_core_energy_identity": energy_residual < 1e-6,
        "conductance_monotonicity": monotonic_test,
        "short_transient_integration": transient_test,
        "whole_core_energy_identity_residual_W": energy_residual,
        "trajectory_energy_identity_max_residual_W": trajectory_energy_residual,
        "scenario_energy_identity_max_residual_W": max(scenario_energy_residuals),
        "scenario_energy_identity": scenario_energy_test,
        "brayton_energy_closure_residual_W": brayton_residual,
        "brayton_reference_net_shaft_power_W": brayton_reference["shaft_net_W"],
        "fuel_coolant_heat_low_conductance_W": q_low,
        "fuel_coolant_heat_high_conductance_W": q_high,
        "initial_fission_power_W": d0["fission_power_W"],
        "initial_coolant_enthalpy_flow_W": d0["coolant_enthalpy_flow_W"],
        "initial_fuel_temperature_derivative_K_s": float(dy0[7]),
        "initial_block_temperature_derivatives_K_s": dy0[8:11].tolist(),
        "initial_coolant_temperature_derivative_K_s": float(dy0[11]),
        "transient_final_fuel_temperature_K": float(sol.y[7,-1]) if sol.success else None,
        "transient_final_coolant_temperature_K": float(sol.y[11,-1]) if sol.success else None,
        "physical_validation": False,
        "status": "EXECUTABLE_REDUCED_ORDER_SCREENING_MODEL_NOT_YET_PHYSICALLY_VALIDATED",
    }
    results["all_software_checks_pass"] = all((
        results["finite_initial_derivatives"],
        results["whole_core_energy_identity"],
        results["scenario_energy_identity"],
        results["trajectory_energy_identity_max_residual_W"] < 1e-6,
        results["conductance_monotonicity"],
        results["short_transient_integration"],
        results["brayton_energy_closure_residual_W"] < 1e-3,
    ))
    return results




# ============================================================

# ============================================================
# STAGE 5: coupled dynamic plant with real-gas components
# ============================================================
# The Stage-4 ROM remains unchanged by default. Stage 5 now couples it to:
#   * C-30 compressor/turbine characteristic polynomials (Wright et al., 2006);
#   * real-gas h,s component calculations;
#   * a three-cell counterflow recuperator with gas-side enthalpy balances;
#   * a gas-side/radiator-wall/radiation energy balance;
#   * shaft and generator power boundaries.
#
# C-30 map-flow normalization factors are calibration parameters used to
# align the source map to Li et al. (2025), Table 1 calculated pressure ratios.
# They are not independently validated NuHeXSys map data. The 6000 rad/s
# reference speed is inferred from Li et al. (2025), Fig. 20 (not a tabulated
# design specification). Sandia component dimensions and thermal capacities
# remain comparison priors, not NuHeXSys hardware specifications.
#
# Fixed mass flow and pressure-drop fractions are retained because a
# NuHeXSys loop inventory/volume and complete pressure-loss network are not
# available in the supplied evidence. No pressure or inventory state is
# invented. The cycle pressure-closure residual is reported explicitly.

SIGMA_SB = 5.670374419e-8

# C-30 compressor polynomial exponents and coefficients, Wright et al. (2006),
# SAND2006-2518, Table 2-7.
_C30_COMP_EXP = (
    (1,4),(0,5),(0,4),(0,3),(1,3),(2,3),(0,2),(1,2),(2,2),(3,2),
    (0,1),(1,1),(2,1),(3,1),(4,1),(0,0),(1,0),(2,0),(3,0),(4,0),(5,0)
)
_C30_COMP_P = (
    -917.428,349.506,-308.4632,128.3404,-4.8109e3,3.3625e5,
    -14.5707,1.8121e3,-1.334e4,-7.0096e6,1.5794,202.9079,
    -5.8758e4,2.5136e6,3.2199e7,0.9918,-63.2992,6.8113e3,
    -5.6204e4,-8.6898e6,-3.4187e7
)
_C30_COMP_T = (
    -727.0394,83.7951,-95.0968,38.5725,647.6114,9.3597e3,
    -2.776,-215.7061,-1.909e3,-1.4899e5,0.3769,28.1037,
    -1.0167e3,5.5081e4,6.3814e5,0.9998,-2.4983,25.2698,
    3.4158e3,-2.4576e5,-2.8537e5
)

# C-30 turbine polynomial exponents and coefficients, Wright et al. (2006),
# SAND2006-2518, Table 2-8. The tabulated turbine polynomial returns outlet/
# inlet ratios; the physical inlet/outlet ratios are therefore reciprocals.
_C30_TURB_EXP = (
    (1,2),(0,3),(0,2),(0,1),(1,1),(2,1),(0,0),(1,0),(2,0),(3,0)
)
_C30_TURB_P = (
    43.2342,-11.1408,-0.0125,1.5912,-116.9112,1.4233e3,
    1.0,-19.583,1.1588e3,-2.2834e4
)
_C30_TURB_T = (
    -14.2665,-4.4851,2.0369,1.624,-120.2468,1.4829e3,
    1.0,-20.1697,1.314e3,-2.2362e4
)

LI_TABLE1_RECUPERATOR_WALL_PROFILE_K = (
    831.09144115, 657.0, 473.15420217
)
LI_TABLE1_RADIATOR_WALL_TEMPERATURE_K = 306.83223542

STAGE5_SCREENING_PARAMETERS = {
    # Map/reference point. 6000 rad/s is read from Li et al. Fig. 20.
    "shaft_speed_reference_rad_s": 6000.0,
    "shaft_inertia_kg_m2": 0.036,  # Sandia C-30 comparison prior
    "compressor_tip_radius_m": 0.05461,  # Sandia Table 2-5
    "turbine_tip_radius_m": 0.05081,     # Sandia Table 2-6
    # Flow-normalization factors calibrated to Li et al. Table 1 calculated
    # pressure ratios at the figure-inferred nominal speed. Not validation.
    "compressor_map_flow_scale": 1.0557483452,
    "turbine_map_flow_scale": 0.8716533876,
    # Li Table 1 calculated state-point isentropic efficiencies reconstructed
    # with this project's h,s backend: approximately 0.699 and 0.951.
    "compressor_isentropic_efficiency": 0.70,
    "turbine_isentropic_efficiency": 0.95,
    "compressor_inlet_pressure_MPa": 1.50,
    "mass_flow_kg_s": 3.31,
    # Pressure ratios between stations from Li et al. Table 1 calculated
    # column: P3/P2 = 2.78/2.79; P4/P3 = 2.74/2.78;
    # P1/P6 = 1.50/1.51. These are fixed screening boundaries.
    "recuperator_cold_pressure_ratio": 2.78/2.79,
    "core_pressure_ratio": 2.74/2.78,
    "cooler_pressure_ratio": 1.50/1.51,
    # Sandia recuperator comparison priors.
    "recuperator_UA_W_K": 40.0*743.7,
    "recuperator_mass_kg": 140.0,
    "recuperator_cp_J_kgK": 634.0,
    "recuperator_segments": 3,
    # Sandia radiator comparison priors.
    "radiator_mass_kg": 855.0,
    "radiator_cp_J_kgK": 900.0,  # screening value; not NuHeXSys material ID
    "radiator_area_m2": 300.0,
    "radiator_gas_UA_W_K": 3600.0,
    "radiator_emissivity": 0.90,
    "space_temperature_K": 225.0,  # Sandia near-Earth-orbit effective sink
    # Generator and mechanical boundaries remain uncertain.
    "generator_time_constant_s": 0.25,
    "generator_efficiency": 1.0,  # idealized until source-specific value exists
    "generator_load_W": 98_000.0, # Li et al. reported rated electrical output
    "shaft_mechanical_loss_fraction": 0.03, # screening scenario, not measured
}

def _map_polynomial(x, y, exponents, coefficients):
    return float(sum(c*(x**ix)*(y**iy)
                     for (ix, iy), c in zip(exponents, coefficients)))

def _map_coordinates(mdot, T_in, P_in_Pa, omega_rad_s, r_tip_m):
    """C-30 similarity coordinates using He-Xe R and monatomic gamma."""
    hp = _ROM_HEXE_PROPERTIES
    Rmix = float(hp.specific_gas_constant())
    gamma = float(hp.ideal_gamma())
    x = (mdot*math.sqrt(T_in*Rmix/gamma) /
         (((2.0*r_tip_m)**2)*P_in_Pa))
    N_rev_s = omega_rad_s/(2.0*math.pi)
    y = (N_rev_s*(2.0*r_tip_m) /
         math.sqrt(gamma*Rmix*T_in))
    return x, y

def _solve_isentropic_temperature(s_target, pressure_MPa, lower_K, upper_K):
    return float(brentq(
        lambda T: _ROM_HEXE_PROPERTIES.hexe_entropy(T, pressure_MPa)-s_target,
        lower_K, upper_K, xtol=1e-7, rtol=1e-10
    ))

def _solve_enthalpy_temperature(h_target, pressure_MPa, lower_K, upper_K):
    return float(brentq(
        lambda T: _ROM_HEXE_PROPERTIES.hexe_enthalpy(T, pressure_MPa)-h_target,
        lower_K, upper_K, xtol=1e-7, rtol=1e-10
    ))

def _solve_hx_outlet_temperature(T_in, p_in_MPa, p_out_MPa, mdot,
                                 UA_W_K, T_wall_K, hot_side):
    """Implicit mean-temperature gas/wall balance with real-gas enthalpy."""
    hp = _ROM_HEXE_PROPERTIES
    h_in = hp.hexe_enthalpy(T_in, p_in_MPa)

    def residual(T_out):
        h_out = hp.hexe_enthalpy(T_out, p_out_MPa)
        if hot_side:
            q_gas = mdot*(h_in-h_out)
            q_wall = UA_W_K*(0.5*(T_in+T_out)-T_wall_K)
        else:
            q_gas = mdot*(h_out-h_in)
            q_wall = UA_W_K*(T_wall_K-0.5*(T_in+T_out))
        return q_gas-q_wall

    # A high-UA segment can drive the gas outlet past the local wall
    # temperature; therefore the root is not necessarily between inlet and
    # wall temperatures. Use a broad physically bounded temperature bracket.
    lo, hi = 180.0, 1600.0
    f_lo, f_hi = residual(lo), residual(hi)
    if f_lo*f_hi > 0.0:
        return float(T_in), 0.0, False
    T_out = float(brentq(residual, lo, hi, xtol=1e-6, rtol=1e-9))
    h_out = hp.hexe_enthalpy(T_out, p_out_MPa)
    q = (mdot*(h_in-h_out) if hot_side else mdot*(h_out-h_in))
    return float(T_out), float(q), True


class CoupledDynamicPlantModel:
    """Stage-5 quasi-steady turbomachinery / dynamic thermal plant wrapper.

    State vector (18):
      0:12  Stage-4 reactor ROM
      12    shaft angular speed [rad/s]
      13:16 three counterflow recuperator wall temperatures [K]
      16    radiator structure temperature [K]
      17    generator electrical output [W]

    Loop mass flow and absolute pressure are fixed boundaries because the
    NuHeXSys gas inventory and complete pressure-loss network are not supplied.
    The C-30 maps are reduced comparison maps, not NuHeXSys validated maps.
    """

    def __init__(self, reactor_parameters=None, plant_parameters=None):
        self.reactor = ReducedOrderReferenceModel(reactor_parameters)
        self.parameters = dict(STAGE5_SCREENING_PARAMETERS)
        if plant_parameters:
            self.parameters.update(plant_parameters)
        positive = (
            "shaft_speed_reference_rad_s", "shaft_inertia_kg_m2",
            "compressor_tip_radius_m", "turbine_tip_radius_m",
            "compressor_map_flow_scale", "turbine_map_flow_scale",
            "compressor_isentropic_efficiency", "turbine_isentropic_efficiency",
            "compressor_inlet_pressure_MPa", "mass_flow_kg_s",
            "recuperator_UA_W_K", "recuperator_mass_kg",
            "recuperator_cp_J_kgK", "radiator_mass_kg",
            "radiator_cp_J_kgK", "radiator_area_m2",
            "radiator_gas_UA_W_K", "generator_time_constant_s",
            "generator_efficiency",
        )
        for key in positive:
            value = float(self.parameters[key])
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{key} must be finite and positive")
        if self.parameters["compressor_isentropic_efficiency"] > 1.0:
            raise ValueError("Compressor efficiency must be <= 1")
        if self.parameters["turbine_isentropic_efficiency"] > 1.0:
            raise ValueError("Turbine efficiency must be <= 1")
        if self.parameters["generator_efficiency"] > 1.0:
            raise ValueError("Generator efficiency must be <= 1")
        if not 0.0 <= self.parameters["radiator_emissivity"] <= 1.0:
            raise ValueError("Radiator emissivity must be in [0,1]")
        if not 0.0 <= self.parameters["shaft_mechanical_loss_fraction"] < 1.0:
            raise ValueError("Mechanical loss fraction must be in [0,1)")
        self.n_recup = int(self.parameters["recuperator_segments"])
        if self.n_recup != 3:
            raise ValueError("This implementation currently uses three recuperator segments")
        self.recup_UA_segment = (
            self.parameters["recuperator_UA_W_K"]/self.n_recup
        )
        self.recup_capacity_segment = (
            self.parameters["recuperator_mass_kg"]
            * self.parameters["recuperator_cp_J_kgK"]/self.n_recup
        )
        self.radiator_capacity = (
            self.parameters["radiator_mass_kg"]
            * self.parameters["radiator_cp_J_kgK"]
        )

    def initial_state(self):
        yr = self.reactor.initial_state()
        # Li et al. Table 1 calculated turbine-inlet temperature. The article's
        # full-power prose separately states 1066 K as core outlet; this conflict
        # is retained as source uncertainty, not silently reconciled.
        yr[11] = 1111.7
        p = self.parameters
        return np.concatenate((
            yr,
            np.array([
                p["shaft_speed_reference_rad_s"],
                831.09144115, 657.0, 473.15420217, 306.83223542,
                p["generator_load_W"],
            ], dtype=float)
        ))

    def _compressor(self, T1, P1_MPa, mdot, omega):
        p = self.parameters
        x, y = _map_coordinates(
            mdot, T1, P1_MPa*1e6, omega, p["compressor_tip_radius_m"]
        )
        x *= p["compressor_map_flow_scale"]
        map_pr = _map_polynomial(x, y, _C30_COMP_EXP, _C30_COMP_P)
        map_tr = _map_polynomial(x, y, _C30_COMP_EXP, _C30_COMP_T)
        in_domain = (0.0 < x <= 0.08 and 0.0 < y <= 0.45)
        if not (math.isfinite(map_pr) and map_pr > 1.0):
            raise ValueError(f"Compressor map returned nonphysical pressure ratio: {map_pr}")
        P2 = P1_MPa*map_pr
        hp = _ROM_HEXE_PROPERTIES
        h1 = hp.hexe_enthalpy(T1, P1_MPa)
        s1 = hp.hexe_entropy(T1, P1_MPa)
        T2s = _solve_isentropic_temperature(s1, P2, T1, 1400.0)
        h2s = hp.hexe_enthalpy(T2s, P2)
        eta = p["compressor_isentropic_efficiency"]
        h2 = h1+(h2s-h1)/eta
        T2 = _solve_enthalpy_temperature(h2, P2, T1, 1600.0)
        power = mdot*(h2-h1)
        return {
            "T2_K":T2, "P2_MPa":P2, "power_W":power,
            "pressure_ratio":map_pr, "map_temperature_ratio":map_tr,
            "actual_temperature_ratio":T2/T1, "map_x":x, "map_y":y,
            "map_in_domain":in_domain, "isentropic_efficiency":eta,
        }

    def _turbine(self, T4, P4_MPa, mdot, omega):
        p = self.parameters
        x, y = _map_coordinates(
            mdot, T4, P4_MPa*1e6, omega, p["turbine_tip_radius_m"]
        )
        x *= p["turbine_map_flow_scale"]
        raw_pr = _map_polynomial(x, y, _C30_TURB_EXP, _C30_TURB_P)
        raw_tr = _map_polynomial(x, y, _C30_TURB_EXP, _C30_TURB_T)
        map_pr = 1.0/raw_pr
        map_tr = 1.0/raw_tr
        in_domain = (0.0 < x <= 0.045 and 0.0 < y <= 0.30)
        if not (math.isfinite(map_pr) and map_pr > 1.0):
            raise ValueError(f"Turbine map returned nonphysical pressure ratio: {map_pr}")
        if not (math.isfinite(map_tr) and map_tr > 1.0):
            raise ValueError(f"Turbine map returned nonphysical temperature ratio: {map_tr}")
        P5 = P4_MPa/map_pr
        hp = _ROM_HEXE_PROPERTIES
        h4 = hp.hexe_enthalpy(T4, P4_MPa)
        s4 = hp.hexe_entropy(T4, P4_MPa)
        T5s = _solve_isentropic_temperature(s4, P5, 180.0, T4)
        h5s = hp.hexe_enthalpy(T5s, P5)
        eta = p["turbine_isentropic_efficiency"]
        h5 = h4-eta*(h4-h5s)
        T5 = _solve_enthalpy_temperature(h5, P5, 180.0, T4)
        power = mdot*(h4-h5)
        return {
            "T5_K":T5, "P5_MPa":P5, "power_W":power,
            "pressure_ratio":map_pr, "map_temperature_ratio":map_tr,
            "actual_temperature_ratio":T4/T5, "map_x":x, "map_y":y,
            "map_in_domain":in_domain, "isentropic_efficiency":eta,
        }

    def _recuperator(self, T2, P2, T5, P5, wall_temperatures, mdot):
        p = self.parameters
        n = self.n_recup
        T_hot = float(T5)
        p_hot = float(P5)
        q_hot = []
        hot_out = []
        hot_ok = True
        for j in range(n):
            Tout, q, ok = _solve_hx_outlet_temperature(
                T_hot, p_hot, p_hot, mdot, self.recup_UA_segment,
                float(wall_temperatures[j]), True
            )
            q_hot.append(q); hot_out.append(Tout); hot_ok = hot_ok and ok
            T_hot = Tout

        # Cold-side gas flows counter-currently: segment 2 -> 1 -> 0.
        cold_T = float(T2)
        cold_p = float(P2)
        q_cold = [0.0]*n
        cold_out = [0.0]*n
        cold_ok = True
        cold_drop = p["recuperator_cold_pressure_ratio"]
        for k, j in enumerate((2,1,0)):
            p_next = P2*(cold_drop**((k+1)/n))
            Tout, q, ok = _solve_hx_outlet_temperature(
                cold_T, cold_p, p_next, mdot, self.recup_UA_segment,
                float(wall_temperatures[j]), False
            )
            q_cold[j] = q; cold_out[j] = Tout; cold_ok = cold_ok and ok
            cold_T = Tout
            cold_p = p_next

        dTwall = (
            np.asarray(q_hot, dtype=float)-np.asarray(q_cold, dtype=float)
        )/self.recup_capacity_segment
        # Cold gas leaves segment 0 as reactor inlet; hot gas leaves segment 2.
        return {
            "T3_K":float(cold_out[0]), "P3_MPa":P2*cold_drop,
            "T6_K":float(hot_out[-1]), "P6_MPa":P5,
            "q_hot_W":float(sum(q_hot)), "q_cold_W":float(sum(q_cold)),
            "q_hot_segments_W":q_hot, "q_cold_segments_W":q_cold,
            "dTwall_K_s":dTwall,
            "wall_energy_residual_W":float(
                sum(q_hot)-sum(q_cold)
                - self.recup_capacity_segment*np.sum(dTwall)
            ),
            "gas_side_solve_ok":bool(hot_ok and cold_ok),
        }

    def _radiator(self, T6, P6, Trad, mdot, space_temperature_K):
        p = self.parameters
        P1 = p["compressor_inlet_pressure_MPa"]
        # The 1.51 -> 1.50 MPa low-side pressure difference is available
        # only as an aggregate cycle boundary in Li et al. Table 1. It is
        # assigned to the cooler/radiator here; no unsupported recuperator
        # hot-side pressure-drop split is introduced.
        P1_pred = P6*p["cooler_pressure_ratio"]
        T1, qgas, ok = _solve_hx_outlet_temperature(
            T6, P6, P1, mdot, p["radiator_gas_UA_W_K"], Trad, True
        )
        if space_temperature_K <= 0.0:
            raise ValueError("Effective radiative sink temperature must be positive")
        qrad = (
            p["radiator_emissivity"]*SIGMA_SB*p["radiator_area_m2"]
            *(Trad**4-space_temperature_K**4)
        )
        dTrad = (qgas-qrad)/self.radiator_capacity
        return {
            "T1_K":T1, "P1_MPa":P1, "P1_pressure_predicted_MPa":P1_pred,
            "q_gas_W":qgas, "q_radiated_W":qrad,
            "dTrad_K_s":dTrad,
            "wall_energy_residual_W":qgas-qrad-self.radiator_capacity*dTrad,
            "gas_side_solve_ok":ok,
        }


    def _solve_quasi_steady_mass_flow(self, T1, T4, omega):
        """Quasi-steady pressure-balance root from C-30 comparison maps.

        The primary bracket preserves the frozen Stage-5 baseline. If that
        numerical search fails, a fallback scans ONLY compressor/turbine
        similarity-coordinate domains declared in this model. This is a
        software feasibility correction, not validation of the C-30 maps
        for the NuHeXSys hardware or a certified operating envelope.
        """
        p = self.parameters
        P1 = float(p["compressor_inlet_pressure_MPa"])
        mref = float(p["mass_flow_kg_s"])

        def pressure_residual(mdot, require_map_domain=False):
            xc, yc = _map_coordinates(
                mdot, T1, P1*1e6, omega, p["compressor_tip_radius_m"]
            )
            xc *= p["compressor_map_flow_scale"]
            if require_map_domain and not (0.0 < xc <= 0.08 and 0.0 < yc <= 0.45):
                return math.nan
            PRc = _map_polynomial(xc, yc, _C30_COMP_EXP, _C30_COMP_P)
            if not (math.isfinite(PRc) and PRc > 1.0):
                return math.nan
            P2 = P1*PRc
            P3 = P2*p["recuperator_cold_pressure_ratio"]
            P4 = P3*p["core_pressure_ratio"]
            xt, yt = _map_coordinates(
                mdot, T4, P4*1e6, omega, p["turbine_tip_radius_m"]
            )
            xt *= p["turbine_map_flow_scale"]
            if require_map_domain and not (0.0 < xt <= 0.045 and 0.0 < yt <= 0.30):
                return math.nan
            raw_turbine_pr = _map_polynomial(
                xt, yt, _C30_TURB_EXP, _C30_TURB_P
            )
            if not (math.isfinite(raw_turbine_pr) and raw_turbine_pr > 0.0):
                return math.nan
            return P4*raw_turbine_pr*p["cooler_pressure_ratio"]-P1

        def find_brackets(grid, physical_domain):
            brackets = []
            previous_m = None
            previous_r = None
            for m in grid:
                m = float(m)
                try:
                    r = float(pressure_residual(m, require_map_domain=physical_domain))
                except Exception:
                    r = math.nan
                if (previous_m is not None and math.isfinite(r)
                        and math.isfinite(previous_r)
                        and previous_r*r <= 0.0):
                    brackets.append((previous_m, m))
                previous_m = m
                previous_r = r
            return brackets

        # Preserve frozen Stage-5 nominal behavior whenever possible.
        primary = find_brackets(np.linspace(0.50*mref, 1.10*mref, 13), True)
        brackets = list(primary)
        if not brackets:
            # Compressor x-coordinate is linear in mass flow at fixed inlet
            # T, p and speed. Derive its maximum from the existing x<=0.08
            # map limit, not from an arbitrary multiplier of reference flow.
            xc_at_1, yc = _map_coordinates(
                1.0, T1, P1*1e6, omega, p["compressor_tip_radius_m"]
            )
            xc_at_1 *= p["compressor_map_flow_scale"]
            if not (0.0 < yc <= 0.45 and math.isfinite(xc_at_1) and xc_at_1 > 0):
                raise ValueError("No in-domain compressor speed or flow coordinate")
            max_mdot = 0.08 / xc_at_1
            # Cover the declared compressor coordinate range; individual
            # points must ALSO satisfy turbine map limits and positive PR.
            candidate_grid = np.linspace(max_mdot/512.0, max_mdot, 257)
            brackets = find_brackets(candidate_grid, True)
            if not brackets:
                raise ValueError(
                    "No quasi-steady loop-flow root within both declared "
                    "C-30 component-map coordinate domains."
                )
        # Prefer the root nearest the sampled reference when multiple roots
        # occur. No interpolation/extrapolation beyond declared map limits.
        roots = []
        for low, high in brackets:
            try:
                root = float(brentq(
                    lambda m: pressure_residual(m, require_map_domain=True),
                    low, high, xtol=1e-7, rtol=1e-9
                ))
                if math.isfinite(root):
                    roots.append(root)
            except (ValueError, OverflowError, ZeroDivisionError):
                pass
        if not roots:
            raise ValueError("No admissible quasi-steady loop-flow root after bracketing")
        return min(roots, key=lambda root: abs(root-mref))

    def _cycle_state(self, omega, mdot, T4, wall_temperatures, Trad,
                     space_temperature_K):
        p = self.parameters
        P1 = p["compressor_inlet_pressure_MPa"]
        T1_guess = 304.8
        last = None
        converged = False
        for _ in range(20):
            mdot_iter = (
                self._solve_quasi_steady_mass_flow(T1_guess,T4,omega)
                if mdot is None else float(mdot)
            )
            comp = self._compressor(T1_guess, P1, mdot_iter, omega)
            P2 = comp["P2_MPa"]
            P3 = P2*p["recuperator_cold_pressure_ratio"]
            P4 = P3*p["core_pressure_ratio"]
            turb = self._turbine(T4, P4, mdot_iter, omega)
            rec = self._recuperator(
                comp["T2_K"], P2, turb["T5_K"], turb["P5_MPa"],
                wall_temperatures, mdot_iter
            )
            rad = self._radiator(
                rec["T6_K"], rec["P6_MPa"], Trad, mdot_iter,
                space_temperature_K
            )
            T1_new = rad["T1_K"]
            last = (comp, turb, rec, rad, P3, P4, mdot_iter)
            if abs(T1_new-T1_guess) < 1e-4:
                converged = True
                break
            T1_guess = 0.35*T1_guess+0.65*T1_new
        comp, turb, rec, rad, P3, P4, mdot_final = last
        return {
            "compressor":comp, "turbine":turb, "recuperator":rec,
            "radiator":rad, "P3_MPa":P3, "P4_MPa":P4,
            "mass_flow_kg_s":mdot_final,
            "algebraic_iteration_converged":converged,
        }

    def initial_state(self):
        y0 = self._make_initial_state()
        # Initialize the lumped coolant node on its instantaneous thermal
        # balance under the coupled cycle boundary. This is a screening
        # initial condition, not a rated-equilibrium claim. Fuel, block,
        # recuperator-wall and radiator-wall states remain transient.
        try:
            def coolant_balance(Tcool):
                yt = y0.copy()
                yt[11] = float(Tcool)
                return float(self.derivatives(0.0,yt)[0][11])
            f_lo = coolant_balance(960.0)
            f_hi = coolant_balance(975.0)
            if f_lo*f_hi <= 0.0:
                y0[11] = float(brentq(coolant_balance,960.0,975.0,
                                      xtol=1e-6,rtol=1e-9))
        except Exception:
            # Preserve the Stage-4 initial state if the optional screening
            # balance root is outside the current component-map domain.
            pass
        return y0

    def _make_initial_state(self):
        yr = self.reactor.initial_state()
        # Preserve the Stage-4 ROM's screening coolant-node initial condition.
        # This is not the Li rated outlet state; the Li cycle point is used
        # separately for map calibration and source-state comparison.
        p = self.parameters
        return np.concatenate((
            yr,
            np.array([
                p["shaft_speed_reference_rad_s"],
                *LI_TABLE1_RECUPERATOR_WALL_PROFILE_K,
                LI_TABLE1_RADIATOR_WALL_TEMPERATURE_K,
                p["generator_load_W"],
            ], dtype=float)
        ))

    def derivatives(self, t, y, external_reactivity=0.0,
                    mass_flow_kg_s=None, generator_load_W=None,
                    space_temperature_K=None,
                    fission_power_multiplier=1.0):
        y = np.asarray(y, dtype=float)
        if y.shape != (18,):
            raise ValueError("Stage-5 plant state must contain 18 entries")
        omega = float(y[12])
        Twall = np.asarray(y[13:16], dtype=float)
        Trad = float(y[16])
        Pgen = float(y[17])
        if omega <= 0.0 or min(Twall) <= 0.0 or Trad <= 0.0:
            raise ValueError("Stage-5 shaft speed and structure temperatures must be positive")
        p = self.parameters
        mdot_forced = None if mass_flow_kg_s is None else float(mass_flow_kg_s)
        if mdot_forced is not None and mdot_forced <= 0.0:
            raise ValueError("Stage-5 mass flow must be positive")
        Tspace = float(p["space_temperature_K"] if space_temperature_K is None
                       else space_temperature_K)
        T4 = float(y[11])

        cycle = self._cycle_state(
            omega, mdot_forced, T4, Twall, Trad, Tspace
        )
        mdot = float(cycle["mass_flow_kg_s"])
        comp, turb, rec, rad = (
            cycle["compressor"], cycle["turbine"],
            cycle["recuperator"], cycle["radiator"]
        )
        P3, P4 = cycle["P3_MPa"], cycle["P4_MPa"]
        dy_reactor, core = self.reactor.derivatives(
            t, y[:12], external_reactivity=external_reactivity,
            coolant_inlet_temperature_K=rec["T3_K"],
            coolant_inlet_pressure_MPa=P3,
            coolant_outlet_pressure_MPa=P4,
            mass_flow_kg_s=mdot,
            fission_power_multiplier=fission_power_multiplier
        )

        Pshaft_gross = turb["power_W"]-comp["power_W"]
        Pmech_loss = p["shaft_mechanical_loss_fraction"]*max(Pshaft_gross,0.0)
        Pshaft_net = Pshaft_gross-Pmech_loss
        eta_gen = p["generator_efficiency"]
        Pgen_mech = Pgen/eta_gen
        Pgen_command = (p["generator_load_W"] if generator_load_W is None
                        else float(generator_load_W))
        if Pgen_command < 0.0:
            raise ValueError("Generator load command must be non-negative")
        dPgen = (Pgen_command-Pgen)/p["generator_time_constant_s"]
        domega = (Pshaft_net-Pgen_mech)/(p["shaft_inertia_kg_m2"]*omega)

        dTrecup = np.asarray(rec["dTwall_K_s"], dtype=float)
        dTrad = float(rad["dTrad_K_s"])
        dy = np.concatenate((
            dy_reactor, np.array([domega]), dTrecup,
            np.array([dTrad,dPgen])
        ))

        dUcore = float(core["core_energy_storage_rate_W"])
        dUrecup = float(self.recup_capacity_segment*np.sum(dTrecup))
        dUrad = float(self.radiator_capacity*dTrad)
        dEshaft = float(p["shaft_inertia_kg_m2"]*omega*domega)
        Pgen_loss = Pgen_mech-Pgen
        qcore = float(core["coolant_enthalpy_flow_W"])
        qrad_gas = float(rad["q_gas_W"])
        qrad_space = float(rad["q_radiated_W"])
        Pcomp = float(comp["power_W"])
        Pturb = float(turb["power_W"])

        cycle_gas_residual = (
            qcore+Pcomp-Pturb-qrad_gas-dUrecup
        )
        whole_plant_residual = (
            core["fission_power_W"]-qrad_space-Pgen-Pmech_loss-Pgen_loss
            -dUcore-dUrecup-dUrad-dEshaft
        )
        diagnostics = dict(core)
        diagnostics.update({
            "cycle_mass_flow_kg_s":mdot,
            "quasi_steady_flow_closure":mass_flow_kg_s is None,
            "compressor_inlet_temperature_K":rad["T1_K"],
            "compressor_inlet_pressure_MPa":p["compressor_inlet_pressure_MPa"],
            "compressor_outlet_temperature_K":comp["T2_K"],
            "compressor_outlet_pressure_MPa":comp["P2_MPa"],
            "compressor_pressure_ratio":comp["pressure_ratio"],
            "compressor_power_W":Pcomp,
            "compressor_map_temperature_ratio":comp["map_temperature_ratio"],
            "compressor_actual_temperature_ratio":comp["actual_temperature_ratio"],
            "compressor_map_x":comp["map_x"],"compressor_map_y":comp["map_y"],
            "compressor_map_in_domain":comp["map_in_domain"],
            "turbine_inlet_temperature_K":T4,
            "turbine_inlet_pressure_MPa":P4,
            "turbine_outlet_temperature_K":turb["T5_K"],
            "turbine_outlet_pressure_MPa":turb["P5_MPa"],
            "turbine_pressure_ratio":turb["pressure_ratio"],
            "turbine_power_W":Pturb,
            "turbine_map_temperature_ratio":turb["map_temperature_ratio"],
            "turbine_actual_temperature_ratio":turb["actual_temperature_ratio"],
            "turbine_map_x":turb["map_x"],"turbine_map_y":turb["map_y"],
            "turbine_map_in_domain":turb["map_in_domain"],
            "recuperator_cold_outlet_temperature_K":rec["T3_K"],
            "recuperator_hot_outlet_temperature_K":rec["T6_K"],
            "recuperator_cold_heat_W":rec["q_cold_W"],
            "recuperator_hot_heat_W":rec["q_hot_W"],
            "recuperator_wall_energy_residual_W":rec["wall_energy_residual_W"],
            "recuperator_gas_side_solve_ok":rec["gas_side_solve_ok"],
            "radiator_gas_outlet_temperature_K":rad["T1_K"],
            "radiator_gas_heat_W":qrad_gas,
            "radiator_radiation_W":qrad_space,
            "radiator_wall_energy_residual_W":rad["wall_energy_residual_W"],
            "radiator_gas_side_solve_ok":rad["gas_side_solve_ok"],
            "shaft_gross_power_W":Pshaft_gross,
            "shaft_mechanical_loss_W":Pmech_loss,
            "shaft_net_power_W":Pshaft_net,
            "shaft_speed_rad_s":omega,
            "generator_command_W":Pgen_command,
            "generator_power_W":Pgen,
            "generator_mechanical_power_W":Pgen_mech,
            "generator_loss_W":Pgen_loss,
            "shaft_energy_residual_W":dEshaft-(Pshaft_net-Pgen_mech),
            "cycle_pressure_closure_residual_MPa":(
                rad["P1_pressure_predicted_MPa"]-p["compressor_inlet_pressure_MPa"]
            ),
            "cycle_gas_energy_residual_W":cycle_gas_residual,
            "whole_plant_energy_residual_W":whole_plant_residual,
            "plant_energy_storage_rate_W":dUcore+dUrecup+dUrad+dEshaft,
            "algebraic_cycle_iteration_converged":cycle["algebraic_iteration_converged"],
            "stage5_map_status":"C30_SOURCE_MAP_WITH_LI_TABLE1_FLOW_NORMALIZATION_CALIBRATION",
            "stage5_physical_validation":False,
        })
        return dy, diagnostics

    def rhs(self, t, y):
        return self.derivatives(t,y)[0]


def run_stage5_verification():
    """Integrated software and conservation checks around the Li rated point."""
    from scipy.integrate import solve_ivp
    plant = CoupledDynamicPlantModel()
    y0 = plant.initial_state()
    dy0, d0 = plant.derivatives(0.0,y0)

    # Separate calibration-reproduction check at Li Table 1's calculated
    # cycle state. It is not independent validation and is not the Stage-5
    # transient initial state.
    li_ref = plant._cycle_state(
        plant.parameters["shaft_speed_reference_rad_s"],
        None, 1111.7, LI_TABLE1_RECUPERATOR_WALL_PROFILE_K,
        LI_TABLE1_RADIATOR_WALL_TEMPERATURE_K,
        plant.parameters["space_temperature_K"]
    )
    li_c, li_t, li_r, li_rad = (
        li_ref["compressor"],li_ref["turbine"],
        li_ref["recuperator"],li_ref["radiator"]
    )
    li_table1_reconstruction = bool(
        abs(li_ref["mass_flow_kg_s"]-3.31)/3.31 < 0.005
        and abs(li_c["pressure_ratio"]-(2.79/1.50)) < 0.01
        and abs(li_t["pressure_ratio"]-(2.74/1.51)) < 0.01
        and abs(li_c["T2_K"]-427.4) < 1.0
        and abs(li_t["T5_K"]-887.8) < 1.0
        and abs(li_r["T3_K"]-877.6) < 1.0
        and abs(li_r["T6_K"]-418.5) < 1.0
        and abs(li_rad["T1_K"]-304.8) < 1.0
    )

    finite = bool(np.all(np.isfinite(dy0)) and
                  all(math.isfinite(v) for v in d0.values()
                      if isinstance(v,(int,float,np.floating))))
    sol = solve_ivp(
        plant.rhs,(0.0,1.0),y0,method="BDF",
        rtol=1e-4,atol=1e-7,max_step=0.05
    )
    transient = bool(sol.success and np.all(np.isfinite(sol.y)) and
                     np.min(sol.y[7:12])>0.0 and
                     np.min(sol.y[12])>0.0 and
                     np.min(sol.y[13:17])>0.0)

    # Targeted perturbations: reactor reactivity, flow, generator load, sink.
    dy_reactivity, d_reactivity = plant.derivatives(0.0,y0,external_reactivity=1.0e-4)
    dy_power, d_power = plant.derivatives(
        0.0,y0,fission_power_multiplier=1.05
    )
    dy_flow, d_flow = plant.derivatives(
        0.0,y0,mass_flow_kg_s=1.05*plant.parameters["mass_flow_kg_s"]
    )
    dy_load, d_load = plant.derivatives(
        0.0,y0,generator_load_W=1.10*plant.parameters["generator_load_W"]
    )
    dy_sink, d_sink = plant.derivatives(
        0.0,y0,space_temperature_K=plant.parameters["space_temperature_K"]+10.0
    )
    perturbations_finite = all(
        np.all(np.isfinite(v)) for v in (
            dy_reactivity,dy_power,dy_flow,dy_load,dy_sink
        )
    )
    mass_flow_response = (
        abs(d_flow["compressor_pressure_ratio"]-d0["compressor_pressure_ratio"])>1e-8
        or abs(d_flow["turbine_pressure_ratio"]-d0["turbine_pressure_ratio"])>1e-8
    )
    load_response = bool(
        dy_load[17]>0.0
        and d_load["generator_command_W"]>d0["generator_command_W"]
    )
    sink_response = bool(
        d_sink["radiator_radiation_W"]<d0["radiator_radiation_W"]-1e-6
    )
    reactivity_response = bool(dy_reactivity[0]>dy0[0])
    power_step_response = bool(
        d_power["fission_power_W"]>d0["fission_power_W"]
        and np.all(np.isfinite(dy_power))
    )
    flow_response_finite = bool(np.all(np.isfinite(dy_flow)))

    residuals = {
        "core":abs(float(d0["whole_core_energy_residual_W"])),
        "recuperator":abs(float(d0["recuperator_wall_energy_residual_W"])),
        "radiator":abs(float(d0["radiator_wall_energy_residual_W"])),
        "shaft":abs(float(d0["shaft_energy_residual_W"])),
        "cycle_gas":abs(float(d0["cycle_gas_energy_residual_W"])),
        "whole_plant":abs(float(d0["whole_plant_energy_residual_W"])),
    }
    conservation = (
        residuals["core"]<1e-3
        and residuals["recuperator"]<1e-3
        and residuals["radiator"]<1e-3
        and residuals["shaft"]<1e-3
        and residuals["cycle_gas"]<1.0
        and residuals["whole_plant"]<1.0
    )
    map_valid = bool(d0["compressor_map_in_domain"] and
                     d0["turbine_map_in_domain"])
    return {
        "stage5_finite_derivatives":finite,
        "stage5_initial_coolant_node_balance":bool(abs(float(dy0[11]))<1e-5),
        "stage5_transient_integration":transient,
        "stage5_component_maps_in_domain":map_valid,
        "stage5_quasi_steady_flow_pressure_closure":bool(
            d0["quasi_steady_flow_closure"]
            and abs(d0["cycle_pressure_closure_residual_MPa"])<1e-6
        ),
        "stage5_Li_table1_reference_reconstruction":li_table1_reconstruction,
        "stage5_Li_table1_reconstructed_mass_flow_kg_s":float(
            li_ref["mass_flow_kg_s"]
        ),
        "stage5_Li_table1_reconstructed_T1_K":float(li_rad["T1_K"]),
        "stage5_Li_table1_reconstructed_T2_K":float(li_c["T2_K"]),
        "stage5_Li_table1_reconstructed_T3_K":float(li_r["T3_K"]),
        "stage5_Li_table1_reconstructed_T5_K":float(li_t["T5_K"]),
        "stage5_Li_table1_reconstructed_T6_K":float(li_r["T6_K"]),
        "stage5_algebraic_cycle_converged":bool(
            d0["algebraic_cycle_iteration_converged"]
        ),
        "stage5_recuperator_gas_wall_coupling":bool(
            d0["recuperator_gas_side_solve_ok"] and
            residuals["recuperator"]<1e-3
        ),
        "stage5_radiator_gas_wall_radiation_balance":bool(
            d0["radiator_gas_side_solve_ok"] and residuals["radiator"]<1e-3
        ),
        "stage5_shaft_generator_energy_balance":residuals["shaft"]<1e-3,
        "stage5_complete_energy_conservation":conservation,
        "stage5_perturbation_tests_finite":perturbations_finite,
        "stage5_reactivity_response":reactivity_response,
        "stage5_reactor_power_step_response":power_step_response,
        "stage5_flow_response_finite":flow_response_finite,
        "stage5_mass_flow_map_response":bool(mass_flow_response),
        "stage5_generator_load_response":bool(load_response),
        "stage5_radiator_boundary_response":bool(sink_response),
        "stage5_pressure_loop_closure_MPa":float(
            d0["cycle_pressure_closure_residual_MPa"]
        ),
        "stage5_core_energy_residual_W":residuals["core"],
        "stage5_recuperator_energy_residual_W":residuals["recuperator"],
        "stage5_radiator_energy_residual_W":residuals["radiator"],
        "stage5_shaft_energy_residual_W":residuals["shaft"],
        "stage5_cycle_gas_energy_residual_W":residuals["cycle_gas"],
        "stage5_whole_plant_energy_residual_W":residuals["whole_plant"],
        "stage5_initial_mass_flow_kg_s":float(d0["cycle_mass_flow_kg_s"]),
        "stage5_initial_core_storage_rate_W":float(d0["core_energy_storage_rate_W"]),
        "stage5_initial_compressor_power_W":float(d0["compressor_power_W"]),
        "stage5_initial_turbine_power_W":float(d0["turbine_power_W"]),
        "stage5_initial_core_heat_W":float(d0["coolant_enthalpy_flow_W"]),
        "stage5_initial_radiator_rejection_W":float(d0["radiator_radiation_W"]),
        "stage5_final_shaft_speed_rad_s":float(sol.y[12,-1]) if sol.success else None,
        "stage5_final_generator_power_W":float(sol.y[17,-1]) if sol.success else None,
        "stage5_final_radiator_temperature_K":float(sol.y[16,-1]) if sol.success else None,
        "stage5_all_software_checks_pass":bool(
            finite and transient and map_valid and conservation
            and abs(float(dy0[11]))<1e-5
            and d0["quasi_steady_flow_closure"]
            and abs(d0["cycle_pressure_closure_residual_MPa"])<1e-6
            and li_table1_reconstruction
            and d0["algebraic_cycle_iteration_converged"]
            and perturbations_finite and reactivity_response
            and power_step_response and flow_response_finite and mass_flow_response
            and load_response and sink_response
            and d0["recuperator_gas_side_solve_ok"]
            and d0["radiator_gas_side_solve_ok"]
        ),
        "stage5_physical_validation":False,
    }


# ============================================================
# Standalone equilibrium check
# ============================================================

if __name__ == "__main__":

    model = (
        MasterCoupledReferenceModel()
    )


    y0 = (
        model.reference_state()
    )


    dy0 = (
        model.derivatives(
            0.0,
            y0
        )
    )


    print("=" * 90)
    print("MASTER COUPLED He-Xe REFERENCE MODEL CHECK")
    print("=" * 90)


    print("\nDERIVED RATED EQUILIBRIUM")

    print(
        f"Fission power              : "
        f"{FISSION_POWER_REF / 1000:.3f} kW"
    )

    print(
        f"Heat to He-Xe              : "
        f"{CORE_HEAT_TO_GAS_REF / 1000:.3f} kW"
    )

    print(
        f"Core inlet T               : "
        f"{T_CORE_IN_REF:.3f} K"
    )

    print(
        f"Core outlet T              : "
        f"{T_CORE_OUT_REF:.3f} K"
    )

    print(
        f"Core bulk T                : "
        f"{T_BULK_REF:.3f} K"
    )

    print(
        f"Average fuel T             : "
        f"{T_FUEL_REF:.3f} K"
    )

    print(
        f"Reference block T          : "
        f"{T_BLOCK_REF:.3f} K"
    )


    print("\nTHERMAL MODEL")

    print(
        f"Fuel mass                  : "
        f"{FUEL_MASS:.3f} kg"
    )

    print(
        f"Block volume               : "
        f"{BLOCK_VOLUME:.8f} m3"
    )

    print(
        f"Block mass                 : "
        f"{BLOCK_MASS:.3f} kg"
    )

    print(
        f"Coolant volume             : "
        f"{COOLANT_VOLUME:.8f} m3"
    )

    print(
        f"Coolant inventory          : "
        f"{COOLANT_MASS_REF:.6f} kg"
    )

    print(
        f"Raw NuHeXSys-type UA       : "
        f"{UA_RAW_REF:.3f} W/K"
    )

    print(
        f"Required rated UA          : "
        f"{UA_REQUIRED_REF:.3f} W/K"
    )

    print(
        f"HT correction factor       : "
        f"{HEAT_TRANSFER_SCALE:.6f}"
    )


    print("\nEQUILIBRIUM DERIVATIVES")

    print(
        f"dP/dt                      : "
        f"{dy0[0]:.12e}"
    )

    print(
        f"max |dCi/dt|               : "
        f"{np.max(np.abs(dy0[1:7])):.12e}"
    )

    print(
        f"dTfuel/dt                  : "
        f"{dy0[7]:.12e} K/s"
    )

    print(
        f"dTblock/dt                 : "
        f"{dy0[8]:.12e} K/s"
    )

    print(
        f"dTbulk/dt                  : "
        f"{dy0[9]:.12e} K/s"
    )


    equilibrium_pass = (
        np.max(
            np.abs(
                dy0
            )
        ) < 1.0e-7
    )


    print("\nSTATUS")

    print(
        "Point kinetics              : COUPLED"
    )

    print(
        "Fuel thermal dynamics      : COUPLED"
    )

    print(
        "Block thermal dynamics     : COUPLED"
    )

    print(
        "Core coolant dynamics      : COUPLED"
    )

    print(
        "Brayton thermal feedback   : COUPLED"
    )

    print(
        "Rated equilibrium          : "
        + (
            "PASS"
            if equilibrium_pass
            else "FAIL"
        )
    )

    print(
        "Master reference model     : EXECUTABLE BASELINE; NOT CONTROL-READY"
    )
    print("\nSOURCE-BOUNDARY AUDIT (explicit grey-box discrepancy)")
    print(f"Fission source              : {FISSION_POWER_REF/1000:.3f} kW")
    print(f"Model-assigned core heat    : {CORE_HEAT_TO_GAS_REF/1000:.3f} kW")
    print(f"Unallocated boundary term  : {UNACCOUNTED_SOURCE_BOUNDARY_REF/1000:.3f} kW")
    print("Model discrepancy           : EXPLICIT GREY-BOX TERM; NOT A PHYSICAL LOSS")
    print(f"Nominal discrepancy         : {MODEL_FORM_DISCREPANCY_REF/1000:.3f} kW")
    print("Physical origin             : UNRESOLVED; not independently identified")
    path_audit = radial_thermal_path_audit()
    print("\nRADIAL HEAT-PATH AUDIT (conditional mean-fuel approximation)")
    print(f"Fuel internal ΔT            : {path_audit['fuel_internal_deltaT_at_rated_K']:.3f} K")
    print(f"Available ΔT for other paths: {path_audit['available_for_other_paths_deltaT_K']:.3f} K")
    print(f"Min convection multiplier   : {path_audit['minimum_h_multiplier_without_gap_cladding']:.6f}")
    print(f"Legacy convection multiplier: {HEAT_TRANSFER_SCALE:.6f}")
    print(f"Legacy path feasible        : {path_audit['optimistic_topology_feasible']}")

    result_rg = real_gas_cycle_diagnostic()
    print("\nREAL-GAS COMPONENT DIAGNOSTIC (separate from production baseline)")
    print(f"Core outlet                 : {result_rg['T_turb_in_K']:.3f} K")
    print(f"Compressor power            : {result_rg['w_comp_W']/1000:.3f} kW")
    print(f"Turbine power               : {result_rg['w_turb_W']/1000:.3f} kW")
    print(f"Net shaft power             : {result_rg['shaft_net_W']/1000:.3f} kW")
    print(f"Recuperator transfer        : {result_rg['q_recup_W']/1000:.3f} kW")
    print(f"Cooler rejection            : {result_rg['q_cooler_W']/1000:.3f} kW")
    print(f"Brayton energy residual     : {result_rg['cycle_closure_residual_W']:.6e} W")
    print("STATUS                      : DIAGNOSTIC ONLY; NOT CONTROL-READY")

    rom_results = run_rom_verification()
    print("\\nREDUCED-ORDER MODEL VERIFICATION")
    for key in (
        "finite_initial_derivatives",
        "whole_core_energy_identity",
        "scenario_energy_identity",
        "conductance_monotonicity",
        "short_transient_integration",
        "all_software_checks_pass",
    ):
        print(f"{key:38s}: {rom_results[key]}")
    print(f"Whole-core energy identity residual : "
          f"{rom_results['whole_core_energy_identity_residual_W']:.6e} W")
    print(f"Transient energy identity max       : "
          f"{rom_results['trajectory_energy_identity_max_residual_W']:.6e} W")
    print(f"Parameter-scenario energy max       : "
          f"{rom_results['scenario_energy_identity_max_residual_W']:.6e} W")
    print(f"ROM initial fission source          : "
          f"{rom_results['initial_fission_power_W']/1000:.3f} kW")
    print(f"ROM initial coolant enthalpy flow   : "
          f"{rom_results['initial_coolant_enthalpy_flow_W']/1000:.3f} kW")
    print(f"ROM reference Brayton net shaft     : "
          f"{rom_results['brayton_reference_net_shaft_power_W']/1000:.3f} kW")
    print(f"ROM Brayton closure residual        : "
          f"{rom_results['brayton_energy_closure_residual_W']:.6e} W")
    print(f"Fuel-coolant heat low/high G        : "
          f"{rom_results['fuel_coolant_heat_low_conductance_W']/1000:.3f} / "
          f"{rom_results['fuel_coolant_heat_high_conductance_W']/1000:.3f} kW")
    print(f"ROM final fuel temperature          : "
          f"{rom_results['transient_final_fuel_temperature_K']:.3f} K")
    print(f"ROM final coolant temperature       : "
          f"{rom_results['transient_final_coolant_temperature_K']:.3f} K")
    print("ROM physical validation              : NOT ESTABLISHED")
    print("ROM parameter status                 : SCREENING SCENARIO; NOT MATERIAL IDENTIFICATION")

    stage5_results = run_stage5_verification()
    print("\\nSTAGE 5 INTEGRATED DYNAMIC PLANT VERIFICATION")
    for key in (
        "stage5_finite_derivatives",
        "stage5_initial_coolant_node_balance",
        "stage5_transient_integration",
        "stage5_component_maps_in_domain",
        "stage5_quasi_steady_flow_pressure_closure",
        "stage5_Li_table1_reference_reconstruction",
        "stage5_algebraic_cycle_converged",
        "stage5_recuperator_gas_wall_coupling",
        "stage5_radiator_gas_wall_radiation_balance",
        "stage5_shaft_generator_energy_balance",
        "stage5_complete_energy_conservation",
        "stage5_perturbation_tests_finite",
        "stage5_reactivity_response",
        "stage5_reactor_power_step_response",
        "stage5_flow_response_finite",
        "stage5_mass_flow_map_response",
        "stage5_generator_load_response",
        "stage5_radiator_boundary_response",
        "stage5_all_software_checks_pass",
    ):
        print(f"{key:48s}: {stage5_results[key]}")
    print(f"Stage 5 Li Table 1 reconstructed flow        : "
          f"{stage5_results['stage5_Li_table1_reconstructed_mass_flow_kg_s']:.4f} kg/s")
    print(f"Stage 5 Li Table 1 reconstructed T1/T2/T3     : "
          f"{stage5_results['stage5_Li_table1_reconstructed_T1_K']:.2f} / "
          f"{stage5_results['stage5_Li_table1_reconstructed_T2_K']:.2f} / "
          f"{stage5_results['stage5_Li_table1_reconstructed_T3_K']:.2f} K")
    print(f"Stage 5 Li Table 1 reconstructed T5/T6        : "
          f"{stage5_results['stage5_Li_table1_reconstructed_T5_K']:.2f} / "
          f"{stage5_results['stage5_Li_table1_reconstructed_T6_K']:.2f} K")
    print(f"Stage 5 cycle pressure closure residual       : "
          f"{stage5_results['stage5_pressure_loop_closure_MPa']:.6e} MPa")
    for label, key in (
        ("Core energy residual", "stage5_core_energy_residual_W"),
        ("Recuperator energy residual", "stage5_recuperator_energy_residual_W"),
        ("Radiator energy residual", "stage5_radiator_energy_residual_W"),
        ("Shaft energy residual", "stage5_shaft_energy_residual_W"),
        ("Cycle gas energy residual", "stage5_cycle_gas_energy_residual_W"),
        ("Whole-plant energy residual", "stage5_whole_plant_energy_residual_W"),
    ):
        print(f"Stage 5 {label:36s}: {stage5_results[key]:.6e} W")
    print(f"Stage 5 transient initial mass flow          : "
          f"{stage5_results['stage5_initial_mass_flow_kg_s']:.4f} kg/s")
    print(f"Stage 5 transient initial core storage rate  : "
          f"{stage5_results['stage5_initial_core_storage_rate_W']/1000:.3f} kW")
    print(f"Stage 5 compressor power                    : "
          f"{stage5_results['stage5_initial_compressor_power_W']/1000:.3f} kW")
    print(f"Stage 5 turbine power                       : "
          f"{stage5_results['stage5_initial_turbine_power_W']/1000:.3f} kW")
    print(f"Stage 5 core heat transfer                  : "
          f"{stage5_results['stage5_initial_core_heat_W']/1000:.3f} kW")
    print(f"Stage 5 radiator rejection                  : "
          f"{stage5_results['stage5_initial_radiator_rejection_W']/1000:.3f} kW")
    print(f"Stage 5 final shaft speed                   : "
          f"{stage5_results['stage5_final_shaft_speed_rad_s']:.3f} rad/s")
    print(f"Stage 5 final generator output              : "
          f"{stage5_results['stage5_final_generator_power_W']/1000:.3f} kW")
    print(f"Stage 5 final radiator temperature          : "
          f"{stage5_results['stage5_final_radiator_temperature_K']:.3f} K")
    print("Stage 5 physical validation                 : NOT ESTABLISHED")
