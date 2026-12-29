# ============================================================
# He-Xe Thermophysical Property Module
# Version 1: Ideal-gas baseline
#
# IMPORTANT:
# This is NOT the final non-ideal property model.
# It provides a clean interface that will later be replaced
# with the published virial / dense-gas correlations.
# ============================================================


R_UNIVERSAL = 8.314462618       # J/(mol.K)

MOLAR_MASS_HE = 4.0026          # g/mol
MOLAR_MASS_XE = 131.293         # g/mol

DEFAULT_MOLAR_MASS = 40.0       # g/mol


def xenon_mole_fraction(molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """
    Calculate xenon mole fraction from desired mixture molar mass.
    """
    return (
        molar_mass_g_mol - MOLAR_MASS_HE
    ) / (
        MOLAR_MASS_XE - MOLAR_MASS_HE
    )


def helium_mole_fraction(molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """
    Calculate helium mole fraction.
    """
    return 1.0 - xenon_mole_fraction(molar_mass_g_mol)


def specific_gas_constant(molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """
    Mixture-specific gas constant, J/(kg.K).
    """
    molar_mass_kg_mol = molar_mass_g_mol / 1000.0

    return R_UNIVERSAL / molar_mass_kg_mol


def ideal_gamma():
    """
    Ideal monatomic-gas specific heat ratio.
    """
    return 5.0 / 3.0


def ideal_cp(molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """
    Ideal-gas cp, J/(kg.K).
    """
    R = specific_gas_constant(molar_mass_g_mol)
    gamma = ideal_gamma()

    return gamma * R / (gamma - 1.0)


def ideal_cv(molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """
    Ideal-gas cv, J/(kg.K).
    """
    R = specific_gas_constant(molar_mass_g_mol)

    return ideal_cp(molar_mass_g_mol) - R


def ideal_density(
    temperature_K,
    pressure_MPa,
    molar_mass_g_mol=DEFAULT_MOLAR_MASS
):
    """
    Ideal-gas density, kg/m^3.
    """

    pressure_Pa = pressure_MPa * 1.0e6

    R = specific_gas_constant(molar_mass_g_mol)

    return pressure_Pa / (R * temperature_K)


def check_ideal_gas_range(temperature_K, pressure_MPa):
    """
    Flag conditions where the ideal-gas baseline should
    not be relied upon as the final model.
    """

    warnings = []

    if temperature_K < 400.0:
        warnings.append(
            "Temperature below 400 K."
        )

    if pressure_MPa > 2.0:
        warnings.append(
            "Pressure above 2 MPa."
        )

    return warnings
# ============================================================
# Pure-gas virial coefficients
# ============================================================

import math
from scipy.optimize import brentq

# Xenon critical properties
# Tournier & El-Genk reference values
XE_CRITICAL_TEMPERATURE_K = 289.7
XE_CRITICAL_PRESSURE_PA = 5.84e6


def helium_second_virial(temperature_K):
    """
    Second virial coefficient of helium.

    Returns
    -------
    B_He : m^3/mol
    """

    B_cm3_mol = (
        8.4
        - 0.0018 * temperature_K
        + 115.835 / math.sqrt(temperature_K)
        - 835.0 / temperature_K
    )

    return B_cm3_mol * 1.0e-6


def helium_third_virial(temperature_K):
    """
    Third virial coefficient of helium.

    Neglected in the adopted He-Xe property formulation.
    This does NOT mean the physical value is exactly zero.
    """

    return 0.0


def xenon_characteristic_molar_volume():
    """
    Xenon characteristic molar volume V* = R*Tcr/Pcr.

    Returns
    -------
    V_star : m^3/mol
    """

    return (
        R_UNIVERSAL
        * XE_CRITICAL_TEMPERATURE_K
        / XE_CRITICAL_PRESSURE_PA
    )


def xenon_second_virial(temperature_K):
    """
    Second virial coefficient of xenon.

    Returns
    -------
    B_Xe : m^3/mol
    """

    theta = (
        temperature_K
        / XE_CRITICAL_TEMPERATURE_K
    )

    V_star = xenon_characteristic_molar_volume()

    reduced_B = (
        -102.6
        + (
            102.732
            - 0.001 * theta
            - 0.44 / theta**1.22
        )
        * math.tanh(
            4.5 * math.sqrt(theta)
        )
    )

    return V_star * reduced_B


def xenon_third_virial(temperature_K):
    """
    Third virial coefficient of xenon.

    Returns
    -------
    C_Xe : m^6/mol^2
    """

    theta = (
        temperature_K
        / XE_CRITICAL_TEMPERATURE_K
    )

    V_star = xenon_characteristic_molar_volume()

    reduced_C = (
        0.0757
        + (
            -0.0862
            - 3.6e-5 * theta
            + 0.0237 / theta**0.059
        )
        * math.tanh(
            0.84 * theta
        )
    )

    return V_star**2 * reduced_C
# ============================================================
# Binary He-Xe mixture virial coefficients
# ============================================================

def mixture_second_virial(
    temperature_K,
    x_he,
    B_he_xe
):
    """
    Second virial coefficient of a He-Xe mixture.

    Parameters
    ----------
    temperature_K : float
        Temperature in K.

    x_he : float
        Helium mole fraction.

    B_he_xe : float
        He-Xe cross second virial coefficient B12,
        in m^3/mol.

    Returns
    -------
    B_mix : float
        Mixture second virial coefficient, m^3/mol.
    """

    x_xe = 1.0 - x_he

    B_he = helium_second_virial(temperature_K)
    B_xe = xenon_second_virial(temperature_K)

    B_mix = (
        x_he**2 * B_he
        + 2.0 * x_he * x_xe * B_he_xe
        + x_xe**2 * B_xe
    )

    return B_mix


def mixture_third_virial(
    temperature_K,
    x_he
):
    """
    Third virial coefficient of a He-Xe mixture.

    Helium third virial coefficient is neglected
    in the adopted formulation.

    Returns
    -------
    C_mix : float
        Mixture third virial coefficient, m^6/mol^2.
    """

    x_xe = 1.0 - x_he

    C_he = helium_third_virial(temperature_K)
    C_xe = xenon_third_virial(temperature_K)

    # Cross terms from Tournier mixing rules
    C_112 = (
        (C_he**2 * C_xe) ** (1.0 / 3.0)
        if C_he != 0.0 else 0.0
    )

    C_122 = (
        (C_he * C_xe**2) ** (1.0 / 3.0)
        if C_he != 0.0 else 0.0
    )

    C_mix = (
        x_he**3 * C_he
        + 3.0 * x_he**2 * x_xe * C_112
        + 3.0 * x_he * x_xe**2 * C_122
        + x_xe**3 * C_xe
    )

    return C_mix
# ============================================================
# Reusable virial EOS solver
# ============================================================

def virial_pressure_from_molar_density(
    molar_density,
    temperature_K,
    B,
    C
):
    """
    Calculate pressure from the third-order virial EOS.

    Parameters
    ----------
    molar_density : mol/m^3
    temperature_K : K
    B : m^3/mol
    C : m^6/mol^2

    Returns
    -------
    pressure : Pa
    """

    return (
        R_UNIVERSAL
        * temperature_K
        * (
            molar_density
            + B * molar_density**2
            + C * molar_density**3
        )
    )


def virial_density_from_coefficients(
    temperature_K,
    pressure_MPa,
    B,
    C,
    molar_mass_g_mol=DEFAULT_MOLAR_MASS
):
    """
    Solve the virial EOS for mass density.

    Returns
    -------
    density : kg/m^3
    """

    pressure_Pa = pressure_MPa * 1.0e6

    molar_mass_kg_mol = (
        molar_mass_g_mol / 1000.0
    )

    ideal_molar_density = (
        pressure_Pa
        / (
            R_UNIVERSAL
            * temperature_K
        )
    )

    def residual(molar_density):

        return (
            virial_pressure_from_molar_density(
                molar_density,
                temperature_K,
                B,
                C
            )
            - pressure_Pa
        )

    molar_density = brentq(
        residual,
        1.0e-12,
        20.0 * ideal_molar_density
    )

    mass_density = (
        molar_density
        * molar_mass_kg_mol
    )

    return mass_density


def compressibility_factor(
    mass_density,
    temperature_K,
    pressure_MPa,
    molar_mass_g_mol=DEFAULT_MOLAR_MASS
):
    """
    Calculate compressibility factor Z = P/(rho_m R T).
    """

    pressure_Pa = pressure_MPa * 1.0e6

    molar_mass_kg_mol = (
        molar_mass_g_mol / 1000.0
    )

    molar_density = (
        mass_density
        / molar_mass_kg_mol
    )

    Z = (
        pressure_Pa
        / (
            molar_density
            * R_UNIVERSAL
            * temperature_K
        )
    )

    return Z
# ============================================================
# Embedded He-Xe interaction parameters (carried forward from previous EOS audit)
# IMPORTANT PROVENANCE GATE: the supplied El-Genk & Tournier 2008
# Energy Conversion and Management article has 10 PDF pages and contains
# no Table 5 with these numbers. Do NOT cite that paper as their source.
# Original coefficient publication/equation table remains to be checked.
# ============================================================
HEXE_V12_STAR_CM3_MOL = 289.40
HEXE_V12_STAR_M3_MOL = HEXE_V12_STAR_CM3_MOL * 1.0e-6
HEXE_T12_STAR_K = 26.0


# ============================================================
# He-Xe cross second virial coefficient
# Virial cross-interaction correlation from previously audited implementation.
# Eq. numbers (13, 23) do NOT refer to the supplied 2008 ECM article.
# ============================================================

def hexe_cross_second_virial(
    temperature_K,
    V12_star_m3_mol=HEXE_V12_STAR_M3_MOL,
    T12_star_K=HEXE_T12_STAR_K
):
    """
    He-Xe cross second virial coefficient B12.

    Parameters
    ----------
    temperature_K : float
        Gas temperature, K.

    V12_star_m3_mol : float
        Fitted characteristic molar volume, m^3/mol.

    T12_star_K : float
        Fitted characteristic temperature, K.

    Returns
    -------
    B12 : float
        Cross second virial coefficient, m^3/mol.

    Notes
    -----
    For He-Xe, V12* and T12* must be fitted/validated
    interaction parameters. They must not be guessed from
    ordinary heavy-noble-gas mixing rules.
    """

    if temperature_K <= 0.0:
        raise ValueError("temperature_K must be positive.")
    if V12_star_m3_mol is None or T12_star_K is None:
        raise ValueError(
            "He-Xe B12 requires specified V12* and T12* parameters."
        )
    if V12_star_m3_mol <= 0.0 or T12_star_K <= 0.0:
        raise ValueError("V12* and T12* must be positive.")

    # Equation (23): B12 = V12* W_B(T / T12*).
    # Preserve the full W_B correlation from Equation (13), including
    # the -0.44 / theta**1.22 term. The previous implementation omitted it.
    theta12 = temperature_K / T12_star_K

    reduced_B12 = (
        -102.6
        + (
            102.732
            - 0.001 * theta12
            - 0.44 / theta12**1.22
        )
        * math.tanh(
            4.5 * math.sqrt(theta12)
        )
    )

    return V12_star_m3_mol * reduced_B12
# ============================================================
# Unified He-Xe density interface
# ============================================================

def hexe_density(
    temperature_K,
    pressure_MPa,
    model="ideal",
    molar_mass_g_mol=DEFAULT_MOLAR_MASS,
    V12_star_m3_mol=HEXE_V12_STAR_M3_MOL,
    T12_star_K=HEXE_T12_STAR_K
):
    """
    Unified density function for He-Xe.

    model = "ideal"
        Uses ideal-gas EOS. Suitable only as a baseline.

    model = "virial"
        Uses the non-ideal virial EOS.
        Requires explicit He-Xe interaction parameters; provenance is under review.
    """

    if model == "ideal":

        return ideal_density(
            temperature_K,
            pressure_MPa,
            molar_mass_g_mol
        )


    elif model == "virial":

        if (
            V12_star_m3_mol is None
            or T12_star_K is None
        ):
            raise ValueError(
                "Real-gas He-Xe density requires "
                "specified V12* and T12*."
            )

        x_he = helium_mole_fraction(
            molar_mass_g_mol
        )

        B12 = hexe_cross_second_virial(
            temperature_K,
            V12_star_m3_mol,
            T12_star_K
        )

        B_mix = mixture_second_virial(
            temperature_K,
            x_he,
            B12
        )

        C_mix = mixture_third_virial(
            temperature_K,
            x_he
        )

        return virial_density_from_coefficients(
            temperature_K,
            pressure_MPa,
            B_mix,
            C_mix,
            molar_mass_g_mol
        )


    else:

        raise ValueError(
            "model must be either 'ideal' or 'virial'"
        )
# ===========================================================================
# Paper 2: thermodynamically integrated caloric diagnostics, fixed composition
# Based on the virial EOS already defined above. The heat capacities, enthalpy,
# and entropy are model-derived, NOT independently verified caloric data.
# 2008 El-Genk/Tournier ECM paper describes system-level comparisons; it is NOT
# the source of the numerical B12 interaction parameter table. Source traceability
# for those parameters remains subject to the original coefficient publication.
# ===========================================================================

CALORIC_REFERENCE_T_K = 300.0
CALORIC_REFERENCE_P_MPA = 0.1


def _hexe_eos_coefficients(temperature_K, molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """B(T), C(T) for a fixed He-Xe molar composition (SI units)."""
    t = float(temperature_K)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError("Temperature must be positive and finite")
    mm = float(molar_mass_g_mol)
    if not MOLAR_MASS_HE <= mm <= MOLAR_MASS_XE:
        raise ValueError("Mixture molar mass must lie between He and Xe values")
    xhe = helium_mole_fraction(mm)
    return (mixture_second_virial(t, xhe, hexe_cross_second_virial(t)),
            mixture_third_virial(t, xhe))


def _five_point_diff(function, x, step):
    return (function(x - 2 * step) - 8 * function(x - step)
            + 8 * function(x + step) - function(x + 2 * step)) / (12 * step)


def _virial_state(T, pressure_MPa, molar_mass_g_mol):
    T, p = float(T), float(pressure_MPa)
    if not math.isfinite(p) or p <= 0.0:
        raise ValueError("Pressure must be positive and finite")
    b, c = _hexe_eos_coefficients(T, molar_mass_g_mol)
    rho = virial_density_from_coefficients(T, p, b, c, molar_mass_g_mol)
    n = rho / (molar_mass_g_mol / 1000.0)
    stiff = 1.0 + 2.0 * b * n + 3.0 * c * n * n
    if not math.isfinite(stiff) or stiff <= 0:
        raise ValueError("Nonpositive virial mechanical stability derivative")
    return n, b, c, stiff


def hexe_enthalpy(T, pressure_MPa, molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """Model-derived mass-specific enthalpy J/kg; reference h0(300 K)=0.

    Residual enthalpy is from a consistent third-order density virial EOS.
    This is NOT a separate experimental caloric validation.
    """
    T = float(T)
    n, b, c, _ = _virial_state(T, pressure_MPa, molar_mass_g_mol)
    dt = max(0.01, 2.0e-4 * T)
    bprime = _five_point_diff(lambda u: _hexe_eos_coefficients(u, molar_mass_g_mol)[0], T, dt)
    cprime = _five_point_diff(lambda u: _hexe_eos_coefficients(u, molar_mass_g_mol)[1], T, dt)
    h_res = R_UNIVERSAL * T * (n * (b - T * bprime)
                                  + n * n * (c - T * cprime / 2.0))
    h0 = 2.5 * R_UNIVERSAL * (T - CALORIC_REFERENCE_T_K)
    return (h0 + h_res) / (molar_mass_g_mol / 1000.0)


def hexe_entropy(T, pressure_MPa, molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """Model-derived specific entropy J/(kg K); arbitrary common reference.

    Ideal term is expressed at molar density using cv0, not cp0.
    Same composition and reference must be used for any s differences.
    """
    T = float(T)
    n, b, c, _ = _virial_state(T, pressure_MPa, molar_mass_g_mol)
    dt = max(0.01, 2.0e-4 * T)
    bprime = _five_point_diff(lambda u: _hexe_eos_coefficients(u, molar_mass_g_mol)[0], T, dt)
    cprime = _five_point_diff(lambda u: _hexe_eos_coefficients(u, molar_mass_g_mol)[1], T, dt)
    n0 = CALORIC_REFERENCE_P_MPA * 1e6 / (R_UNIVERSAL * CALORIC_REFERENCE_T_K)
    s0 = (1.5 * R_UNIVERSAL * math.log(T / CALORIC_REFERENCE_T_K)
          - R_UNIVERSAL * math.log(n / n0))
    sres = -R_UNIVERSAL * (n * (b + T * bprime)
                           + n * n * (c + T * cprime) / 2.0)
    return (s0 + sres) / (molar_mass_g_mol / 1000.0)


def hexe_thermodynamic_state(T, pressure_MPa, molar_mass_g_mol=DEFAULT_MOLAR_MASS):
    """State quantities, with transparent support labels and no validity overclaim."""
    T, p = float(T), float(pressure_MPa)
    n, b, c, stiff = _virial_state(T, p, molar_mass_g_mol)
    dt = max(0.02, 1e-4 * T)
    cp = _five_point_diff(lambda v: hexe_enthalpy(v, p, molar_mass_g_mol), T, dt)
    dpdt_n = _five_point_diff(lambda v:
        R_UNIVERSAL * v * (n + _hexe_eos_coefficients(v, molar_mass_g_mol)[0] * n*n
             + _hexe_eos_coefficients(v, molar_mass_g_mol)[1]*n*n*n), T, dt)
    dpdn = R_UNIVERSAL * T * stiff
    cp_minus_cv_molar = T * dpdt_n**2 / (n*n*dpdn)
    cv = cp - cp_minus_cv_molar / (molar_mass_g_mol/1000.0)
    if not (math.isfinite(cp) and math.isfinite(cv) and cp > cv > 0):
        raise ValueError("Nonphysical heat capacities for this state")
    xhe = helium_mole_fraction(molar_mass_g_mol)
    has_qiu_density_envelope = (313.11 <= T <= 773.49 and
        0.142 <= p <= 6.029 and 0.67 <= xhe <= 0.88)
    return {"temperature_K": T, "pressure_MPa": p,
            "molar_mass_g_mol": molar_mass_g_mol,
            "x_he": xhe, "density_kg_m3": n*molar_mass_g_mol/1000.,
            "Z": 1+b*n+c*n*n, "enthalpy_J_kg":hexe_enthalpy(T,p,molar_mass_g_mol),
            "entropy_J_kgK":hexe_entropy(T,p,molar_mass_g_mol),
            "cp_J_kgK":cp, "cv_J_kgK":cv, "gamma":cp/cv,
            "isentropic_compressibility_positive": bool(stiff>0),
            "within_Qiu_density_TP_composition_envelope": bool(has_qiu_density_envelope),
            "independent_caloric_validation":False,
            "status":"MODEL_DERIVED_DIAGNOSTIC_NOT_CONTROL_VALIDATED"}
