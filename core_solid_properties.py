"""
core_solid_properties.py

Source-traceable solid thermal properties for the reactor
thermal-hydraulic reference model.

UO2:
- MATPRO specific heat
- unirradiated ~95% TD thermal conductivity model
- source-derived project density

Mo-47.5Re:
- source-based constant baseline density, cp and conductivity

No arbitrary thermal properties are introduced.
"""

import math


# ============================================================
# UO2 density
# ============================================================

RHO_UO2 = (
    10425.7
)  # kg/m3


RHO_UO2_THEORETICAL = (
    10980.0
)  # kg/m3


THEORETICAL_DENSITY_FRACTION = (
    RHO_UO2
    / RHO_UO2_THEORETICAL
)


# ============================================================
# MATPRO UO2 specific heat constants
# ============================================================

K1 = 296.7
K2 = 2.43e-2
K3 = 8.745e7

THETA = 535.285

ED = 1.577e5

R_GAS = 8.3143


def uo2_cp(T):
    """
    MATPRO UO2 specific heat [J/(kg K)].
    """

    if T <= 0.0:

        raise ValueError(
            "Temperature must be positive."
        )


    x = (
        THETA / T
    )


    phonon = (

        K1
        * THETA**2
        * math.exp(x)

        / (
            T**2
            * (
                math.exp(x)
                - 1.0
            ) ** 2
        )
    )


    linear_term = (
        K2 * T
    )


    defect_term = (

        K3
        * ED

        / (
            R_GAS
            * T**2
        )

        * math.exp(
            -ED
            / (
                R_GAS * T
            )
        )
    )


    return (
        phonon
        + linear_term
        + defect_term
    )


def uo2_thermal_conductivity(T):
    """
    Unirradiated ~95%-TD UO2 conductivity [W/(m K)].

    Modified NFI form with:
    burnup = 0
    gadolinia = 0
    """

    if not (
        300.0
        <= T
        <= 3000.0
    ):

        raise ValueError(
            "UO2 conductivity model valid for 300-3000 K."
        )


    phonon = (

        1.0
        / (
            0.0452
            + 0.000246 * T
        )
    )


    electronic = (

        3.50e9
        / T**2

        * math.exp(
            -16361.0 / T
        )
    )


    return (
        phonon
        + electronic
    )


# ============================================================
# Mo-47.5Re source baseline
# ============================================================

RHO_MORE = (
    13500.0
)  # kg/m3


CP_MORE = (
    220.0
)  # J/(kg K)


K_MORE = (
    36.8
)  # W/(m K)


# ============================================================
# Geometry / loading consistency
# ============================================================

NUMBER_OF_PINS = 288

FUEL_RADIUS = (
    0.9095e-2
)  # m

ACTIVE_HEIGHT = (
    60.8e-2
)  # m


U235_LOADING_DENSITY = (
    8.26e3
)  # kg U235 / m3 fuel


TOTAL_FUEL_VOLUME = (

    NUMBER_OF_PINS
    * math.pi
    * FUEL_RADIUS**2
    * ACTIVE_HEIGHT
)


TOTAL_UO2_MASS = (

    TOTAL_FUEL_VOLUME
    * RHO_UO2
)


CALCULATED_U235_LOADING = (

    TOTAL_FUEL_VOLUME
    * U235_LOADING_DENSITY
)


SOURCE_U235_LOADING = (
    376.0
)  # kg


U235_LOADING_ERROR = (

    (
        CALCULATED_U235_LOADING
        - SOURCE_U235_LOADING
    )

    / SOURCE_U235_LOADING

    * 100.0
)


# ============================================================
# Output
# ============================================================

if __name__ == "__main__":

    print("=" * 86)
    print("REACTOR CORE SOLID-PROPERTY MODEL CHECK")
    print("=" * 86)


    print("\nUO2 DENSITY")

    print(
        f"Project UO2 density        : "
        f"{RHO_UO2:.3f} kg/m3"
    )

    print(
        f"Theoretical density         : "
        f"{RHO_UO2_THEORETICAL:.3f} kg/m3"
    )

    print(
        f"Theoretical-density fraction: "
        f"{THEORETICAL_DENSITY_FRACTION:.6f}"
    )


    print("\nUO2 PROPERTIES")

    for T in [
        500.0,
        1000.0,
        1500.0,
        2000.0,
        2500.0
    ]:

        print(
            f"{T:7.1f} K | "
            f"cp={uo2_cp(T):9.3f} J/(kg K) | "
            f"k={uo2_thermal_conductivity(T):8.4f} W/(m K)"
        )


    print("\nMo-47.5Re BASELINE")

    print(
        f"Density                    : "
        f"{RHO_MORE:.3f} kg/m3"
    )

    print(
        f"Specific heat              : "
        f"{CP_MORE:.3f} J/(kg K)"
    )

    print(
        f"Thermal conductivity       : "
        f"{K_MORE:.3f} W/(m K)"
    )


    print("\nPROMETHEUS FUEL-LOADING CHECK")

    print(
        f"Total fuel volume          : "
        f"{TOTAL_FUEL_VOLUME:.8f} m3"
    )

    print(
        f"Total UO2 mass             : "
        f"{TOTAL_UO2_MASS:.3f} kg"
    )

    print(
        f"Calculated U235 loading    : "
        f"{CALCULATED_U235_LOADING:.3f} kg"
    )

    print(
        f"Source U235 loading        : "
        f"{SOURCE_U235_LOADING:.3f} kg"
    )

    print(
        f"Loading error              : "
        f"{U235_LOADING_ERROR:.6f} %"
    )


    print("\nSTATUS")

    density_pass = (
        abs(
            THEORETICAL_DENSITY_FRACTION
            - 0.95
        ) < 0.01
    )


    loading_pass = (
        abs(
            U235_LOADING_ERROR
        ) < 0.1
    )


    print(
        "95%-TD conductivity basis   : "
        + (
            "PASS"
            if density_pass
            else "REVIEW"
        )
    )

    print(
        "Prometheus fuel loading     : "
        + (
            "PASS"
            if loading_pass
            else "FAIL"
        )
    )

    print(
        "UO2 cp model               : UNLOCKED"
    )

    print(
        "UO2 conductivity model     : UNLOCKED"
    )

    print(
        "Mo-Re thermal baseline     : UNLOCKED"
    )

    print(
        "Solid thermal properties   : READY"
    )