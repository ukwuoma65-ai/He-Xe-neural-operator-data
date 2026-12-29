"""
core_heat_transfer.py

NuHeXSys-consistent core coolant flow and heat-transfer
correlation module.

Implements:
- Reynolds number
- Prandtl number
- laminar friction factor
- Haaland turbulent Darcy friction factor
- transition interpolation
- Petukhov/Qin Nusselt relation
- temperature-ratio correction
- heat-transfer coefficient

No measured surface roughness is available.
The baseline check therefore uses the smooth-wall limit,
epsilon/D = 0.
"""

import math

from importlib import import_module


transport_module = import_module(
    "hexe_transport_properties"
)

HeXeTransportProperties = (
    transport_module.HeXeTransportProperties
)


# ============================================================
# Core geometry
# ============================================================

R_CLAD_OUTER = (
    0.9825e-2
)  # m

R_CHANNEL_OUTER = (
    1.1985e-2
)  # m

ACTIVE_LENGTH = (
    60.8e-2
)  # m

NUMBER_OF_CHANNELS = (
    288
)

TOTAL_MASS_FLOW = (
    3.31
)  # kg/s


FLOW_AREA = (

    math.pi
    * (
        R_CHANNEL_OUTER**2
        - R_CLAD_OUTER**2
    )
)


WETTED_PERIMETER = (

    2.0
    * math.pi
    * (
        R_CHANNEL_OUTER
        + R_CLAD_OUTER
    )
)


HYDRAULIC_DIAMETER = (

    4.0
    * FLOW_AREA
    / WETTED_PERIMETER
)


CHANNEL_MASS_FLOW = (

    TOTAL_MASS_FLOW
    / NUMBER_OF_CHANNELS
)


# ============================================================
# Flow correlations
# ============================================================

def reynolds_number(
    m_dot,
    mu
):

    return (

        m_dot
        * HYDRAULIC_DIAMETER

        / (
            FLOW_AREA
            * mu
        )
    )


def turbulent_haaland(
    Re,
    relative_roughness=0.0
):

    if Re <= 0.0:

        raise ValueError(
            "Reynolds number must be positive."
        )


    return (

        -1.8
        * math.log10(

            (
                relative_roughness
                / 3.7
            ) ** 1.11

            + 6.9 / Re
        )

    ) ** -2


def darcy_friction_factor(
    Re,
    relative_roughness=0.0
):

    Re_laminar = 2300.0

    Re_turbulent = 4000.0


    if Re <= Re_laminar:

        return (
            64.0 / Re
        )


    if Re >= Re_turbulent:

        return turbulent_haaland(
            Re,
            relative_roughness
        )


    f_laminar = (
        64.0 / Re_laminar
    )


    f_turbulent = (
        turbulent_haaland(
            Re_turbulent,
            relative_roughness
        )
    )


    fraction = (

        (
            Re
            - Re_laminar
        )

        / (
            Re_turbulent
            - Re_laminar
        )
    )


    return (

        f_laminar

        + fraction
        * (
            f_turbulent
            - f_laminar
        )
    )


# ============================================================
# Heat-transfer correlation
# ============================================================

def qin_nusselt(
    Re,
    Pr,
    T_wall,
    T_bulk
):

    if Re <= 0.0:

        raise ValueError(
            "Re must be positive."
        )

    if Pr <= 0.0:

        raise ValueError(
            "Pr must be positive."
        )

    if T_wall <= 0.0 or T_bulk <= 0.0:

        raise ValueError(
            "Temperatures must be positive."
        )


    xi = (

        1.82
        * math.log10(Re)

        - 1.64

    ) ** -2


    Nu0 = (

        (
            xi / 8.0
        )
        * Re
        * Pr

        / (

            1.07

            + 12.7
            * math.sqrt(
                xi / 8.0
            )
            * (
                Pr ** (
                    2.0 / 3.0
                )
                - 1.0
            )
        )
    )


    theta = (
        T_wall / T_bulk
    )


    exponent = (

        -0.505
        * math.log10(
            theta
        )

        - 0.165
    )


    Nu = (

        Nu0
        * theta**exponent
    )


    return Nu


def heat_transfer_coefficient(
    Re,
    Pr,
    thermal_conductivity,
    T_wall,
    T_bulk
):

    Nu = qin_nusselt(
        Re,
        Pr,
        T_wall,
        T_bulk
    )


    h = (

        Nu
        * thermal_conductivity

        / HYDRAULIC_DIAMETER
    )


    return (
        Nu,
        h
    )


# ============================================================
# Baseline operating-point check
# ============================================================

if __name__ == "__main__":

    transport = (
        HeXeTransportProperties()
    )


    T_core_in = 877.6
    T_core_out = 1111.7

    T_bulk = (
        0.5
        * (
            T_core_in
            + T_core_out
        )
    )


    mu = (
        transport.viscosity(
            T_bulk
        )
    )


    k = (
        transport.thermal_conductivity(
            T_bulk
        )
    )


    Pr = (
        transport.prandtl(
            T_bulk
        )
    )


    Re = reynolds_number(
        CHANNEL_MASS_FLOW,
        mu
    )


    f = darcy_friction_factor(
        Re,
        relative_roughness=0.0
    )


    # Neutral wall/bulk ratio is used only to check
    # the correlation numerically.
    T_wall_check = (
        T_bulk
    )


    Nu, h = (
        heat_transfer_coefficient(
            Re,
            Pr,
            k,
            T_wall_check,
            T_bulk
        )
    )


    print("=" * 86)
    print("NuHeXSys CORE FLOW / HEAT-TRANSFER CORRELATION CHECK")
    print("=" * 86)


    print("\nCHANNEL GEOMETRY")

    print(
        f"Flow area                  : "
        f"{FLOW_AREA:.10e} m2"
    )

    print(
        f"Hydraulic diameter         : "
        f"{HYDRAULIC_DIAMETER:.8f} m"
    )

    print(
        f"Channel mass flow          : "
        f"{CHANNEL_MASS_FLOW:.8f} kg/s"
    )


    print("\nMEAN CORE STATE")

    print(
        f"Bulk temperature           : "
        f"{T_bulk:.3f} K"
    )

    print(
        f"Dynamic viscosity          : "
        f"{mu:.8e} Pa.s"
    )

    print(
        f"Thermal conductivity       : "
        f"{k:.8f} W/(m K)"
    )

    print(
        f"Prandtl number             : "
        f"{Pr:.6f}"
    )


    print("\nFLOW / HEAT TRANSFER")

    print(
        f"Reynolds number            : "
        f"{Re:.3f}"
    )

    print(
        f"Darcy friction factor      : "
        f"{f:.6f}"
    )

    print(
        f"Nusselt number             : "
        f"{Nu:.6f}"
    )

    print(
        f"Heat-transfer coefficient  : "
        f"{h:.3f} W/(m2 K)"
    )


    turbulent_pass = (
        Re >= 4000.0
    )


    physical_pass = all(
        value > 0.0
        for value in [
            Re,
            Pr,
            f,
            Nu,
            h
        ]
    )


    print("\nSTATUS")

    print(
        "Core flow regime           : "
        + (
            "TURBULENT / PASS"
            if turbulent_pass
            else "TRANSITION / REVIEW"
        )
    )

    print(
        "Positive physical outputs  : "
        + (
            "PASS"
            if physical_pass
            else "FAIL"
        )
    )

    print(
        "Friction correlation       : HAALAND / NuHeXSys"
    )

    print(
        "Heat-transfer correlation  : QIN-PETUKHOV / NuHeXSys"
    )

    print(
        "Surface roughness baseline : SMOOTH LIMIT"
    )

    print(
        "Core flow/HT correlations  : READY"
    )