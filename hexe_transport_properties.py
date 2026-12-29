"""
hexe_transport_properties.py

Source-tabulated He-Xe transport-property model.

Working fluid:
He-Xe, molecular weight = 39.94 kg/kmol

Source:
NASA/CR-2006-214394
Hirschfelder viscosity and third-order-corrected
thermal conductivity.

Range:
400-1200 K

Linear interpolation is used only between published table points.
No extrapolation is allowed.
"""

import numpy as np

import hexe_properties as hp


# ============================================================
# NASA table
# ============================================================

TEMPERATURE_K = np.arange(
    400.0,
    1200.0 + 20.0,
    20.0
)


# Dynamic viscosity:
# published values in micro-Pa s
VISCOSITY_MICRO_PA_S = np.array(
    [
        33.1088,
        34.3748,
        35.5839,
        36.7834,
        37.9473,
        39.1022,
        40.2355,
        41.3528,
        42.4536,
        43.5374,
        44.6032,
        45.6541,
        46.6959,
        47.7231,
        48.7356,
        49.7509,
        50.7328,
        51.7063,
        52.6712,
        53.6279,
        54.5763,
        55.5165,
        56.4487,
        57.3728,
        58.2891,
        59.1975,
        60.0981,
        60.9910,
        61.8763,
        62.7541,
        63.6242,
        64.4869,
        65.3388,
        66.1838,
        67.0221,
        67.8538,
        68.6790,
        69.4979,
        70.3106,
        71.1172,
        71.9178
    ],
    dtype=float
)


# Third-order-corrected conductivity [W/(m K)]
THERMAL_CONDUCTIVITY = np.array(
    [
        0.080589,
        0.083284,
        0.085936,
        0.088554,
        0.091132,
        0.093695,
        0.096132,
        0.098541,
        0.100917,
        0.103256,
        0.105553,
        0.107822,
        0.110098,
        0.112350,
        0.114580,
        0.116791,
        0.118978,
        0.121146,
        0.123295,
        0.125427,
        0.127540,
        0.129634,
        0.131712,
        0.133773,
        0.135818,
        0.137848,
        0.139863,
        0.141863,
        0.143847,
        0.145817,
        0.147771,
        0.149711,
        0.151616,
        0.153509,
        0.155390,
        0.157259,
        0.159116,
        0.160962,
        0.162796,
        0.164619,
        0.166432
    ],
    dtype=float
)


# ============================================================
# Model
# ============================================================

class HeXeTransportProperties:

    Tmin = 400.0
    Tmax = 1200.0

    @staticmethod
    def _check_temperature(T):

        if not (
            HeXeTransportProperties.Tmin
            <= T
            <= HeXeTransportProperties.Tmax
        ):

            raise ValueError(
                f"He-Xe transport model valid only from "
                f"{HeXeTransportProperties.Tmin}-"
                f"{HeXeTransportProperties.Tmax} K."
            )

    @staticmethod
    def viscosity(T):
        """
        Dynamic viscosity [Pa s].
        """

        HeXeTransportProperties._check_temperature(T)

        value_micro = np.interp(
            T,
            TEMPERATURE_K,
            VISCOSITY_MICRO_PA_S
        )

        return (
            value_micro
            * 1.0e-6
        )

    @staticmethod
    def thermal_conductivity(T):
        """
        Thermal conductivity [W/(m K)].
        """

        HeXeTransportProperties._check_temperature(T)

        return float(
            np.interp(
                T,
                TEMPERATURE_K,
                THERMAL_CONDUCTIVITY
            )
        )

    @staticmethod
    def prandtl(T):

        mu = (
            HeXeTransportProperties.viscosity(T)
        )

        k = (
            HeXeTransportProperties.thermal_conductivity(T)
        )

        cp = hp.ideal_cp()

        return (
            cp * mu / k
        )


# ============================================================
# Verification
# ============================================================

if __name__ == "__main__":

    transport = HeXeTransportProperties()

    print("=" * 82)
    print("He-Xe TRANSPORT-PROPERTY MODEL CHECK")
    print("=" * 82)

    for T in [
        400.0,
        600.0,
        800.0,
        1000.0,
        1200.0
    ]:

        mu = transport.viscosity(T)

        k = transport.thermal_conductivity(T)

        Pr = transport.prandtl(T)

        print(
            f"{T:7.1f} K | "
            f"mu={mu * 1e6:9.4f} microPa.s | "
            f"k={k:9.6f} W/(m K) | "
            f"Pr={Pr:.6f}"
        )


    endpoint_pass = (

        abs(
            transport.viscosity(400.0)
            - 33.1088e-6
        ) < 1.0e-12

        and abs(
            transport.viscosity(1200.0)
            - 71.9178e-6
        ) < 1.0e-12

        and abs(
            transport.thermal_conductivity(400.0)
            - 0.080589
        ) < 1.0e-12

        and abs(
            transport.thermal_conductivity(1200.0)
            - 0.166432
        ) < 1.0e-12
    )


    print("\nSTATUS")

    print(
        "NASA table endpoint check   : "
        + (
            "PASS"
            if endpoint_pass
            else "FAIL"
        )
    )

    print(
        "Viscosity                   : UNLOCKED"
    )

    print(
        "Thermal conductivity        : UNLOCKED"
    )

    print(
        "Interpolation               : SOURCE-TABLE BOUNDED"
    )

    print(
        "Extrapolation               : BLOCKED"
    )

    print(
        "Transport-property model    : READY"
    )