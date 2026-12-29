"""
reactor_point_kinetics.py

Final reference six-group point-kinetics module.

Uses:
- reconstructed full-core beta_eff,i
- reconstructed full-core neutron generation time
- full-core delayed-neutron decay constants
- NuHeXSys Figure-5 reconstructed fuel/block feedback

Temperature feedback is referenced to the INITIAL steady-state
fuel and block temperatures so that feedback reactivity is zero
at the initial operating point.
"""

import numpy as np


# ============================================================
# 1. Full-core IFP kinetics parameters
# ============================================================

BETA = np.array(
    [
        2.0386951015e-04,
        1.3452045546e-03,
        9.0404430318e-04,
        2.5868032927e-03,
        1.1647299063e-03,
        5.2805545251e-04
    ],
    dtype=float
)


LAMBDA = np.array(
    [
        1.3338580655e-02,
        3.2719759973e-02,
        1.2082252906e-01,
        3.0323394184e-01,
        8.5143290006e-01,
        2.8595306390e+00
    ],
    dtype=float
)


GENERATION_TIME = (
    3.1457564642e-07
)


BETA_TOTAL = np.sum(
    BETA
)


# ============================================================
# 2. NuHeXSys Figure-5 reconstructed feedback
#
# rho(T) = a0 + a1*T + a2*T^2 + a3*T^3
# ============================================================

FUEL_COEFF = (
    1.402184017356e-02,
   -1.779499638424e-05,
    1.166483402181e-08,
   -3.352749462589e-12
)


BLOCK_COEFF = (
    3.538168821375e-02,
   -7.290940350499e-06,
    2.601729153199e-09,
   -4.575163398692e-13
)


FUEL_RANGE = (
    500.0,
    2500.0
)

BLOCK_RANGE = (
    500.0,
    1900.0
)


# ============================================================
# 3. Reactor kinetics model
# ============================================================

class ReferenceReactorKinetics:

    def __init__(
        self,
        T_fuel_reference,
        T_block_reference
    ):

        self.T_fuel_reference = (
            T_fuel_reference
        )

        self.T_block_reference = (
            T_block_reference
        )

        self._check_temperature(
            T_fuel_reference,
            FUEL_RANGE,
            "Fuel reference"
        )

        self._check_temperature(
            T_block_reference,
            BLOCK_RANGE,
            "Block reference"
        )


    @staticmethod
    def _check_temperature(
        T,
        bounds,
        name
    ):

        Tmin, Tmax = bounds

        if not (
            Tmin <= T <= Tmax
        ):

            raise ValueError(
                f"{name} temperature {T} K "
                f"is outside {Tmin}-{Tmax} K."
            )


    @staticmethod
    def polynomial(
        T,
        coefficients
    ):

        a0, a1, a2, a3 = (
            coefficients
        )

        return (
            a0
            + a1 * T
            + a2 * T**2
            + a3 * T**3
        )


    def feedback_reactivity(
        self,
        T_fuel,
        T_block
    ):

        self._check_temperature(
            T_fuel,
            FUEL_RANGE,
            "Fuel"
        )

        self._check_temperature(
            T_block,
            BLOCK_RANGE,
            "Block"
        )


        fuel_current = (
            self.polynomial(
                T_fuel,
                FUEL_COEFF
            )
        )

        fuel_reference = (
            self.polynomial(
                self.T_fuel_reference,
                FUEL_COEFF
            )
        )


        block_current = (
            self.polynomial(
                T_block,
                BLOCK_COEFF
            )
        )

        block_reference = (
            self.polynomial(
                self.T_block_reference,
                BLOCK_COEFF
            )
        )


        rho_fuel = (
            fuel_current
            - fuel_reference
        )

        rho_block = (
            block_current
            - block_reference
        )


        return (
            rho_fuel,
            rho_block
        )


    @staticmethod
    def steady_state_precursors(
        power_normalized=1.0
    ):

        return (
            BETA
            * power_normalized
            / (
                GENERATION_TIME
                * LAMBDA
            )
        )


    def derivatives(
        self,
        power_normalized,
        precursors,
        T_fuel,
        T_block,
        rho_external=0.0
    ):

        C = np.asarray(
            precursors,
            dtype=float
        )


        if C.shape != (6,):

            raise ValueError(
                "Six precursor states are required."
            )


        rho_fuel, rho_block = (
            self.feedback_reactivity(
                T_fuel,
                T_block
            )
        )


        rho_total = (
            rho_external
            + rho_fuel
            + rho_block
        )


        dP_dt = (

            (
                rho_total
                - BETA_TOTAL
            )
            / GENERATION_TIME

            * power_normalized

            + np.sum(
                LAMBDA * C
            )
        )


        dC_dt = (

            BETA
            / GENERATION_TIME
            * power_normalized

            - LAMBDA * C
        )


        return (
            dP_dt,
            dC_dt,
            rho_total,
            rho_fuel,
            rho_block
        )


# ============================================================
# 4. Structural equilibrium check
# ============================================================

if __name__ == "__main__":

    # These lower-bound temperatures are used ONLY to test
    # reference normalization. They are NOT the reactor
    # operating-point temperatures.

    model = ReferenceReactorKinetics(
        T_fuel_reference=500.0,
        T_block_reference=500.0
    )


    P0 = 1.0

    C0 = (
        model.steady_state_precursors(
            P0
        )
    )


    (
        dP_dt,
        dC_dt,
        rho_total,
        rho_fuel,
        rho_block
    ) = model.derivatives(

        power_normalized=P0,

        precursors=C0,

        T_fuel=500.0,

        T_block=500.0,

        rho_external=0.0
    )


    print("=" * 86)
    print("REFERENCE SIX-GROUP REACTOR KINETICS CHECK")
    print("=" * 86)


    print("\nPARAMETERS")

    print(
        f"Total beta_eff             : "
        f"{BETA_TOTAL:.10e}"
    )

    print(
        f"Generation time            : "
        f"{GENERATION_TIME:.10e} s"
    )


    for i in range(6):

        print(
            f"Group {i+1}                    : "
            f"beta={BETA[i]:.10e} | "
            f"lambda={LAMBDA[i]:.10e} 1/s"
        )


    print("\nREFERENCE-NORMALIZATION CHECK")

    print(
        f"Fuel feedback rho          : "
        f"{rho_fuel:.12e}"
    )

    print(
        f"Block feedback rho         : "
        f"{rho_block:.12e}"
    )

    print(
        f"Total reactivity           : "
        f"{rho_total:.12e}"
    )

    print(
        f"dP/dt                      : "
        f"{dP_dt:.12e}"
    )

    print(
        f"Maximum |dCi/dt|           : "
        f"{np.max(np.abs(dC_dt)):.12e}"
    )


    equilibrium_pass = (

        abs(rho_total) < 1.0e-14

        and abs(dP_dt) < 1.0e-8

        and np.max(
            np.abs(dC_dt)
        ) < 1.0e-8
    )


    print("\nSTATUS")

    print(
        "Initial feedback zero       : "
        + (
            "PASS"
            if abs(rho_total) < 1.0e-14
            else "FAIL"
        )
    )

    print(
        "Point-kinetics equilibrium  : "
        + (
            "PASS"
            if equilibrium_pass
            else "FAIL"
        )
    )

    print(
        "beta_eff,i                 : UNLOCKED"
    )

    print(
        "lambda_i                   : UNLOCKED"
    )

    print(
        "Generation time            : UNLOCKED"
    )

    print(
        "Fuel/block feedback        : UNLOCKED"
    )

    print(
        "Reference kinetics module  : COMPLETE"
    )