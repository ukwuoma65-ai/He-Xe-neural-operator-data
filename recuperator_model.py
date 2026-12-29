"""
recuperator_model.py

Baseline recuperator model for the compact He-Xe closed Brayton cycle.

Current assumptions:
- same He-Xe working fluid on both sides
- equal mass flow rates
- constant cp baseline
- adiabatic heat exchanger
- effectiveness method

IMPORTANT:
The NuHeXSys benchmark temperatures are not exactly energy-consistent
under these assumptions.

Therefore:
- cold-side benchmark is used to infer effectiveness
- hot-side outlet is predicted from energy balance
- the inconsistent 418.5 K hot outlet is NOT forced into the model
"""

from dataclasses import dataclass

import hexe_properties as hp


# ============================================================
# 1. Data structures
# ============================================================

@dataclass
class RecuperatorInput:
    T_cold_in: float
    T_hot_in: float
    m_dot_cold: float
    m_dot_hot: float


@dataclass
class RecuperatorResult:
    effectiveness: float
    T_cold_out: float
    T_hot_out: float
    heat_transfer: float
    C_cold: float
    C_hot: float
    C_min: float
    cp: float


# ============================================================
# 2. Recuperator model
# ============================================================

class RecuperatorModel:

    def __init__(self):

        self.cp = hp.ideal_cp()

        if self.cp <= 0.0:
            raise ValueError("cp must be positive.")

    @staticmethod
    def _check_inputs(state: RecuperatorInput):

        if state.T_hot_in <= state.T_cold_in:
            raise ValueError(
                "Hot-side inlet temperature must exceed cold-side inlet temperature."
            )

        if state.m_dot_cold <= 0.0:
            raise ValueError(
                "Cold-side mass flow must be positive."
            )

        if state.m_dot_hot <= 0.0:
            raise ValueError(
                "Hot-side mass flow must be positive."
            )

    @staticmethod
    def infer_effectiveness_from_cold_side(
        T_cold_in,
        T_cold_out,
        T_hot_in
    ):
        """
        For equal heat-capacity-rate baseline:

        epsilon =
        (T_cold_out - T_cold_in)
        / (T_hot_in - T_cold_in)
        """

        epsilon = (
            (T_cold_out - T_cold_in)
            / (T_hot_in - T_cold_in)
        )

        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(
                f"Nonphysical recuperator effectiveness: {epsilon}"
            )

        return epsilon

    def predict(
        self,
        state: RecuperatorInput,
        effectiveness: float
    ):

        self._check_inputs(state)

        if not (0.0 <= effectiveness <= 1.0):
            raise ValueError(
                "Recuperator effectiveness must be between 0 and 1."
            )

        C_cold = (
            state.m_dot_cold
            * self.cp
        )

        C_hot = (
            state.m_dot_hot
            * self.cp
        )

        C_min = min(
            C_cold,
            C_hot
        )

        Q_max = (
            C_min
            * (
                state.T_hot_in
                - state.T_cold_in
            )
        )

        Q = effectiveness * Q_max

        T_cold_out = (
            state.T_cold_in
            + Q / C_cold
        )

        T_hot_out = (
            state.T_hot_in
            - Q / C_hot
        )

        if T_cold_out > state.T_hot_in:
            raise RuntimeError(
                "Cold-side outlet exceeds hot-side inlet."
            )

        if T_hot_out < state.T_cold_in:
            raise RuntimeError(
                "Hot-side outlet falls below cold-side inlet."
            )

        return RecuperatorResult(
            effectiveness=effectiveness,
            T_cold_out=T_cold_out,
            T_hot_out=T_hot_out,
            heat_transfer=Q,
            C_cold=C_cold,
            C_hot=C_hot,
            C_min=C_min,
            cp=self.cp
        )


# ============================================================
# 3. NuHeXSys baseline check
# ============================================================

def run_nuhexsys_recuperator_benchmark():

    T_cold_in = 427.4
    T_cold_out_benchmark = 877.6

    T_hot_in = 887.8

    # Literature value retained only for comparison.
    T_hot_out_literature = 418.5

    m_dot = 3.31

    recuperator = RecuperatorModel()

    epsilon = (
        recuperator.infer_effectiveness_from_cold_side(
            T_cold_in=T_cold_in,
            T_cold_out=T_cold_out_benchmark,
            T_hot_in=T_hot_in
        )
    )

    state = RecuperatorInput(
        T_cold_in=T_cold_in,
        T_hot_in=T_hot_in,
        m_dot_cold=m_dot,
        m_dot_hot=m_dot
    )

    result = recuperator.predict(
        state=state,
        effectiveness=epsilon
    )

    cold_error = (
        (result.T_cold_out - T_cold_out_benchmark)
        / T_cold_out_benchmark
        * 100.0
    )

    hot_difference = (
        result.T_hot_out
        - T_hot_out_literature
    )

    print("=" * 75)
    print("NuHeXSys He-Xe RECUPERATOR BASELINE MODEL")
    print("=" * 75)

    print(
        f"Inferred effectiveness      : "
        f"{result.effectiveness:.6f}"
    )

    print(
        f"Predicted cold outlet T     : "
        f"{result.T_cold_out:.3f} K"
    )

    print(
        f"Benchmark cold outlet T     : "
        f"{T_cold_out_benchmark:.3f} K"
    )

    print(
        f"Cold outlet error           : "
        f"{cold_error:.6f} %"
    )

    print(
        f"Predicted hot outlet T      : "
        f"{result.T_hot_out:.3f} K"
    )

    print(
        f"Literature hot outlet T     : "
        f"{T_hot_out_literature:.3f} K"
    )

    print(
        f"Hot outlet difference       : "
        f"{hot_difference:.3f} K"
    )

    print(
        f"Heat transfer               : "
        f"{result.heat_transfer / 1000.0:.3f} kW"
    )

    print("\nMODEL STATUS")

    if abs(cold_error) < 0.01:
        print(
            "Cold-side benchmark check   : PASS"
        )
    else:
        print(
            "Cold-side benchmark check   : FAIL"
        )

    print(
        "Energy conservation          : ENFORCED"
    )

    print(
        "418.5 K hot outlet           : NOT FORCED"
    )

    print(
        "Thermodynamic treatment      : constant-cp baseline"
    )

    print(
        "Real-gas He-Xe treatment     : NOT YET ENABLED"
    )


if __name__ == "__main__":
    run_nuhexsys_recuperator_benchmark()