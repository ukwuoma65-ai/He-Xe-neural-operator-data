"""
turbine_model.py

Baseline and predictive turbine model for the compact He-Xe
closed Brayton cycle.

Current thermodynamic treatment:
- ideal-gas baseline
- constant cp
- constant gamma

The turbine structure is separated from the He-Xe property backend
so real-gas enthalpy/entropy calculations can replace the baseline
treatment later.
"""

from dataclasses import dataclass

import hexe_properties as hp


# ============================================================
# 1. Data structures
# ============================================================

@dataclass
class TurbineInput:
    """
    Turbine operating-point inputs.

    Units
    -----
    T_in : K
    P_in : Pa
    P_out : Pa
    m_dot : kg/s
    T_out_benchmark : K, optional
    """

    T_in: float
    P_in: float
    P_out: float
    m_dot: float
    T_out_benchmark: float | None = None


@dataclass
class TurbineResult:

    expansion_ratio: float
    T_out_isentropic: float
    isentropic_efficiency: float | None
    T_out_actual: float | None
    specific_work: float | None
    shaft_power: float | None
    cp: float
    gamma: float


# ============================================================
# 2. Property access
# ============================================================

def get_baseline_properties():

    cp = hp.ideal_cp()
    gamma = hp.ideal_gamma()

    if cp <= 0.0:
        raise ValueError("cp must be positive.")

    if gamma <= 1.0:
        raise ValueError("gamma must be greater than 1.")

    return cp, gamma


# ============================================================
# 3. Turbine model
# ============================================================

class TurbineModel:

    def __init__(self):
        self.cp, self.gamma = get_baseline_properties()

    @staticmethod
    def _check_inputs(state: TurbineInput):

        if state.T_in <= 0.0:
            raise ValueError(
                "Turbine inlet temperature must be > 0 K."
            )

        if state.P_in <= 0.0 or state.P_out <= 0.0:
            raise ValueError(
                "Turbine pressures must be > 0 Pa."
            )

        if state.P_out >= state.P_in:
            raise ValueError(
                "P_out must be lower than P_in for turbine operation."
            )

        if state.m_dot <= 0.0:
            raise ValueError(
                "Mass flow rate must be > 0 kg/s."
            )

        if state.T_out_benchmark is not None:
            if state.T_out_benchmark >= state.T_in:
                raise ValueError(
                    "Benchmark turbine outlet temperature must be below inlet temperature."
                )

    @staticmethod
    def expansion_ratio(P_in, P_out):
        """
        Turbine expansion ratio [-].

        ER = P_in / P_out
        """

        return P_in / P_out

    def isentropic_outlet_temperature(
        self,
        T_in,
        P_in,
        P_out
    ):
        """
        Ideal-gas isentropic turbine outlet temperature.

        T2s = T1 * (P2/P1)^((gamma - 1)/gamma)
        """

        exponent = (self.gamma - 1.0) / self.gamma

        return T_in * (P_out / P_in) ** exponent

    @staticmethod
    def infer_isentropic_efficiency(
        T_in,
        T_out_isentropic,
        T_out_actual
    ):
        """
        eta_t = (T1 - T2) / (T1 - T2s)
        """

        eta = (
            (T_in - T_out_actual)
            / (T_in - T_out_isentropic)
        )

        if not (0.0 < eta <= 1.0):
            raise ValueError(
                f"Calculated turbine efficiency is nonphysical: {eta}"
            )

        return eta

    def specific_work_baseline(
        self,
        T_in,
        T_out
    ):
        """
        Positive turbine specific work output [J/kg].

        w_t = cp * (T_in - T_out)
        """

        return self.cp * (T_in - T_out)

    @staticmethod
    def shaft_power(
        m_dot,
        specific_work
    ):
        """
        Positive turbine shaft power output [W].
        """

        return m_dot * specific_work

    def evaluate_benchmark(
        self,
        state: TurbineInput
    ):

        self._check_inputs(state)

        if state.T_out_benchmark is None:
            raise ValueError(
                "T_out_benchmark is required for benchmark evaluation."
            )

        ER = self.expansion_ratio(
            state.P_in,
            state.P_out
        )

        T_out_s = self.isentropic_outlet_temperature(
            state.T_in,
            state.P_in,
            state.P_out
        )

        eta_t = self.infer_isentropic_efficiency(
            state.T_in,
            T_out_s,
            state.T_out_benchmark
        )

        specific_work = self.specific_work_baseline(
            state.T_in,
            state.T_out_benchmark
        )

        power = self.shaft_power(
            state.m_dot,
            specific_work
        )

        T_out_reconstructed = (
            state.T_in
            - eta_t * (
                state.T_in - T_out_s
            )
        )

        if abs(
            T_out_reconstructed
            - state.T_out_benchmark
        ) > 1.0e-9:
            raise RuntimeError(
                "Internal turbine reconstruction failed."
            )

        return TurbineResult(
            expansion_ratio=ER,
            T_out_isentropic=T_out_s,
            isentropic_efficiency=eta_t,
            T_out_actual=state.T_out_benchmark,
            specific_work=specific_work,
            shaft_power=power,
            cp=self.cp,
            gamma=self.gamma
        )

    def predict(
        self,
        state: TurbineInput,
        isentropic_efficiency: float
    ):

        self._check_inputs(state)

        if not (0.0 < isentropic_efficiency <= 1.0):
            raise ValueError(
                "Turbine isentropic efficiency must be between 0 and 1."
            )

        ER = self.expansion_ratio(
            state.P_in,
            state.P_out
        )

        T_out_s = self.isentropic_outlet_temperature(
            state.T_in,
            state.P_in,
            state.P_out
        )

        T_out = (
            state.T_in
            - isentropic_efficiency
            * (state.T_in - T_out_s)
        )

        specific_work = self.specific_work_baseline(
            state.T_in,
            T_out
        )

        power = self.shaft_power(
            state.m_dot,
            specific_work
        )

        return TurbineResult(
            expansion_ratio=ER,
            T_out_isentropic=T_out_s,
            isentropic_efficiency=isentropic_efficiency,
            T_out_actual=T_out,
            specific_work=specific_work,
            shaft_power=power,
            cp=self.cp,
            gamma=self.gamma
        )


# ============================================================
# 4. NuHeXSys turbine benchmark
# ============================================================

def run_nuhexsys_turbine_benchmark():

    benchmark = TurbineInput(
        T_in=1111.7,
        P_in=2.74e6,
        P_out=1.51e6,
        m_dot=3.31,
        T_out_benchmark=887.8
    )

    turbine = TurbineModel()

    result = turbine.evaluate_benchmark(
        benchmark
    )

    print("=" * 70)
    print("NuHeXSys He-Xe TURBINE BASELINE CHECK")
    print("=" * 70)

    print(
        f"Expansion ratio            : "
        f"{result.expansion_ratio:.6f}"
    )

    print(
        f"Isentropic outlet T        : "
        f"{result.T_out_isentropic:.3f} K"
    )

    print(
        f"Isentropic efficiency      : "
        f"{result.isentropic_efficiency:.6f}"
    )

    print(
        f"Isentropic efficiency      : "
        f"{100.0 * result.isentropic_efficiency:.3f} %"
    )

    print(
        f"Specific turbine work      : "
        f"{result.specific_work / 1000.0:.3f} kJ/kg"
    )

    print(
        f"Turbine shaft power        : "
        f"{result.shaft_power / 1000.0:.3f} kW"
    )

    print("\nMODEL STATUS")
    print("Benchmark reconstruction   : PASS")
    print("Property source             : hexe_properties.py")
    print("Thermodynamic treatment     : constant-cp ideal-gas baseline")
    print("Real-gas He-Xe treatment    : NOT YET ENABLED")


if __name__ == "__main__":
    run_nuhexsys_turbine_benchmark()