"""
compressor_model.py

Baseline and predictive compressor model for the compact He-Xe
closed Brayton cycle.

Current thermodynamic treatment:
- ideal-gas baseline
- constant cp
- constant gamma

The compressor structure is kept separate from the He-Xe property
backend so real-gas enthalpy/entropy calculations can replace the
baseline treatment later.
"""

from dataclasses import dataclass

import hexe_properties as hp


# ============================================================
# 1. Data structures
# ============================================================

@dataclass
class CompressorInput:
    """
    Compressor operating-point inputs.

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
class CompressorResult:
    """
    Compressor calculation results.
    """

    pressure_ratio: float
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
    """
    Obtain baseline He-Xe properties from hexe_properties.py.
    """

    cp = hp.ideal_cp()
    gamma = hp.ideal_gamma()

    if cp <= 0.0:
        raise ValueError("cp must be positive.")

    if gamma <= 1.0:
        raise ValueError("gamma must be greater than 1.")

    return cp, gamma


# ============================================================
# 3. Compressor model
# ============================================================

class CompressorModel:

    def __init__(self):
        self.cp, self.gamma = get_baseline_properties()

    @staticmethod
    def _check_inputs(state: CompressorInput):

        if state.T_in <= 0.0:
            raise ValueError(
                "Compressor inlet temperature must be > 0 K."
            )

        if state.P_in <= 0.0:
            raise ValueError(
                "Compressor inlet pressure must be > 0 Pa."
            )

        if state.P_out <= state.P_in:
            raise ValueError(
                "P_out must be greater than P_in for compressor operation."
            )

        if state.m_dot <= 0.0:
            raise ValueError(
                "Mass flow rate must be > 0 kg/s."
            )

        if state.T_out_benchmark is not None:
            if state.T_out_benchmark <= state.T_in:
                raise ValueError(
                    "Benchmark outlet temperature must exceed inlet temperature."
                )

    @staticmethod
    def pressure_ratio(P_in, P_out):
        """
        Compressor pressure ratio [-].
        """
        return P_out / P_in

    def isentropic_outlet_temperature(
        self,
        T_in,
        pressure_ratio
    ):
        """
        Ideal-gas isentropic compressor outlet temperature.

        T2s = T1 * PR^((gamma - 1) / gamma)
        """

        exponent = (self.gamma - 1.0) / self.gamma

        return T_in * pressure_ratio ** exponent

    @staticmethod
    def infer_isentropic_efficiency(
        T_in,
        T_out_isentropic,
        T_out_actual
    ):
        """
        Infer compressor isentropic efficiency from a benchmark.

        eta_c = (T2s - T1) / (T2 - T1)
        """

        eta = (
            (T_out_isentropic - T_in)
            / (T_out_actual - T_in)
        )

        if not (0.0 < eta <= 1.0):
            raise ValueError(
                f"Calculated compressor efficiency is nonphysical: {eta}"
            )

        return eta

    def specific_work_baseline(
        self,
        T_in,
        T_out
    ):
        """
        Baseline compressor specific work [J/kg].

        w_c = cp * (T_out - T_in)
        """

        return self.cp * (T_out - T_in)

    @staticmethod
    def shaft_power(
        m_dot,
        specific_work
    ):
        """
        Compressor shaft power [W].
        """

        return m_dot * specific_work

    def evaluate_benchmark(
        self,
        state: CompressorInput
    ):
        """
        Reconstruct a known compressor benchmark.

        The known T_out is used to infer eta_c.
        """

        self._check_inputs(state)

        if state.T_out_benchmark is None:
            raise ValueError(
                "T_out_benchmark is required for benchmark evaluation."
            )

        PR = self.pressure_ratio(
            state.P_in,
            state.P_out
        )

        T_out_s = self.isentropic_outlet_temperature(
            state.T_in,
            PR
        )

        eta_c = self.infer_isentropic_efficiency(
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
            + (T_out_s - state.T_in) / eta_c
        )

        if abs(
            T_out_reconstructed
            - state.T_out_benchmark
        ) > 1.0e-9:
            raise RuntimeError(
                "Internal compressor reconstruction failed."
            )

        return CompressorResult(
            pressure_ratio=PR,
            T_out_isentropic=T_out_s,
            isentropic_efficiency=eta_c,
            T_out_actual=state.T_out_benchmark,
            specific_work=specific_work,
            shaft_power=power,
            cp=self.cp,
            gamma=self.gamma
        )

    def predict(
        self,
        state: CompressorInput,
        isentropic_efficiency: float
    ):
        """
        Predict compressor outlet temperature and power.

        Inputs:
        T_in, P_in, P_out, m_dot, eta_c

        T_out is calculated rather than supplied.
        """

        self._check_inputs(state)

        if not (0.0 < isentropic_efficiency <= 1.0):
            raise ValueError(
                "Compressor isentropic efficiency must be between 0 and 1."
            )

        PR = self.pressure_ratio(
            state.P_in,
            state.P_out
        )

        T_out_s = self.isentropic_outlet_temperature(
            state.T_in,
            PR
        )

        T_out = (
            state.T_in
            + (T_out_s - state.T_in)
            / isentropic_efficiency
        )

        specific_work = self.specific_work_baseline(
            state.T_in,
            T_out
        )

        power = self.shaft_power(
            state.m_dot,
            specific_work
        )

        if T_out <= state.T_in:
            raise RuntimeError(
                "Predicted compressor outlet temperature is nonphysical."
            )

        if specific_work <= 0.0:
            raise RuntimeError(
                "Compressor specific work must be positive."
            )

        if power <= 0.0:
            raise RuntimeError(
                "Compressor shaft power must be positive."
            )

        return CompressorResult(
            pressure_ratio=PR,
            T_out_isentropic=T_out_s,
            isentropic_efficiency=isentropic_efficiency,
            T_out_actual=T_out,
            specific_work=specific_work,
            shaft_power=power,
            cp=self.cp,
            gamma=self.gamma
        )


# ============================================================
# 4. NuHeXSys benchmark test
# ============================================================

def run_nuhexsys_compressor_benchmark():

    benchmark = CompressorInput(
        T_in=304.8,
        P_in=1.50e6,
        P_out=2.79e6,
        m_dot=3.31,
        T_out_benchmark=427.4
    )

    compressor = CompressorModel()

    result = compressor.evaluate_benchmark(
        benchmark
    )

    print("=" * 70)
    print("NuHeXSys He-Xe COMPRESSOR BASELINE CHECK")
    print("=" * 70)

    print("\nBENCHMARK-DERIVED INPUTS")

    print(
        f"Inlet temperature          : "
        f"{benchmark.T_in:12.3f} K"
    )

    print(
        f"Outlet temperature         : "
        f"{benchmark.T_out_benchmark:12.3f} K"
    )

    print(
        f"Inlet pressure             : "
        f"{benchmark.P_in / 1e6:12.3f} MPa"
    )

    print(
        f"Outlet pressure            : "
        f"{benchmark.P_out / 1e6:12.3f} MPa"
    )

    print(
        f"Mass flow rate             : "
        f"{benchmark.m_dot:12.3f} kg/s"
    )

    print("\nPROPERTY BACKEND - BASELINE")

    print(
        f"cp                         : "
        f"{result.cp:12.3f} J/(kg K)"
    )

    print(
        f"gamma                      : "
        f"{result.gamma:12.6f}"
    )

    print("\nCALCULATED COMPRESSOR QUANTITIES")

    print(
        f"Pressure ratio             : "
        f"{result.pressure_ratio:12.6f}"
    )

    print(
        f"Isentropic outlet T        : "
        f"{result.T_out_isentropic:12.3f} K"
    )

    print(
        f"Isentropic efficiency      : "
        f"{result.isentropic_efficiency:12.6f}"
    )

    print(
        f"Isentropic efficiency      : "
        f"{100.0 * result.isentropic_efficiency:12.3f} %"
    )

    print(
        f"Specific compressor work   : "
        f"{result.specific_work / 1000.0:12.3f} kJ/kg"
    )

    print(
        f"Compressor shaft power     : "
        f"{result.shaft_power / 1000.0:12.3f} kW"
    )

    print("\nMODEL STATUS")

    print(
        "Benchmark reconstruction   : PASS"
    )

    print(
        "Property source             : hexe_properties.py"
    )

    print(
        "Thermodynamic treatment     : constant-cp ideal-gas baseline"
    )

    print(
        "Real-gas He-Xe treatment    : NOT YET ENABLED"
    )


if __name__ == "__main__":
    run_nuhexsys_compressor_benchmark()