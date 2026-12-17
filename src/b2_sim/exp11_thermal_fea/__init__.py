"""Experiment 11: 3D Steady-State & 4-Hour Transient Thermal Soak FEA (scikit-fem)."""

from b2_sim.exp11_thermal_fea.thermal_fea import (
    STATION_NAMES,
    Exp11ThermalConfig,
    Exp11ThermalResult,
    OpticalStationCoords,
    StationThermal6DOF,
    ThermalBarBenchmarkResult,
    load_exp11_config,
    load_optical_stations_from_spec,
    run_thermal_bar_benchmark,
    run_thermal_soak_fea,
    save_exp11_artifact,
)

__all__ = [
    "STATION_NAMES",
    "Exp11ThermalConfig",
    "Exp11ThermalResult",
    "OpticalStationCoords",
    "StationThermal6DOF",
    "ThermalBarBenchmarkResult",
    "load_exp11_config",
    "load_optical_stations_from_spec",
    "run_thermal_bar_benchmark",
    "run_thermal_soak_fea",
    "save_exp11_artifact",
]
