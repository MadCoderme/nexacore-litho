"""Strict unit conversion helpers (nm, um, mm, rad, deg)."""

import math


def nm_to_um(value_nm: float) -> float:
    return value_nm * 1e-3


def um_to_nm(value_um: float) -> float:
    return value_um * 1e3


def um_to_mm(value_um: float) -> float:
    return value_um * 1e-3


def mm_to_um(value_mm: float) -> float:
    return value_mm * 1e3


def nm_to_mm(value_nm: float) -> float:
    return value_nm * 1e-6


def mm_to_nm(value_mm: float) -> float:
    return value_mm * 1e6


def waves_to_nm(waves: float, wavelength_nm: float) -> float:
    return waves * wavelength_nm


def nm_to_waves(value_nm: float, wavelength_nm: float) -> float:
    return value_nm / wavelength_nm


def deg_to_rad(angle_deg: float) -> float:
    return math.radians(angle_deg)


def rad_to_deg(angle_rad: float) -> float:
    return math.degrees(angle_rad)
