"""Shared SI mechanical, thermal, and thermo-optic material property database for Phase 2 STOP."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MaterialProperties:
    name: str
    youngs_modulus_gpa: float
    poissons_ratio: float
    density_kg_m3: float
    thermal_cond_w_mk: float
    specific_heat_j_kgk: float
    cte_ppm_per_k: float
    dn_dt_per_k: float = 0.0  # Thermo-optic coefficient dn/dT at 266 nm (1/K)

    @property
    def youngs_modulus_pa(self) -> float:
        return self.youngs_modulus_gpa * 1e9

    @property
    def cte_per_k(self) -> float:
        return self.cte_ppm_per_k * 1e-6

    @property
    def lame_lambda_pa(self) -> float:
        e = self.youngs_modulus_pa
        nu = self.poissons_ratio
        return e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    @property
    def lame_mu_pa(self) -> float:
        e = self.youngs_modulus_pa
        nu = self.poissons_ratio
        return e / (2.0 * (1.0 + nu))


MATERIALS: dict[str, MaterialProperties] = {
    "Granite": MaterialProperties(
        name="Granite",
        youngs_modulus_gpa=60.0,
        poissons_ratio=0.25,
        density_kg_m3=2750.0,
        thermal_cond_w_mk=2.9,
        specific_heat_j_kgk=790.0,
        cte_ppm_per_k=6.0,
    ),
    "Invar-36": MaterialProperties(
        name="Invar-36",
        youngs_modulus_gpa=141.0,
        poissons_ratio=0.26,
        density_kg_m3=8050.0,
        thermal_cond_w_mk=10.5,
        specific_heat_j_kgk=515.0,
        cte_ppm_per_k=1.2,
    ),
    "Steel-304": MaterialProperties(
        name="Steel-304",
        youngs_modulus_gpa=193.0,
        poissons_ratio=0.29,
        density_kg_m3=8000.0,
        thermal_cond_w_mk=16.2,
        specific_heat_j_kgk=500.0,
        cte_ppm_per_k=17.3,
    ),
    "Al-6061": MaterialProperties(
        name="Al-6061",
        youngs_modulus_gpa=68.9,
        poissons_ratio=0.33,
        density_kg_m3=2700.0,
        thermal_cond_w_mk=167.0,
        specific_heat_j_kgk=896.0,
        cte_ppm_per_k=23.0,
    ),
    "Al-6061-T6": MaterialProperties(
        name="Al-6061-T6",
        youngs_modulus_gpa=68.9,
        poissons_ratio=0.33,
        density_kg_m3=2700.0,
        thermal_cond_w_mk=167.0,
        specific_heat_j_kgk=896.0,
        cte_ppm_per_k=23.0,
    ),
    "Zerodur": MaterialProperties(
        name="Zerodur",
        youngs_modulus_gpa=90.3,
        poissons_ratio=0.24,
        density_kg_m3=2530.0,
        thermal_cond_w_mk=1.46,
        specific_heat_j_kgk=821.0,
        cte_ppm_per_k=0.05,
    ),
    "Corning-7980": MaterialProperties(
        name="Corning-7980",
        youngs_modulus_gpa=72.7,
        poissons_ratio=0.16,
        density_kg_m3=2201.0,
        thermal_cond_w_mk=1.38,
        specific_heat_j_kgk=740.0,
        cte_ppm_per_k=0.55,
        dn_dt_per_k=9.9e-6,  # +9.9e-6 K^-1 at lambda = 266.0 nm
    ),
}


def get_material(name: str) -> MaterialProperties:
    """Fetch MaterialProperties by canonical name (case/alias tolerant)."""
    if name in MATERIALS:
        return MATERIALS[name]
    norm = name.strip().lower().replace("_", "-")
    for k, v in MATERIALS.items():
        if k.lower() == norm:
            return v
    if "al" in norm or "6061" in norm:
        return MATERIALS["Al-6061"]
    if "invar" in norm:
        return MATERIALS["Invar-36"]
    if "steel" in norm or "304" in norm:
        return MATERIALS["Steel-304"]
    if "granite" in norm:
        return MATERIALS["Granite"]
    if "zerodur" in norm:
        return MATERIALS["Zerodur"]
    if "corning" in norm or "7980" in norm or "silica" in norm:
        return MATERIALS["Corning-7980"]
    raise KeyError(f"Unknown material: {name!r}. Available: {sorted(MATERIALS.keys())}")

