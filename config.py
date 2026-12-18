"""Global configuration and locked constants for the CHGNet + PyBaMM screening pipeline."""

from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parent
DATA_DIR = WORKSPACE_DIR / "data"
CACHE_DIR = DATA_DIR / "chgnet_cache"
RESULTS_DIR = WORKSPACE_DIR / "results"

# Commodity metal/element equivalent prices in USD/kg (battery-grade precursor basis)
ELEMENT_COST_USD_PER_KG: dict[str, float] = {
    "Li": 95.0,
    "Fe": 0.6,
    "Mn": 2.3,
    "Ni": 17.5,
    "Co": 32.0,
    "P": 3.8,
    "O": 0.15,
    "Al": 2.6,
    "Ti": 11.5,
    "Mg": 3.2,
    "Si": 2.5,
}

# Precursor readiness / supply-chain sustainability score per element (0 = poor, 1 = abundant/mature)
PRECURSOR_SCORES: dict[str, float] = {
    "Li": 0.78,
    "Fe": 0.98,
    "Mn": 0.94,
    "Ni": 0.76,
    "Co": 0.35,
    "P": 0.95,
    "O": 1.00,
    "Al": 0.96,
    "Ti": 0.84,
    "Mg": 0.92,
    "Si": 0.96,
}

# Hard filter for new candidates (Validation 4) — benchmarks like NMC111 bypass this filter
FORBIDDEN_ELEMENTS: set[str] = {
    "Co", "V", "Cr", "Cd", "Pb", "As", "Hg", "Tl", "Be", "U", "Th",
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
}

# Validation 1 thresholds (CHGNet atomistic stability & mechanical integrity — upgraded strict)
VALIDATION1_CONFIG: dict[str, float] = {
    "e_hull_stable_mev": 30.0,
    "e_hull_metastable_mev": 50.0,
    "max_volume_change_pct": 6.0,
    "min_voltage_v": 2.5,
    "max_voltage_v": 4.35,
    "min_capacity_mah_g": 90.0,
}

# Validation 3 thresholds (Kinetics MD + PyBaMM multi-C-rate & temperature)
VALIDATION3_CONFIG: dict[str, float] = {
    "min_retention_2c_vs_1c": 0.65,
    "min_cycles_45c": 250.0,
}

# Standard cell & BoM parameters for cell-level Wh/kg and $/kWh estimation (Graphite anode baseline)
CELL_CONFIG: dict[str, float] = {
    "anode_specific_capacity_mah_g": 350.0,
    "anode_active_mass_fraction": 0.94,
    "cathode_active_mass_fraction": 0.92,
    "np_ratio": 1.10,
    # Standard OKane2022 Graphite / separator / current collector areal specs
    "anode_density_kg_m3": 1657.0,
    "anode_active_vol_frac": 0.75,
    "anode_thickness_m": 8.52e-5,
    "separator_areal_mass_kg_m2": 0.0056,   # ~12 um * 397 kg/m3 * (1 - 0.47) + wet pores
    "al_foil_areal_mass_kg_m2": 0.0216,     # 8 um half-shared per double-side coated sheet (16 um * 2700 * 0.5)
    "cu_foil_areal_mass_kg_m2": 0.0538,     # 6 um half-shared (12 um * 8960 * 0.5)
    "electrolyte_mass_fraction_of_jellyroll": 0.16,
    "casing_overhead_fraction": 0.14,       # prismatic/pouch packaging & tabs overhead
    # Cell-level BoM cost model (beyond cathode active material)
    "anode_graphite_cost_usd_kg": 11.0,
    "electrolyte_cost_usd_kg": 14.0,
    "separator_foil_overhead_usd_kwh": 22.0,
    "manufacturing_overhead_usd_kwh": 26.0,
    "cathode_synthesis_premium_usd_kg": 4.5,  # calcination / milling / precursor conversion
}

# Verified PyBaMM 26.11.0.1 solver and degradation model options (OKane2022)
PYBAMM_SOLVER_NAME: str = "IDAKLUSolver"
PYBAMM_AGING_CYCLES: int = 150
PYBAMM_DEGRADATION_OPTIONS: dict[str, object] = {
    "SEI": "solvent-diffusion limited",
    "SEI porosity change": "true",
    "particle mechanics": ("swelling and cracking", "swelling and cracking"),
    "SEI on cracks": "true",
    "loss of active material": "stress-driven",
}

# Literature reference bands for Validation 2 (benchmark calibration: LFP, LMO, NMC111 vs Graphite)
BENCHMARK_LITERATURE: dict[str, dict[str, tuple[float, float]]] = {
    "LFP": {
        "avg_voltage_v": (3.15, 3.60),
        "theoretical_capacity_mah_g": (150.0, 178.0),
        "cell_energy_wh_kg": (135.0, 200.0),
        "cell_cost_usd_kwh": (50.0, 95.0),
    },
    "LMO": {
        "avg_voltage_v": (3.80, 4.25),
        "theoretical_capacity_mah_g": (115.0, 155.0),
        "cell_energy_wh_kg": (130.0, 195.0),
        "cell_cost_usd_kwh": (55.0, 105.0),
    },
    "NMC111": {
        "avg_voltage_v": (3.55, 4.10),
        "theoretical_capacity_mah_g": (145.0, 285.0),
        "cell_energy_wh_kg": (180.0, 265.0),
        "cell_cost_usd_kwh": (75.0, 140.0),
    },
}
