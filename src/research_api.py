"""Code-first flexible research API (`BatteryLab`) for customizable CHGNet + PyBaMM workflows."""

from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pymatgen.core import Composition

import config
from src import candidates as cand_mod
from src import chgnet_runner, md_kinetics, pybamm_runner, rate_temp_validation
from src.env_check import EnvCheckReport, assert_env_ready
from src.schemas import (
    CHGNetResult,
    CandidateSpec,
    MDKineticsResult,
    PyBaMMResult,
    RateTempResult,
)

PROFILES_DIR = config.WORKSPACE_DIR / "profiles"

# Standard lab precursor molecular weights (g/mol) and metal atoms per precursor formula unit
PRECURSOR_DB: dict[str, dict[str, tuple[str, float, float]]] = {
    "coprecipitation": {
        "Li": ("LiOH·H2O", 41.96, 1.0),
        "Ni": ("NiSO4·6H2O", 262.85, 1.0),
        "Mn": ("MnSO4·H2O", 169.02, 1.0),
        "Fe": ("FeSO4·7H2O", 278.01, 1.0),
        "Co": ("CoSO4·7H2O", 281.10, 1.0),
        "Al": ("Al2(SO4)3·18H2O", 666.43, 2.0),
        "Mg": ("MgSO4·7H2O", 246.47, 1.0),
        "Ti": ("TiOSO4", 159.93, 1.0),
        "P": ("NH4H2PO4", 115.03, 1.0),
        "Si": ("SiO2 (nano)", 60.08, 1.0),
    },
    "sol-gel": {
        "Li": ("LiNO3", 68.95, 1.0),
        "Ni": ("Ni(NO3)2·6H2O", 290.79, 1.0),
        "Mn": ("Mn(NO3)2·4H2O", 251.01, 1.0),
        "Fe": ("Fe(NO3)3·9H2O", 404.00, 1.0),
        "Co": ("Co(NO3)2·6H2O", 291.03, 1.0),
        "Al": ("Al(NO3)3·9H2O", 375.13, 1.0),
        "Mg": ("Mg(NO3)2·6H2O", 256.41, 1.0),
        "Ti": ("Ti(OC4H9)4", 340.32, 1.0),
        "P": ("NH4H2PO4", 115.03, 1.0),
        "Si": ("TEOS (Si(OC2H5)4)", 208.33, 1.0),
    },
    "solid-state": {
        "Li": ("Li2CO3", 73.89, 2.0),
        "Ni": ("NiO", 74.69, 1.0),
        "Mn": ("Mn2O3", 157.87, 2.0),
        "Fe": ("Fe2O3", 159.69, 2.0),
        "Co": ("Co3O4", 240.80, 3.0),
        "Al": ("Al(OH)3", 78.00, 1.0),
        "Mg": ("MgO", 40.30, 1.0),
        "Ti": ("TiO2", 79.87, 1.0),
        "P": ("NH4H2PO4", 115.03, 1.0),
        "Si": ("SiO2", 60.08, 1.0),
    },
}


@dataclass
class CustomEvaluationResult:
    spec: CandidateSpec
    chgnet: CHGNetResult
    pybamm: PyBaMMResult | None = None
    md: MDKineticsResult | None = None
    rate_temp: RateTempResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": {k: v for k, v in self.spec.to_dict().items() if k != "structure_dict"},
            "chgnet": {k: v for k, v in self.chgnet.to_dict().items() if k != "relaxed_half_struct_dict"},
            "pybamm": self.pybamm.to_dict() if self.pybamm is not None else None,
            "md": self.md.to_dict() if self.md is not None else None,
            "rate_temp": self.rate_temp.to_dict() if self.rate_temp is not None else None,
        }

    def format_summary(self) -> str:
        lines = [
            "=" * 72,
            f"CUSTOM CANDIDATE REPORT: {self.spec.candidate_id} ({self.spec.formula})",
            "=" * 72,
            f"Family           : {self.spec.family}",
            f"Raw Cost         : ${self.spec.raw_cost_usd_per_kg:.2f}/kg | Precursor Score: {self.spec.precursor_score:.3f}",
            f"Validation 4     : {'PASS' if self.spec.validation4_passed else 'FAIL'} ({self.spec.validation4_notes})",
            f"CHGNet Voltage   : {self.chgnet.avg_voltage_v:.3f} V | Cap: {self.chgnet.theoretical_capacity_mah_g:.1f} mAh/g | Density: {self.chgnet.density_g_cm3:.3f} g/cm3",
            f"CHGNet Stability : E_hull={self.chgnet.e_hull_mev_atom:.2f} meV/atom ({self.chgnet.stability_label}) | dV/V={self.chgnet.volume_change_pct:.2f}%",
            f"Validation 1     : {'PASS' if self.chgnet.validation1_passed else 'FAIL'} ({self.chgnet.validation1_notes})",
        ]
        if self.pybamm is not None:
            if self.pybamm.converged:
                lines.append(
                    f"PyBaMM Cell      : {self.pybamm.cell_energy_wh_kg:.1f} Wh/kg | "
                    f"${self.pybamm.cell_cost_usd_kwh:.1f}/kWh | "
                    f"{self.pybamm.cycles_to_80_soh:.0f} cycles (80% SOH)"
                )
            else:
                lines.append(f"PyBaMM Cell      : DID NOT CONVERGE ({self.pybamm.notes})")
        if self.md is not None:
            lines.append(
                f"MD Diffusivity   : D(300K)={self.md.diffusivity_cm2_s_300k:.2e} cm^2/s "
                f"(rel LFP={self.md.relative_diffusivity_vs_lfp:.2f}x, converged={self.md.msd_converged})"
            )
        if self.rate_temp is not None:
            lines.append(
                f"Validation 3     : {'PASS' if self.rate_temp.validation3_passed else 'FAIL'} "
                f"(2C/1C={self.rate_temp.retention_2c_vs_1c:.1%}, "
                f"25C={self.rate_temp.cycles_25c:.0f} cyc, 45C={self.rate_temp.cycles_45c:.0f} cyc)"
            )
        lines.append("=" * 72)
        return "\n".join(lines)


def _normalize_site_counts(metals: dict[str, float | int], total_sites: int) -> dict[str, int]:
    """Convert integer counts or fractional ratios into exact integer site counts summing to `total_sites`."""
    clean = {el.strip(): float(val) for el, val in metals.items() if float(val) > 0}
    if not clean:
        raise ValueError("Metal composition dictionary cannot be empty.")

    total_in = sum(clean.values())
    # If already exact integers summing to total_sites, preserve directly
    if abs(total_in - total_sites) < 1e-6 and all(abs(v - round(v)) < 1e-6 for v in clean.values()):
        return {el: int(round(v)) for el, v in clean.items()}

    # Largest-remainder method for fractional ratios
    exact = {el: (val / total_in) * total_sites for el, val in clean.items()}
    floored = {el: int(math.floor(v)) for el, v in exact.items()}
    remainder = total_sites - sum(floored.values())
    order = sorted(clean.keys(), key=lambda el: (exact[el] - floored[el]), reverse=True)
    for el in order[:remainder]:
        floored[el] += 1

    result = {el: cnt for el, cnt in floored.items() if cnt > 0}
    if sum(result.values()) != total_sites:
        raise ValueError(f"Could not allocate {metals} into {total_sites} sublattice sites.")
    return result


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> list[dict[str, str]]:
    """Return available YAML/JSON research profiles with name, path, and description."""
    if not profiles_dir.exists():
        return []
    out: list[dict[str, str]] = []
    for path in sorted(list(profiles_dir.glob("*.yaml")) + list(profiles_dir.glob("*.yml")) + list(profiles_dir.glob("*.json"))):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            out.append(
                {
                    "name": str(raw.get("name", path.stem)),
                    "path": str(path),
                    "description": str(raw.get("description", "")),
                }
            )
        except Exception:
            continue
    return out


def compute_precursor_recipe(
    formula: str,
    target_grams: float = 100.0,
    li_excess_pct: float = 5.0,
    route: str = "coprecipitation",
) -> list[dict[str, Any]]:
    """Calculate lab precursor masses (g) to synthesize `target_grams` of cathode powder."""
    if route not in PRECURSOR_DB:
        raise ValueError(f"Unknown route '{route}'. Choose from: {sorted(PRECURSOR_DB.keys())}")
    if target_grams <= 0:
        raise ValueError("target_grams must be positive.")

    comp = Composition(formula).reduced_composition
    molar_mass = float(comp.weight)
    moles_product = target_grams / molar_mass
    db = PRECURSOR_DB[route]

    rows: list[dict[str, Any]] = []
    for el, amt in comp.items():
        sym = el.symbol
        if sym == "O":
            continue
        moles_el = moles_product * float(amt)
        note = ""
        if sym == "Li" and li_excess_pct > 0:
            moles_el *= 1.0 + (li_excess_pct / 100.0)
            note = f"+{li_excess_pct:g}% Li excess"

        if sym in db:
            prec_name, prec_mw, atoms_per_fu = db[sym]
            moles_prec = moles_el / atoms_per_fu
            grams_prec = moles_prec * prec_mw
            rows.append(
                {
                    "element": sym,
                    "precursor": prec_name,
                    "moles_precursor": round(moles_prec, 4),
                    "grams": round(grams_prec, 3),
                    "note": note,
                }
            )
        else:
            rows.append(
                {
                    "element": sym,
                    "precursor": f"{sym}-source (manual)",
                    "moles_precursor": round(moles_el, 4),
                    "grams": 0.0,
                    "note": "No precursor MW in DB",
                }
            )
    return rows


@dataclass
class BatteryLab:
    """Flexible, non-rigid research workspace wrapping CHGNet + PyBaMM with customizable profiles."""

    name: str = "custom"
    description: str = ""
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    mode: str = "full"  # "quick" | "full" | "broad"
    stage: str = "all"  # "all" | "screen-v4" | "chgnet-only" | "md-only" | "pybamm-only"
    candidates_file: Path | None = None
    max_raw_cost: float | None = None
    min_precursor_score: float | None = None
    max_candidates: int | None = None
    top_k: int = 5
    skip_md: bool = False
    pybamm_aging_cycles: int = field(default_factory=lambda: int(config.PYBAMM_AGING_CYCLES))
    forbidden_elements: list[str] = field(default_factory=lambda: sorted(config.FORBIDDEN_ELEMENTS))
    validation1: dict[str, float] = field(default_factory=lambda: dict(config.VALIDATION1_CONFIG))
    validation3: dict[str, float] = field(default_factory=lambda: dict(config.VALIDATION3_CONFIG))
    cell: dict[str, float] = field(default_factory=lambda: dict(config.CELL_CONFIG))
    element_cost_usd_per_kg: dict[str, float] = field(default_factory=lambda: dict(config.ELEMENT_COST_USD_PER_KG))
    cache_dir: Path = field(default_factory=lambda: Path(config.CACHE_DIR))
    results_dir: Path = field(default_factory=lambda: Path(config.RESULTS_DIR))

    @classmethod
    def from_profile(cls, profile_path: str | Path) -> BatteryLab:
        """Load a YAML or JSON profile (accepts either a full path or profile name in `profiles/`)."""
        p = Path(profile_path)
        if not p.exists():
            candidate_yaml = PROFILES_DIR / f"{profile_path}.yaml"
            candidate_json = PROFILES_DIR / f"{profile_path}.json"
            if candidate_yaml.exists():
                p = candidate_yaml
            elif candidate_json.exists():
                p = candidate_json
            else:
                raise FileNotFoundError(f"Profile not found: {profile_path}")

        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        lab = cls(
            name=str(raw.get("name", p.stem)),
            description=str(raw.get("description", "")),
            device=str(raw.get("device", "auto")),
            mode=str(raw.get("mode", "full")),
            top_k=int(raw.get("top_k", 5)),
            skip_md=bool(raw.get("skip_md", False)),
            pybamm_aging_cycles=int(raw.get("pybamm_aging_cycles", config.PYBAMM_AGING_CYCLES)),
        )
        if "forbidden_elements" in raw and raw["forbidden_elements"] is not None:
            lab.forbidden_elements = list(raw["forbidden_elements"])
        if "validation1" in raw and raw["validation1"]:
            lab.validation1.update({k: float(v) for k, v in raw["validation1"].items()})
        if "validation3" in raw and raw["validation3"]:
            lab.validation3.update({k: float(v) for k, v in raw["validation3"].items()})
        if "cell" in raw and raw["cell"]:
            lab.cell.update({k: float(v) for k, v in raw["cell"].items()})
        if "element_cost_usd_per_kg" in raw and raw["element_cost_usd_per_kg"]:
            lab.element_cost_usd_per_kg.update({k: float(v) for k, v in raw["element_cost_usd_per_kg"].items()})
        if "results_dir" in raw and raw["results_dir"]:
            lab.results_dir = Path(raw["results_dir"])
        return lab

    def save_profile(self, path: str | Path) -> Path:
        """Save current customized parameters as a reusable YAML or JSON profile."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "description": self.description,
            "device": self.device,
            "mode": self.mode,
            "top_k": self.top_k,
            "skip_md": self.skip_md,
            "pybamm_aging_cycles": self.pybamm_aging_cycles,
            "forbidden_elements": self.forbidden_elements,
            "validation1": self.validation1,
            "validation3": self.validation3,
            "cell": self.cell,
            "element_cost_usd_per_kg": self.element_cost_usd_per_kg,
        }
        if out.suffix.lower() == ".json":
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return out

    # Fluent parameter customizers (non-rigid, chainable)
    def set_validation1(self, **kwargs: float) -> BatteryLab:
        self.validation1.update({k: float(v) for k, v in kwargs.items()})
        return self

    def set_validation3(self, **kwargs: float) -> BatteryLab:
        self.validation3.update({k: float(v) for k, v in kwargs.items()})
        return self

    def set_cell_params(self, **kwargs: float) -> BatteryLab:
        if "aging_cycles" in kwargs:
            self.pybamm_aging_cycles = int(kwargs.pop("aging_cycles"))
        self.cell.update({k: float(v) for k, v in kwargs.items()})
        return self

    def set_element_costs(self, **kwargs: float) -> BatteryLab:
        self.element_cost_usd_per_kg.update({k: float(v) for k, v in kwargs.items()})
        return self

    def set_forbidden_elements(self, elements: list[str] | set[str]) -> BatteryLab:
        self.forbidden_elements = sorted(set(elements))
        return self

    def set_param(self, dotted_key: str, value: Any) -> BatteryLab:
        """Set ANY parameter dynamically via dotted key, e.g. 'cell.anode_specific_capacity_mah_g'."""
        key = dotted_key.strip()
        if "." not in key:
            if key == "pybamm_aging_cycles":
                self.pybamm_aging_cycles = int(value)
            elif key == "top_k":
                self.top_k = int(value)
            elif key == "skip_md":
                self.skip_md = str(value).lower() in ("1", "true", "yes")
            elif key in ("mode", "stage", "device", "name", "description"):
                setattr(self, key, str(value))
            elif key == "candidates_file":
                self.candidates_file = Path(str(value)) if value else None
            elif key == "max_raw_cost":
                self.max_raw_cost = float(value) if value not in (None, "") else None
            elif key == "min_precursor_score":
                self.min_precursor_score = float(value) if value not in (None, "") else None
            elif key == "max_candidates":
                self.max_candidates = int(value) if value not in (None, "") else None
            elif key == "results_dir":
                self.results_dir = Path(str(value))
            elif key == "cache_dir":
                self.cache_dir = Path(str(value))
            elif key == "forbidden_elements":
                if isinstance(value, str):
                    self.forbidden_elements = [x.strip() for x in value.split(",") if x.strip()]
                else:
                    self.forbidden_elements = list(value)
            else:
                raise KeyError(f"Unknown top-level parameter '{key}'. Use 'baterai_cli.py schema' to inspect keys.")
            return self

        section, subkey = key.split(".", 1)
        section_map = {
            "validation1": self.validation1,
            "validation3": self.validation3,
            "cell": self.cell,
            "element_cost_usd_per_kg": self.element_cost_usd_per_kg,
            "costs": self.element_cost_usd_per_kg,
        }
        if section not in section_map:
            raise KeyError(f"Unknown section '{section}'. Valid sections: {sorted(section_map.keys())}")
        target = section_map[section]
        if section not in ("element_cost_usd_per_kg", "costs") and subkey not in target:
            raise KeyError(f"Unknown key '{subkey}' in section '{section}'. Valid keys: {sorted(target.keys())}")
        target[subkey] = float(value)
        return self

    @staticmethod
    def get_parameter_schema() -> dict[str, Any]:
        """Return full machine-readable schema of all customizable parameters and defaults."""
        return {
            "top_level": {
                "mode": {"type": "str", "choices": ["quick", "full", "broad"], "default": "full"},
                "stage": {
                    "type": "str",
                    "choices": ["all", "screen-v4", "chgnet-only", "md-only", "pybamm-only"],
                    "default": "all",
                },
                "candidates_file": {"type": "path|null", "default": None},
                "max_raw_cost": {"type": "float|null", "default": None},
                "min_precursor_score": {"type": "float|null", "default": None},
                "max_candidates": {"type": "int|null", "default": None},
                "device": {"type": "str", "choices": ["auto", "cuda", "cpu"], "default": "auto"},
                "top_k": {"type": "int", "default": 5},
                "skip_md": {"type": "bool", "default": False},
                "pybamm_aging_cycles": {"type": "int", "default": int(config.PYBAMM_AGING_CYCLES)},
                "forbidden_elements": {"type": "list[str]", "default": sorted(config.FORBIDDEN_ELEMENTS)},
                "results_dir": {"type": "path", "default": str(config.RESULTS_DIR)},
            },
            "validation1": dict(config.VALIDATION1_CONFIG),
            "validation3": dict(config.VALIDATION3_CONFIG),
            "cell": dict(config.CELL_CONFIG),
            "element_cost_usd_per_kg": dict(config.ELEMENT_COST_USD_PER_KG),
            "custom_families": {
                "olivine": {"metal_sites": 4, "p_sites": 4, "example": "Fe=2,Mn=1,Al=1"},
                "spinel": {"metal_sites": 8, "example": "Mn=6,Fe=2"},
                "layered": {"metal_sites": 6, "example": "Ni=3,Mn=2,Al=1"},
            },
            "precursor_routes": sorted(PRECURSOR_DB.keys()),
        }

    def apply_to_config(self) -> dict[str, Any]:
        """Apply this lab's parameters to `config` and return a snapshot for restoration if desired."""
        snapshot = {
            "FORBIDDEN_ELEMENTS": copy.deepcopy(config.FORBIDDEN_ELEMENTS),
            "VALIDATION1_CONFIG": copy.deepcopy(config.VALIDATION1_CONFIG),
            "VALIDATION3_CONFIG": copy.deepcopy(config.VALIDATION3_CONFIG),
            "CELL_CONFIG": copy.deepcopy(config.CELL_CONFIG),
            "ELEMENT_COST_USD_PER_KG": copy.deepcopy(config.ELEMENT_COST_USD_PER_KG),
            "PYBAMM_AGING_CYCLES": config.PYBAMM_AGING_CYCLES,
            "RESULTS_DIR": config.RESULTS_DIR,
            "CACHE_DIR": config.CACHE_DIR,
        }
        config.FORBIDDEN_ELEMENTS = set(self.forbidden_elements)
        config.VALIDATION1_CONFIG.update(self.validation1)
        config.VALIDATION3_CONFIG.update(self.validation3)
        config.CELL_CONFIG.update(self.cell)
        config.ELEMENT_COST_USD_PER_KG.update(self.element_cost_usd_per_kg)
        config.PYBAMM_AGING_CYCLES = int(self.pybamm_aging_cycles)
        config.RESULTS_DIR = self.results_dir
        config.CACHE_DIR = self.cache_dir
        return snapshot

    @staticmethod
    def restore_config(snapshot: dict[str, Any]) -> None:
        config.FORBIDDEN_ELEMENTS = snapshot["FORBIDDEN_ELEMENTS"]
        config.VALIDATION1_CONFIG.clear()
        config.VALIDATION1_CONFIG.update(snapshot["VALIDATION1_CONFIG"])
        config.VALIDATION3_CONFIG.clear()
        config.VALIDATION3_CONFIG.update(snapshot["VALIDATION3_CONFIG"])
        config.CELL_CONFIG.clear()
        config.CELL_CONFIG.update(snapshot["CELL_CONFIG"])
        config.ELEMENT_COST_USD_PER_KG.clear()
        config.ELEMENT_COST_USD_PER_KG.update(snapshot["ELEMENT_COST_USD_PER_KG"])
        config.PYBAMM_AGING_CYCLES = snapshot["PYBAMM_AGING_CYCLES"]
        config.RESULTS_DIR = snapshot["RESULTS_DIR"]
        config.CACHE_DIR = snapshot["CACHE_DIR"]

    def require_healthy_env(self, require_cuda: bool = False, deep: bool = False, quiet: bool = False) -> EnvCheckReport:
        """Run mandatory pre-flight environment checks and resolve `device='auto'`."""
        report = assert_env_ready(require_cuda=require_cuda, deep=deep, quiet=quiet)
        if self.device == "auto":
            self.device = report.recommended_device
        return report

    def build_custom_spec(
        self,
        family: str,
        metals: dict[str, float | int],
        candidate_id: str | None = None,
        p_sub: dict[str, float | int] | None = None,
    ) -> CandidateSpec:
        """Build a custom `CandidateSpec` from family ('olivine'|'spinel'|'layered') and metal ratios/counts."""
        fam = family.strip().lower()
        if fam == "olivine":
            tpl = cand_mod._make_olivine_template()
            counts = _normalize_site_counts(metals, 4)
            struct = cand_mod._substitute_sublattice(tpl, "Fe", counts)
            if p_sub:
                p_counts = _normalize_site_counts(p_sub, 4)
                struct = cand_mod._substitute_sublattice(struct, "P", p_counts)
        elif fam == "spinel":
            tpl = cand_mod._make_spinel_template()
            counts = _normalize_site_counts(metals, 8)
            struct = cand_mod._substitute_sublattice(tpl, "Mn", counts)
        elif fam == "layered":
            tpl = cand_mod._make_layered_template()
            counts = _normalize_site_counts(metals, 6)
            struct = cand_mod._substitute_sublattice(tpl, "Ni", counts)
        else:
            raise ValueError(f"Unsupported family '{family}'. Use 'olivine', 'spinel', or 'layered'.")

        cid = candidate_id or f"Custom_{fam}_{'_'.join(f'{k}{v}' for k, v in counts.items())}"
        snapshot = self.apply_to_config()
        try:
            return cand_mod._build_spec(cid, fam, is_benchmark=False, struct=struct)
        finally:
            self.restore_config(snapshot)

    def test_custom(
        self,
        family: str,
        metals: dict[str, float | int],
        candidate_id: str | None = None,
        p_sub: dict[str, float | int] | None = None,
        run_md: bool = False,
        check_env: bool = True,
    ) -> CustomEvaluationResult:
        """End-to-end evaluation of a single custom cathode formula (CHGNet + PyBaMM + optional MD)."""
        if check_env:
            self.require_healthy_env(quiet=True)
        resolved_device = "cuda" if self.device == "auto" else self.device

        snapshot = self.apply_to_config()
        try:
            spec = self.build_custom_spec(family=family, metals=metals, candidate_id=candidate_id, p_sub=p_sub)
            chgnet_res = chgnet_runner.run_chgnet_screening(spec, self.cache_dir, device=resolved_device)
            pybamm_res = pybamm_runner.run_pybamm_cell(
                spec=spec,
                chgnet_res=chgnet_res,
                aging_cycles=self.pybamm_aging_cycles,
            )
            md_res: MDKineticsResult | None = None
            rt_res: RateTempResult | None = None
            if run_md and chgnet_res.validation1_passed:
                md_res = md_kinetics.run_md_diffusivity(chgnet_res, self.cache_dir, device=resolved_device)
                rt_res = rate_temp_validation.run_rate_temp_sensitivity(spec, chgnet_res, md_res)
            return CustomEvaluationResult(
                spec=spec,
                chgnet=chgnet_res,
                pybamm=pybamm_res,
                md=md_res,
                rate_temp=rt_res,
            )
        finally:
            self.restore_config(snapshot)

    def run_screening(
        self,
        check_env: bool = True,
        deep_env_check: bool = False,
    ) -> list[str]:
        """Run the full screening pipeline with this lab's customized profile & pre-flight env check."""
        if check_env:
            self.require_healthy_env(deep=deep_env_check)
        resolved_device = "cuda" if self.device == "auto" else self.device

        from run_pipeline import run_pipeline

        snapshot = self.apply_to_config()
        try:
            pipeline_args = argparse.Namespace(
                mode=self.mode,
                stage=self.stage,
                candidates_file=str(self.candidates_file) if self.candidates_file else None,
                max_raw_cost=self.max_raw_cost,
                min_precursor_score=self.min_precursor_score,
                max_candidates=self.max_candidates,
                device=resolved_device,
                skip_md=self.skip_md,
                top_k=self.top_k,
            )
            return run_pipeline(pipeline_args)
        finally:
            self.restore_config(snapshot)

    @staticmethod
    def precursor_recipe(
        formula: str,
        target_grams: float = 100.0,
        li_excess_pct: float = 5.0,
        route: str = "coprecipitation",
    ) -> list[dict[str, Any]]:
        return compute_precursor_recipe(
            formula=formula,
            target_grams=target_grams,
            li_excess_pct=li_excess_pct,
            route=route,
        )
