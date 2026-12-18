"""Locked data contracts shared across all pipeline modules and orchestrator workers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CandidateSpec:
    candidate_id: str
    formula: str
    family: str  # "olivine" | "spinel" | "layered"
    is_benchmark: bool
    structure_dict: dict[str, Any]
    raw_cost_usd_per_kg: float
    precursor_score: float
    validation4_passed: bool
    validation4_notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateSpec:
        return cls(**data)


@dataclass
class CHGNetResult:
    candidate_id: str
    x_grid: list[float]
    ocp_v: list[float]
    avg_voltage_v: float
    theoretical_capacity_mah_g: float
    density_g_cm3: float
    volume_change_pct: float
    e_hull_mev_atom: float
    stability_label: str  # "stable" | "metastable" | "unstable"
    relaxed_half_struct_dict: dict[str, Any]
    validation1_passed: bool
    validation1_notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CHGNetResult:
        return cls(**data)


@dataclass
class PyBaMMResult:
    candidate_id: str
    cell_energy_wh_kg: float
    cell_cost_usd_kwh: float
    cycles_to_80_soh: float
    discharge_v_1c: list[float]
    discharge_q_1c: list[float]
    soh_cycles: list[int]
    soh_values: list[float]
    np_ratio: float
    converged: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PyBaMMResult:
        return cls(**data)


@dataclass
class MDKineticsResult:
    candidate_id: str
    diffusivity_cm2_s_300k: float
    relative_diffusivity_vs_lfp: float
    md_temps_k: list[int]
    msd_converged: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MDKineticsResult:
        return cls(**data)


@dataclass
class RateTempResult:
    candidate_id: str
    wh_kg_by_crate: dict[str, float] = field(default_factory=dict)  # {"0.5C": ..., "1C": ..., "2C": ...}
    retention_2c_vs_1c: float = 0.0
    cycles_25c: float = 0.0
    cycles_45c: float = 0.0
    validation3_passed: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RateTempResult:
        return cls(**data)


@dataclass
class CalibrationReport:
    status: str  # "PASS" | "WARN" | "FAIL"
    benchmarks: list[dict[str, Any]]
    markdown_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationReport:
        return cls(**data)
