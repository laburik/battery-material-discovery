"""Programmatic crystallographic cathode candidate generation and Validation 4 filtering."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Iterable

from pymatgen.core import Composition, Lattice, Structure

import config
from src.schemas import CandidateSpec

# Allowed integer oxidation states for charge-neutrality verification
OXIDATION_STATES: dict[str, tuple[int, ...]] = {
    "Li": (1,),
    "O": (-2,),
    "P": (5,),
    "Si": (4,),
    "Fe": (2, 3),
    "Mn": (2, 3, 4),
    "Ni": (2, 3),
    "Co": (3,),
    "Al": (3,),
    "Mg": (2,),
    "Ti": (4,),
}


def _make_olivine_template() -> Structure:
    """Create 28-atom Pnma olivine LiFePO4 baseline (4 Li, 4 Fe, 4 P, 16 O)."""
    struct = Structure.from_spacegroup(
        "Pnma",
        Lattice.orthorhombic(10.33, 6.01, 4.69),
        ["Li", "Fe", "P", "O", "O", "O"],
        [
            [0.0, 0.0, 0.0],
            [0.282, 0.25, 0.974],
            [0.095, 0.25, 0.418],
            [0.097, 0.25, 0.743],
            [0.457, 0.25, 0.206],
            [0.165, 0.046, 0.285],
        ],
    )
    return struct


def _make_spinel_template() -> Structure:
    """Create 28-atom Fd-3m:2 2x1x1 primitive spinel LiMn2O4 (4 Li, 8 Mn, 16 O)."""
    conv = Structure.from_spacegroup(
        "Fd-3m:2",
        Lattice.cubic(8.24),
        ["Li", "Mn", "O"],
        [
            [0.125, 0.125, 0.125],
            [0.5, 0.5, 0.5],
            [0.262, 0.262, 0.262],
        ],
    )
    prim = conv.get_primitive_structure()
    prim.make_supercell([2, 1, 1])
    return prim


def _make_layered_template() -> Structure:
    """Create 24-atom R-3m 2x1x1 layered oxide LiNiO2 baseline (6 Li, 6 Ni, 12 O)."""
    unit = Structure.from_spacegroup(
        "R-3m",
        Lattice.hexagonal(2.86, 14.23),
        ["Li", "Ni", "O"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 0.241],
        ],
    )
    unit.make_supercell([2, 1, 1])
    return unit


def _farthest_first_indices(struct: Structure, indices: list[int]) -> list[int]:
    """Return site indices ordered deterministically by farthest-first spacing."""
    if len(indices) <= 1:
        return list(indices)
    ordered = [indices[0]]
    remaining = list(indices[1:])
    while remaining:
        best_idx = max(
            remaining,
            key=lambda cand: min(struct.get_distance(cand, chosen) for chosen in ordered),
        )
        ordered.append(best_idx)
        remaining.remove(best_idx)
    return ordered


def _substitute_sublattice(
    template: Structure,
    target_element: str,
    replacement_counts: dict[str, int],
) -> Structure:
    """Deterministically substitute sites of `target_element` using well-spaced positions."""
    struct = template.copy()
    target_sites = [i for i, site in enumerate(struct) if site.species_string == target_element]
    total_needed = sum(replacement_counts.values())
    if len(target_sites) != total_needed:
        raise ValueError(
            f"Sublattice size mismatch for {target_element}: "
            f"have {len(target_sites)}, requested {total_needed}."
        )
    ordered_sites = _farthest_first_indices(struct, target_sites)

    # Interleave minor dopants first so they sit at maximally separated positions
    sorted_species = sorted(replacement_counts.items(), key=lambda kv: (kv[1], kv[0]))
    assignments: list[str] = []
    for sp, count in sorted_species:
        assignments.extend([sp] * count)

    for site_idx, sp in zip(ordered_sites, assignments):
        struct.replace(site_idx, sp)
    return struct


def compute_raw_cost_usd_per_kg(composition: Composition) -> float:
    """Compute mass-fraction-weighted raw elemental cost in USD/kg."""
    total_mass = sum(
        amt * Composition(el.symbol).weight for el, amt in composition.items()
    )
    if total_mass <= 0:
        return 0.0
    cost = 0.0
    for el, amt in composition.items():
        mass_frac = (amt * Composition(el.symbol).weight) / total_mass
        unit_cost = config.ELEMENT_COST_USD_PER_KG.get(el.symbol, 25.0)
        cost += mass_frac * unit_cost
    return round(float(cost), 4)


def compute_precursor_score(composition: Composition) -> float:
    """Compute precursor sustainability score in [0, 1] from non-oxygen composition & min bottleneck."""
    non_o_items = [(el.symbol, amt) for el, amt in composition.items() if el.symbol != "O"]
    if not non_o_items:
        return 0.0
    total_amt = sum(amt for _, amt in non_o_items)
    weighted_avg = sum(
        (amt / total_amt) * config.PRECURSOR_SCORES.get(sym, 0.5)
        for sym, amt in non_o_items
    )
    min_score = min(config.PRECURSOR_SCORES.get(sym, 0.5) for sym, _ in non_o_items)
    return round(float(0.6 * weighted_avg + 0.4 * min_score), 4)


def check_charge_neutrality(composition: Composition) -> tuple[bool, str]:
    """Verify exact integer oxidation-state charge neutrality on the formula/unit cell."""
    el_counts: dict[str, int] = {}
    for el, amt in composition.items():
        sym = el.symbol
        if sym not in OXIDATION_STATES:
            return False, f"No known oxidation states for element {sym}"
        int_amt = int(round(amt))
        if abs(amt - int_amt) > 1e-6:
            return False, f"Non-integer stoichiometry {amt} for {sym}"
        el_counts[sym] = int_amt

    reachable: set[int] = {0}
    for sym, count in el_counts.items():
        ox_opts = OXIDATION_STATES[sym]
        for _ in range(count):
            reachable = {q + ox for q in reachable for ox in ox_opts}

    if 0 in reachable:
        return True, "Charge neutral with plausible integer oxidation states"
    return False, f"Charge imbalance for {composition.reduced_formula}"


def validate_candidate_chemistry(
    struct: Structure, is_benchmark: bool
) -> tuple[bool, str]:
    """Run Validation 4: forbidden-element filter (unless benchmark) and charge neutrality."""
    elements = {el.symbol for el in struct.composition.elements}
    forbidden_found = sorted(elements & config.FORBIDDEN_ELEMENTS)

    neutral, neutral_note = check_charge_neutrality(struct.composition)

    if forbidden_found and not is_benchmark:
        return False, f"Forbidden element(s) present: {', '.join(forbidden_found)}"
    if not neutral:
        return False, neutral_note

    if forbidden_found and is_benchmark:
        return (
            True,
            f"Benchmark bypasses forbidden-element filter ({', '.join(forbidden_found)}); {neutral_note}",
        )
    return True, f"Co-free & {neutral_note}"


def _build_spec(
    candidate_id: str,
    family: str,
    is_benchmark: bool,
    struct: Structure,
) -> CandidateSpec:
    """Construct a complete `CandidateSpec` from a candidate structure."""
    comp = struct.composition
    v4_ok, v4_notes = validate_candidate_chemistry(struct, is_benchmark=is_benchmark)
    return CandidateSpec(
        candidate_id=candidate_id,
        formula=comp.reduced_formula,
        family=family,
        is_benchmark=is_benchmark,
        structure_dict=struct.as_dict(),
        raw_cost_usd_per_kg=compute_raw_cost_usd_per_kg(comp),
        precursor_score=compute_precursor_score(comp),
        validation4_passed=v4_ok,
        validation4_notes=v4_notes,
    )


def _build_olivine_spec(
    candidate_id: str,
    template: Structure,
    m_counts: dict[str, int],
    p_counts: dict[str, int] | None = None,
    is_benchmark: bool = False,
) -> CandidateSpec:
    s = _substitute_sublattice(template, "Fe", m_counts)
    if p_counts:
        s = _substitute_sublattice(s, "P", p_counts)
    return _build_spec(candidate_id, "olivine", is_benchmark, s)


def _build_spinel_spec(
    candidate_id: str,
    template: Structure,
    m_counts: dict[str, int],
    is_benchmark: bool = False,
) -> CandidateSpec:
    s = _substitute_sublattice(template, "Mn", m_counts)
    return _build_spec(candidate_id, "spinel", is_benchmark, s)


def _build_layered_spec(
    candidate_id: str,
    template: Structure,
    m_counts: dict[str, int],
    is_benchmark: bool = False,
) -> CandidateSpec:
    s = _substitute_sublattice(template, "Ni", m_counts)
    return _build_spec(candidate_id, "layered", is_benchmark, s)


def _make_broad_specs(
    olivine_tpl: Structure,
    spinel_tpl: Structure,
    layered_tpl: Structure,
    existing_specs: list[CandidateSpec],
) -> list[CandidateSpec]:
    """Enumerate 100+ additional charge-neutral, Co-free candidates across olivine, spinel, and layered."""
    seen_keys: set[tuple[str, str]] = {(s.family, s.formula) for s in existing_specs}
    seen_ids: set[str] = {s.candidate_id for s in existing_specs}
    broad: list[CandidateSpec] = []

    def _try_add(family: str, cid: str, struct: Structure) -> None:
        if cid in seen_ids:
            return
        spec = _build_spec(cid, family, is_benchmark=False, struct=struct)
        key = (family, spec.formula)
        if key in seen_keys or not spec.validation4_passed:
            return
        seen_keys.add(key)
        seen_ids.add(cid)
        broad.append(spec)

    # 1. Olivine (4 M sites + optional P/Si substitution)
    olivine_metals = ("Fe", "Mn", "Ni", "Mg", "Al", "Ti")
    p_variants: list[tuple[str, dict[str, int] | None]] = [
        ("", None),
        ("_Si25", {"P": 3, "Si": 1}),
        ("_Si50", {"P": 2, "Si": 2}),
    ]
    for combo in combinations_with_replacement(olivine_metals, 4):
        counts = dict(Counter(combo))
        # Require at least 2 redox-active TM atoms (Fe/Mn/Ni) and <= 3 distinct M elements
        if counts.get("Fe", 0) + counts.get("Mn", 0) + counts.get("Ni", 0) < 2 or len(counts) > 3:
            continue
        for p_tag, p_counts in p_variants:
            cid = "Olv_" + "_".join(f"{el}{cnt}" for el, cnt in sorted(counts.items())) + p_tag
            s = _substitute_sublattice(olivine_tpl, "Fe", counts)
            if p_counts:
                s = _substitute_sublattice(s, "P", p_counts)
            _try_add("olivine", cid, s)

    # 2. Spinel (8 M sites, Mn-rich >= 4 sites + up to 2 dopants from Ni/Fe/Al/Mg/Ti)
    spinel_dopants = ("Ni", "Fe", "Al", "Mg", "Ti")
    for mn_cnt in (7, 6, 5, 4):
        rem = 8 - mn_cnt
        for combo in combinations_with_replacement(spinel_dopants, rem):
            counts = {"Mn": mn_cnt}
            for el, cnt in Counter(combo).items():
                counts[el] = cnt
            if len(counts) > 3:
                continue
            cid = "Spn_" + "_".join(f"{el}{cnt}" for el, cnt in sorted(counts.items()))
            s = _substitute_sublattice(spinel_tpl, "Mn", counts)
            _try_add("spinel", cid, s)

    # 3. Layered (6 M sites, up to 3 elements from Ni/Mn/Fe/Al/Mg/Ti, >= 3 redox TMs)
    layered_metals = ("Ni", "Mn", "Fe", "Al", "Mg", "Ti")
    for combo in combinations_with_replacement(layered_metals, 6):
        counts = dict(Counter(combo))
        if counts.get("Ni", 0) + counts.get("Mn", 0) + counts.get("Fe", 0) < 3 or len(counts) > 3:
            continue
        # Keep non-redox dopants <= 2 of 6 sites for practical capacity
        if counts.get("Al", 0) + counts.get("Mg", 0) + counts.get("Ti", 0) > 2:
            continue
        cid = "Lay_" + "_".join(f"{el}{cnt}" for el, cnt in sorted(counts.items()))
        s = _substitute_sublattice(layered_tpl, "Ni", counts)
        _try_add("layered", cid, s)

    return broad


def filter_raw_candidates(
    specs: list[CandidateSpec],
    max_raw_cost: float | None = None,
    min_precursor_score: float | None = None,
    max_candidates: int | None = None,
    only_v4_passed: bool = True,
) -> list[CandidateSpec]:
    """Filter non-benchmark candidates on CPU (always keeping mandatory benchmarks)."""
    benchmarks = [s for s in specs if s.is_benchmark]
    others = [s for s in specs if not s.is_benchmark]

    if only_v4_passed:
        others = [s for s in others if s.validation4_passed]
    if max_raw_cost is not None:
        others = [s for s in others if s.raw_cost_usd_per_kg <= float(max_raw_cost)]
    if min_precursor_score is not None:
        others = [s for s in others if s.precursor_score >= float(min_precursor_score)]

    # Deterministic priority order: higher precursor sustainability & lower raw cost first
    others.sort(key=lambda s: (-s.precursor_score, s.raw_cost_usd_per_kg, s.candidate_id))
    if max_candidates is not None and max_candidates >= 0:
        others = others[: int(max_candidates)]

    return benchmarks + others


def save_raw_candidates(specs: list[CandidateSpec], path: Path) -> Path:
    """Save raw CandidateSpec list (including crystal structure_dict) to JSON for staged GPU runs."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "count": len(specs),
        "candidates": [s.to_dict() for s in specs],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_raw_candidates(path: Path) -> list[CandidateSpec]:
    """Load raw CandidateSpec list previously saved by `save_raw_candidates`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["candidates"] if isinstance(raw, dict) and "candidates" in raw else raw
    if not isinstance(items, list):
        raise ValueError(f"Invalid raw candidates file format: {path}")
    return [CandidateSpec.from_dict(item) for item in items]


def generate_candidates(mode: str = "quick") -> list[CandidateSpec]:
    """Generate benchmark + Co-free cathode candidates for 'quick', 'full', or 'broad' screening."""
    if mode not in {"quick", "full", "broad"}:
        raise ValueError(f"Unsupported mode '{mode}'; expected 'quick', 'full', or 'broad'.")

    olivine_tpl = _make_olivine_template()
    spinel_tpl = _make_spinel_template()
    layered_tpl = _make_layered_template()

    # 3 mandatory calibration benchmarks
    specs: list[CandidateSpec] = [
        _build_olivine_spec("LFP", olivine_tpl, {"Fe": 4}, is_benchmark=True),
        _build_spinel_spec("LMO", spinel_tpl, {"Mn": 8}, is_benchmark=True),
        _build_layered_spec("NMC111", layered_tpl, {"Ni": 2, "Mn": 2, "Co": 2}, is_benchmark=True),
    ]

    # Quick-mode core Co-free candidates (5 candidates across all 3 families)
    quick_specs: list[CandidateSpec] = [
        _build_olivine_spec("LMFP_50_50", olivine_tpl, {"Fe": 2, "Mn": 2}),
        _build_olivine_spec("LMFP_25_75", olivine_tpl, {"Fe": 1, "Mn": 3}),
        _build_spinel_spec("LNMO_spinel", spinel_tpl, {"Ni": 2, "Mn": 6}),
        _build_spinel_spec("LMO_Al_12", spinel_tpl, {"Mn": 7, "Al": 1}),
        _build_layered_spec("Layered_Ni50Mn50", layered_tpl, {"Ni": 3, "Mn": 3}),
    ]
    specs.extend(quick_specs)

    if mode == "quick":
        return specs

    # Additional full-mode Co-free candidates (31 more -> 36 Co-free + 3 benchmarks = 39 total)
    full_extra: list[CandidateSpec] = [
        # Olivine family (10 more -> 12 Co-free total)
        _build_olivine_spec("LMFP_75_25", olivine_tpl, {"Fe": 3, "Mn": 1}),
        _build_olivine_spec("LMP", olivine_tpl, {"Mn": 4}),
        _build_olivine_spec("LMFP_Mg25", olivine_tpl, {"Fe": 2, "Mn": 1, "Mg": 1}),
        _build_olivine_spec("LFP_Mg25", olivine_tpl, {"Fe": 3, "Mg": 1}),
        _build_olivine_spec("LMP_Mg25", olivine_tpl, {"Mn": 3, "Mg": 1}),
        _build_olivine_spec("LFNP_50_50", olivine_tpl, {"Fe": 2, "Ni": 2}),
        _build_olivine_spec("LMNP_50_50", olivine_tpl, {"Mn": 2, "Ni": 2}),
        _build_olivine_spec(
            "LMFP_Al25_Si25", olivine_tpl, {"Fe": 2, "Mn": 1, "Al": 1}, p_counts={"P": 3, "Si": 1}
        ),
        _build_olivine_spec(
            "LFP_Al25_Si25", olivine_tpl, {"Fe": 3, "Al": 1}, p_counts={"P": 3, "Si": 1}
        ),
        _build_olivine_spec(
            "LMFP_Ti25_Si50", olivine_tpl, {"Fe": 2, "Mn": 1, "Ti": 1}, p_counts={"P": 2, "Si": 2}
        ),
        # Spinel family (10 more -> 12 Co-free total)
        _build_spinel_spec("LMO_Al_25", spinel_tpl, {"Mn": 6, "Al": 2}),
        _build_spinel_spec("LMO_Fe_12", spinel_tpl, {"Mn": 7, "Fe": 1}),
        _build_spinel_spec("LMO_Fe_25", spinel_tpl, {"Mn": 6, "Fe": 2}),
        _build_spinel_spec("LMO_Ni_12", spinel_tpl, {"Mn": 7, "Ni": 1}),
        _build_spinel_spec("LMO_Mg_12", spinel_tpl, {"Mn": 7, "Mg": 1}),
        _build_spinel_spec("LMO_Ti_12", spinel_tpl, {"Mn": 7, "Ti": 1}),
        _build_spinel_spec("LNMO_Fe_12", spinel_tpl, {"Ni": 2, "Mn": 5, "Fe": 1}),
        _build_spinel_spec("LNMO_Al_12", spinel_tpl, {"Ni": 2, "Mn": 5, "Al": 1}),
        _build_spinel_spec("LNMO_Ti_12", spinel_tpl, {"Ni": 2, "Mn": 5, "Ti": 1}),
        _build_spinel_spec("LMO_Fe1_Al1", spinel_tpl, {"Mn": 6, "Fe": 1, "Al": 1}),
        # Layered family (11 more -> 12 Co-free total)
        _build_layered_spec("Layered_Ni67Mn33", layered_tpl, {"Ni": 4, "Mn": 2}),
        _build_layered_spec("Layered_Ni83Mn17", layered_tpl, {"Ni": 5, "Mn": 1}),
        _build_layered_spec("Layered_Ni83Al17", layered_tpl, {"Ni": 5, "Al": 1}),
        _build_layered_spec("Layered_Ni67Mn17Al17", layered_tpl, {"Ni": 4, "Mn": 1, "Al": 1}),
        _build_layered_spec("Layered_Ni50Mn33Al17", layered_tpl, {"Ni": 3, "Mn": 2, "Al": 1}),
        _build_layered_spec("Layered_Ni50Mn33Fe17", layered_tpl, {"Ni": 3, "Mn": 2, "Fe": 1}),
        _build_layered_spec("Layered_Ni50Mn33Ti17", layered_tpl, {"Ni": 3, "Mn": 2, "Ti": 1}),
        _build_layered_spec("Layered_Ni67Mn17Ti17", layered_tpl, {"Ni": 4, "Mn": 1, "Ti": 1}),
        _build_layered_spec("Layered_Ni50Mn33Mg17", layered_tpl, {"Ni": 3, "Mn": 2, "Mg": 1}),
        _build_layered_spec("Layered_Ni67Fe17Mn17", layered_tpl, {"Ni": 4, "Fe": 1, "Mn": 1}),
        _build_layered_spec("Layered_Ni33Mn33Fe33", layered_tpl, {"Ni": 2, "Mn": 2, "Fe": 2}),
    ]
    specs.extend(full_extra)
    if mode == "broad":
        specs.extend(_make_broad_specs(olivine_tpl, spinel_tpl, layered_tpl, specs))
    return specs
