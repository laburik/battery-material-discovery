"""CHGNet structure relaxation, convex hull voltage profiling, and phase stability screening."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from chgnet.model import CHGNet
from chgnet.model.dynamics import StructOptimizer
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition, Lattice, Structure

import config
from src.schemas import CHGNetResult, CandidateSpec

logger = logging.getLogger(__name__)

FARADAY_MAH_PER_MOL = 26801.4

# Singleton caches keyed by resolved device string ("cuda" or "cpu")
_MODEL_CACHE: dict[str, CHGNet] = {}
_OPTIMIZER_CACHE: dict[str, StructOptimizer] = {}


def _resolve_device(device: str) -> str:
    """Resolve requested compute device with safe fallback to CPU."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return device


def _get_model_and_optimizer(device: str) -> tuple[CHGNet, StructOptimizer, str]:
    """Lazy-load and cache CHGNet model and StructOptimizer singleton per device."""
    resolved = _resolve_device(device)
    if resolved in _MODEL_CACHE and resolved in _OPTIMIZER_CACHE:
        return _MODEL_CACHE[resolved], _OPTIMIZER_CACHE[resolved], resolved

    try:
        model = CHGNet.load(use_device=resolved, verbose=False)
        optimizer = StructOptimizer(model=model, use_device=resolved)
    except Exception as exc:
        if resolved != "cpu":
            logger.warning("CHGNet init failed on %s (%s); falling back to CPU.", resolved, exc)
            resolved = "cpu"
            if resolved in _MODEL_CACHE and resolved in _OPTIMIZER_CACHE:
                return _MODEL_CACHE[resolved], _OPTIMIZER_CACHE[resolved], resolved
            model = CHGNet.load(use_device=resolved, verbose=False)
            optimizer = StructOptimizer(model=model, use_device=resolved)
        else:
            raise

    _MODEL_CACHE[resolved] = model
    _OPTIMIZER_CACHE[resolved] = optimizer
    return model, optimizer, resolved


def _relax_structure(
    optimizer: StructOptimizer,
    struct: Structure,
    fmax: float = 0.08,
    steps: int = 80,
    relax_cell: bool = True,
) -> tuple[Structure, float]:
    """Relax a structure with CHGNet StructOptimizer and return (final_structure, energy_eV)."""
    try:
        out = optimizer.relax(
            struct.copy(),
            fmax=fmax,
            steps=steps,
            relax_cell=relax_cell,
            verbose=False,
        )
    except Exception:
        out = optimizer.relax(
            struct.copy(),
            fmax=fmax,
            steps=steps,
            relax_cell=relax_cell,
            assign_magmoms=False,
            verbose=False,
        )
    final_struct = out["final_structure"]
    energy_ev = float(out["trajectory"].energies[-1])
    return final_struct, energy_ev


def _build_p4o10_crystal() -> Structure:
    """Construct a 14-atom P4O10 (P2O5) molecular crystal without overlapping sites."""
    p_pts = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) * 0.90
    o_br = []
    for i in range(4):
        for j in range(i + 1, 4):
            mid = 0.5 * (p_pts[i] + p_pts[j])
            o_br.append(mid / np.linalg.norm(mid) * 1.48)
    o_term = [pt / np.linalg.norm(pt) * (np.linalg.norm(pt) + 1.43) for pt in p_pts]
    coords = np.vstack([p_pts, o_br, o_term]) + 4.5
    return Structure(Lattice.cubic(9.0), ["P"] * 4 + ["O"] * 10, coords, coords_are_cartesian=True)


def _build_reference_structures() -> dict[str, tuple[Structure, bool]]:
    """Return {phase_name: (Structure, relax_cell)} for elemental and compound reference phases."""
    # Elemental terminal phases (required by pymatgen PhaseDiagram)
    li_bcc = Structure.from_spacegroup("Im-3m", Lattice.cubic(3.49), ["Li"], [[0, 0, 0]])
    fe_bcc = Structure.from_spacegroup("Im-3m", Lattice.cubic(2.87), ["Fe"], [[0, 0, 0]])
    mn_fcc = Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.86), ["Mn"], [[0, 0, 0]]).get_primitive_structure()
    ni_fcc = Structure.from_spacegroup("Fm-3m", Lattice.cubic(3.52), ["Ni"], [[0, 0, 0]]).get_primitive_structure()
    co_hcp = Structure.from_spacegroup("P6_3/mmc", Lattice.hexagonal(2.51, 4.07), ["Co"], [[1 / 3, 2 / 3, 0.25]])
    al_fcc = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.05), ["Al"], [[0, 0, 0]]).get_primitive_structure()
    ti_hcp = Structure.from_spacegroup("P6_3/mmc", Lattice.hexagonal(2.95, 4.68), ["Ti"], [[1 / 3, 2 / 3, 0.25]])
    mg_hcp = Structure.from_spacegroup("P6_3/mmc", Lattice.hexagonal(3.21, 5.21), ["Mg"], [[1 / 3, 2 / 3, 0.25]])
    si_dia = Structure.from_spacegroup("Fd-3m:2", Lattice.cubic(5.43), ["Si"], [[0.125, 0.125, 0.125]]).get_primitive_structure()
    p_blk = Structure.from_spacegroup("Cmce", Lattice.orthorhombic(3.31, 10.48, 4.38), ["P"], [[0, 0.101, 0.080]]).get_primitive_structure()
    o2_box = Structure(Lattice.cubic(10.0), ["O", "O"], [[5.0, 5.0, 4.395], [5.0, 5.0, 5.605]], coords_are_cartesian=True)

    # Binary and ternary compound phases
    li2o = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.61), ["O", "Li"], [[0, 0, 0], [0.25, 0.25, 0.25]]).get_primitive_structure()
    feo = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.33), ["Fe", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()
    mno = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.44), ["Mn", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()
    nio = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.18), ["Ni", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()
    coo = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.26), ["Co", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()
    mgo = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]).get_primitive_structure()

    fe2o3 = Structure.from_spacegroup("R-3c", Lattice.hexagonal(5.035, 13.75), ["Fe", "O"], [[0, 0, 0.355], [0.306, 0, 0.25]]).get_primitive_structure()
    al2o3 = Structure.from_spacegroup("R-3c", Lattice.hexagonal(4.76, 12.99), ["Al", "O"], [[0, 0, 0.352], [0.306, 0, 0.25]]).get_primitive_structure()
    mn2o3 = Structure.from_spacegroup("R-3c", Lattice.hexagonal(5.08, 13.85), ["Mn", "O"], [[0, 0, 0.355], [0.306, 0, 0.25]]).get_primitive_structure()

    mno2 = Structure.from_spacegroup("P4_2/mnm", Lattice.tetragonal(4.40, 2.87), ["Mn", "O"], [[0, 0, 0], [0.305, 0.305, 0]])
    tio2 = Structure.from_spacegroup("P4_2/mnm", Lattice.tetragonal(4.59, 2.96), ["Ti", "O"], [[0, 0, 0], [0.305, 0.305, 0]])
    sio2 = Structure.from_spacegroup("P4_2/mnm", Lattice.tetragonal(4.18, 2.67), ["Si", "O"], [[0, 0, 0], [0.306, 0.306, 0]])
    p2o5 = _build_p4o10_crystal()

    li3po4 = Structure.from_spacegroup(
        "Pnma",
        Lattice.orthorhombic(10.49, 6.12, 4.93),
        ["Li", "Li", "P", "O", "O", "O"],
        [[0.163, 0.5, 0.312], [0.422, 0.75, 0.197], [0.412, 0.25, 0.308], [0.056, 0.75, 0.291], [0.34, 0.75, 0.733], [0.34, 0.047, 0.196]],
    )
    fepo4 = Structure.from_spacegroup(
        "Pnma",
        Lattice.orthorhombic(9.81, 5.79, 4.78),
        ["Fe", "P", "O", "O", "O"],
        [[0.277, 0.25, 0.946], [0.094, 0.25, 0.396], [0.121, 0.25, 0.708], [0.440, 0.25, 0.163], [0.167, 0.043, 0.245]],
    )
    mnpo4 = Structure.from_spacegroup(
        "Pnma",
        Lattice.orthorhombic(9.69, 5.92, 4.78),
        ["Mn", "P", "O", "O", "O"],
        [[0.277, 0.25, 0.946], [0.094, 0.25, 0.396], [0.121, 0.25, 0.708], [0.440, 0.25, 0.163], [0.167, 0.043, 0.245]],
    )
    lifepo4 = Structure.from_spacegroup(
        "Pnma",
        Lattice.orthorhombic(10.33, 6.01, 4.69),
        ["Li", "Fe", "P", "O", "O", "O"],
        [[0, 0, 0], [0.282, 0.25, 0.974], [0.095, 0.25, 0.418], [0.097, 0.25, 0.743], [0.457, 0.25, 0.206], [0.165, 0.046, 0.285]],
    )
    limn2o4 = Structure.from_spacegroup(
        "Fd-3m:2",
        Lattice.cubic(8.24),
        ["Li", "Mn", "O"],
        [[0.125, 0.125, 0.125], [0.5, 0.5, 0.5], [0.262, 0.262, 0.262]],
    ).get_primitive_structure()
    linio2 = Structure.from_spacegroup(
        "R-3m",
        Lattice.hexagonal(2.86, 14.23),
        ["Li", "Ni", "O"],
        [[0, 0, 0], [0, 0, 0.5], [0, 0, 0.241]],
    )
    limnpo4 = Structure.from_spacegroup(
        "Pnma",
        Lattice.orthorhombic(10.45, 6.10, 4.74),
        ["Li", "Mn", "P", "O", "O", "O"],
        [[0, 0, 0], [0.282, 0.25, 0.974], [0.095, 0.25, 0.418], [0.097, 0.25, 0.743], [0.457, 0.25, 0.206], [0.165, 0.046, 0.285]],
    )
    lialo2 = Structure.from_spacegroup(
        "R-3m",
        Lattice.hexagonal(2.80, 14.21),
        ["Li", "Al", "O"],
        [[0, 0, 0], [0, 0, 0.5], [0, 0, 0.241]],
    )
    lifeo2 = Structure.from_spacegroup(
        "R-3m",
        Lattice.hexagonal(2.96, 14.50),
        ["Li", "Fe", "O"],
        [[0, 0, 0], [0, 0, 0.5], [0, 0, 0.241]],
    )
    litio2 = Structure.from_spacegroup(
        "R-3m",
        Lattice.hexagonal(2.95, 14.40),
        ["Li", "Ti", "O"],
        [[0, 0, 0], [0, 0, 0.5], [0, 0, 0.241]],
    )
    # Spinel-like Li2MnO3 proxy (monoclinic/cubic Li-rich Mn oxide 2:1:3 -> Li4Mn2O6)
    li2mno3 = Structure.from_spacegroup(
        "C2/m",
        Lattice.monoclinic(4.94, 8.53, 5.03, 109.46),
        ["Li", "Li", "Li", "Mn", "O", "O"],
        [[0, 0.5, 0], [0, 0.66, 0.5], [0, 0, 0.5], [0, 0.167, 0], [0.22, 0, 0.23], [0.25, 0.32, 0.22]],
    )

    # Additional competing layered, peroxide, phosphate, spinel, and ilmenite phases (+23 phases)
    limno2 = Structure.from_spacegroup("R-3m", Lattice.hexagonal(2.89, 14.30), ["Li", "Mn", "O"], [[0, 0, 0], [0, 0, 0.5], [0, 0, 0.241]])
    licoo2 = Structure.from_spacegroup("R-3m", Lattice.hexagonal(2.82, 14.05), ["Li", "Co", "O"], [[0, 0, 0], [0, 0, 0.5], [0, 0, 0.240]])
    li2nio2 = Structure.from_spacegroup("P-3m1", Lattice.hexagonal(3.09, 5.08), ["Ni", "Li", "O"], [[0, 0, 0], [1 / 3, 2 / 3, 0.64], [1 / 3, 2 / 3, 0.23]])
    li2o2 = Structure.from_spacegroup("P6_3/mmc", Lattice.hexagonal(3.14, 7.65), ["Li", "Li", "O"], [[0, 0, 0], [1 / 3, 2 / 3, 0.25], [1 / 3, 2 / 3, 0.65]])
    alpo4 = Structure.from_spacegroup("P3_121", Lattice.hexagonal(4.94, 10.95), ["Al", "P", "O", "O"], [[0.466, 0, 1 / 3], [0.467, 0, 5 / 6], [0.416, 0.292, 0.398], [0.416, 0.257, 0.884]])

    def _spinel(a_el: str, b_el: str, a_lat: float = 8.30) -> Structure:
        return Structure.from_spacegroup(
            "Fd-3m:2",
            Lattice.cubic(a_lat),
            [a_el, b_el, "O"],
            [[0.125, 0.125, 0.125], [0.5, 0.5, 0.5], [0.262, 0.262, 0.262]],
        ).get_primitive_structure()

    def _ilmenite(a_el: str, b_el: str, a_lat: float = 5.10, c_lat: float = 14.10) -> Structure:
        return Structure.from_spacegroup(
            "R-3",
            Lattice.hexagonal(a_lat, c_lat),
            [a_el, b_el, "O"],
            [[0, 0, 0.355], [0, 0, 0.146], [0.317, 0.023, 0.245]],
        ).get_primitive_structure()

    return {
        "Li_bcc": (li_bcc, True),
        "Fe": (fe_bcc, True),
        "Mn": (mn_fcc, True),
        "Ni": (ni_fcc, True),
        "Co": (co_hcp, True),
        "Al": (al_fcc, True),
        "Ti": (ti_hcp, True),
        "Mg": (mg_hcp, True),
        "Si": (si_dia, True),
        "P": (p_blk, True),
        "O2": (o2_box, False),
        "Li2O": (li2o, True),
        "Li2O2": (li2o2, True),
        "FeO": (feo, True),
        "Fe2O3": (fe2o3, True),
        "MnO": (mno, True),
        "MnO2": (mno2, True),
        "Mn2O3": (mn2o3, True),
        "NiO": (nio, True),
        "CoO": (coo, True),
        "Al2O3": (al2o3, True),
        "TiO2": (tio2, True),
        "MgO": (mgo, True),
        "SiO2": (sio2, True),
        "P2O5": (p2o5, False),
        "Li3PO4": (li3po4, True),
        "FePO4": (fepo4, True),
        "MnPO4": (mnpo4, True),
        "AlPO4": (alpo4, True),
        "LiFePO4": (lifepo4, True),
        "LiMnPO4": (limnpo4, True),
        "LiMn2O4": (limn2o4, True),
        "LiNiO2": (linio2, True),
        "LiMnO2": (limno2, True),
        "LiCoO2": (licoo2, True),
        "Li2NiO2": (li2nio2, True),
        "LiAlO2": (lialo2, True),
        "LiFeO2": (lifeo2, True),
        "LiTiO2": (litio2, True),
        "Li2MnO3": (li2mno3, True),
        # Competing spinels
        "Fe3O4": (_spinel("Fe", "Fe", 8.39), True),
        "Mn3O4": (_spinel("Mn", "Mn", 8.45), True),
        "Ni3O4": (_spinel("Ni", "Ni", 8.15), True),
        "Co3O4": (_spinel("Co", "Co", 8.08), True),
        "MgFe2O4": (_spinel("Mg", "Fe", 8.38), True),
        "MgMn2O4": (_spinel("Mg", "Mn", 8.40), True),
        "MgAl2O4": (_spinel("Mg", "Al", 8.08), True),
        "MgTi2O4": (_spinel("Mg", "Ti", 8.50), True),
        "NiFe2O4": (_spinel("Ni", "Fe", 8.34), True),
        "NiMn2O4": (_spinel("Ni", "Mn", 8.39), True),
        "NiAl2O4": (_spinel("Ni", "Al", 8.05), True),
        "FeAl2O4": (_spinel("Fe", "Al", 8.15), True),
        "MnAl2O4": (_spinel("Mn", "Al", 8.20), True),
        "LiTi2O4": (_spinel("Li", "Ti", 8.40), True),
        # Competing ilmenites
        "FeTiO3": (_ilmenite("Fe", "Ti", 5.09, 14.09), True),
        "MnTiO3": (_ilmenite("Mn", "Ti", 5.14, 14.29), True),
        "NiTiO3": (_ilmenite("Ni", "Ti", 5.03, 13.79), True),
        "MgTiO3": (_ilmenite("Mg", "Ti", 5.05, 13.90), True),
    }


def get_reference_phases(cache_dir: Path, device: str = "cuda") -> dict[str, dict[str, Any]]:
    """Compute or load CHGNet-relaxed reference phase energies cached in reference_phases.json."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ref_path = cache_dir / "reference_phases.json"

    cached: dict[str, dict[str, Any]] = {}
    if ref_path.exists():
        cached = json.loads(ref_path.read_text(encoding="utf-8"))

    ref_defs = _build_reference_structures()
    missing = [name for name in ref_defs if name not in cached]
    if not missing:
        return cached

    _, optimizer, _ = _get_model_and_optimizer(device)
    for name in missing:
        struct, relax_cell = ref_defs[name]
        final_s, energy_ev = _relax_structure(optimizer, struct, fmax=0.08, steps=80, relax_cell=relax_cell)
        cached[name] = {
            "composition": final_s.composition.as_dict(),
            "energy": float(energy_ev),
            "n_atoms": len(final_s),
        }
    ref_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    return cached


def _li_removal_order(struct: Structure) -> list[int]:
    """Return Li site indices ordered deterministically by farthest-first spacing."""
    li_indices = [i for i, site in enumerate(struct) if site.species_string == "Li"]
    if len(li_indices) <= 1:
        return li_indices
    ordered = [li_indices[0]]
    remaining = list(li_indices[1:])
    while remaining:
        best = max(
            remaining,
            key=lambda idx: min(struct.get_distance(idx, chosen) for chosen in ordered),
        )
        ordered.append(best)
        remaining.remove(best)
    return ordered


def _lower_convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Compute lower convex hull of 2D points (x, y) sorted by x ascending."""
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    # Deduplicate identical x by keeping minimum energy y
    dedup: list[tuple[float, float]] = []
    for x, y in pts:
        if dedup and abs(x - dedup[-1][0]) < 1e-9:
            if y < dedup[-1][1]:
                dedup[-1] = (x, y)
        else:
            dedup.append((x, y))

    if len(dedup) <= 2:
        return dedup

    hull: list[tuple[float, float]] = []
    for pt in dedup:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = pt
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross <= 1e-12:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def compute_voltage_profile(
    x_values: list[float],
    energies_ev: list[float],
    e_li_bcc_per_atom: float,
    lithiated_molar_mass_g_mol: float,
    lithiated_volume_a3: float,
    delithiated_volume_a3: float,
    n_li_full: int,
) -> dict[str, Any]:
    """Compute monotonic convex-hull OCP curve, average voltage, active capacity, and volume change."""
    if len(x_values) != len(energies_ev) or len(x_values) < 2:
        raise ValueError("Need at least two (x, energy) points to compute voltage profile.")
    if n_li_full <= 0 or lithiated_molar_mass_g_mol <= 0:
        raise ValueError("n_li_full and lithiated_molar_mass_g_mol must be positive.")

    # Locate x=0 host energy
    pairs = sorted(zip(x_values, energies_ev), key=lambda t: t[0])
    x0, e_host = pairs[0]
    if abs(x0) > 1e-6:
        raise ValueError(f"Delithiated host endpoint x=0.0 required, got min x={x0}.")

    # Formation energy per Li formula unit relative to Host + Li_bcc
    hull_input = [
        (float(x), (float(e) - float(e_host) - float(x) * n_li_full * e_li_bcc_per_atom) / n_li_full)
        for x, e in pairs
    ]
    hull = _lower_convex_hull(hull_input)

    segments: list[tuple[float, float, float]] = []
    for (xa, ya), (xb, yb) in zip(hull[:-1], hull[1:]):
        dx = xb - xa
        if dx <= 1e-9:
            continue
        v = -(yb - ya) / dx
        segments.append((xa, xb, float(v)))

    # Enforce numerical non-increasing monotonicity on segment voltages
    for i in range(1, len(segments)):
        xa, xb, v = segments[i]
        prev_v = segments[i - 1][2]
        if v > prev_v:
            segments[i] = (xa, xb, prev_v)

    # Evaluate on clean 21-point grid x in [0.0, 0.05, ..., 1.0]
    x_grid = [round(i * 0.05, 4) for i in range(21)]
    ocp_v: list[float] = []
    for xg in x_grid:
        v_val = segments[-1][2]
        for xa, xb, v in segments:
            if xg <= xb + 1e-9:
                v_val = v
                break
        ocp_v.append(round(float(v_val), 4))

    # Capacity-weighted average voltage in [2.0, 5.0] V
    in_wide = [(xa, xb, v) for xa, xb, v in segments if 2.0 <= v <= 5.0]
    if in_wide:
        tot_dx = sum(xb - xa for xa, xb, _ in in_wide)
        avg_v = sum(v * (xb - xa) for xa, xb, v in in_wide) / tot_dx
    else:
        tot_dx = sum(xb - xa for xa, xb, _ in segments)
        avg_v = sum(v * (xb - xa) for xa, xb, v in segments) / max(tot_dx, 1e-9)

    # Active capacity within [2.5, 4.6] V window
    active_dx = sum(xb - xa for xa, xb, v in segments if 2.5 <= v <= 4.6)
    n_li_active = n_li_full * active_dx
    cap_mah_g = FARADAY_MAH_PER_MOL * n_li_active / lithiated_molar_mass_g_mol

    vol_change_pct = (
        abs(lithiated_volume_a3 - delithiated_volume_a3) / lithiated_volume_a3 * 100.0
        if lithiated_volume_a3 > 0
        else 0.0
    )

    return {
        "x_grid": x_grid,
        "ocp_v": ocp_v,
        "avg_voltage_v": round(float(avg_v), 4),
        "theoretical_capacity_mah_g": round(float(cap_mah_g), 2),
        "volume_change_pct": round(float(vol_change_pct), 2),
        "segments": segments,
    }


def _evaluate_validation1(
    e_hull_mev_atom: float,
    volume_change_pct: float,
    avg_voltage_v: float,
    theoretical_capacity_mah_g: float,
) -> tuple[str, bool, str]:
    """Classify stability and evaluate Validation 1 gates from config.VALIDATION1_CONFIG."""
    cfg = config.VALIDATION1_CONFIG
    if e_hull_mev_atom <= cfg["e_hull_stable_mev"]:
        stability_label = "stable"
    elif e_hull_mev_atom <= cfg["e_hull_metastable_mev"]:
        stability_label = "metastable"
    else:
        stability_label = "unstable"

    failures: list[str] = []
    if e_hull_mev_atom > cfg["e_hull_metastable_mev"]:
        failures.append(f"E_hull={e_hull_mev_atom:.1f}>{cfg['e_hull_metastable_mev']:.0f} meV/atom")
    if volume_change_pct > cfg["max_volume_change_pct"]:
        failures.append(f"dV={volume_change_pct:.1f}%>{cfg['max_volume_change_pct']:.0f}%")
    if not (cfg["min_voltage_v"] <= avg_voltage_v <= cfg["max_voltage_v"]):
        failures.append(
            f"V_avg={avg_voltage_v:.2f}V outside [{cfg['min_voltage_v']:.1f},{cfg['max_voltage_v']:.1f}]V"
        )
    if theoretical_capacity_mah_g < cfg["min_capacity_mah_g"]:
        failures.append(f"Cap={theoretical_capacity_mah_g:.1f}<{cfg['min_capacity_mah_g']:.0f} mAh/g")

    if not failures:
        return stability_label, True, f"Passed all Validation 1 gates ({stability_label})"
    return stability_label, False, "; ".join(failures)


def _compute_ehull_mev(
    composition: Composition,
    energy_ev: float,
    ref_phases: dict[str, dict[str, Any]],
) -> float:
    """Compute self-consistent E_hull (meV/atom) against CHGNet-relaxed reference phases."""
    cand_elements = set(composition.elements)
    pd_entries = []
    for name, info in ref_phases.items():
        comp = Composition.from_dict(info["composition"])
        if set(comp.elements).issubset(cand_elements):
            pd_entries.append(PDEntry(comp, float(info["energy"]), name=name))

    pd = PhaseDiagram(pd_entries)
    e_hull_ev_atom = max(
        0.0,
        float(
            pd.get_e_above_hull(
                PDEntry(composition, float(energy_ev)),
                allow_negative=True,
            )
        ),
    )
    return round(e_hull_ev_atom * 1000.0, 2)


def _load_full_energies(cache_dir: Path) -> dict[str, dict[str, Any]]:
    path = cache_dir / "full_energies.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_full_energies(cache_dir: Path, data: dict[str, dict[str, Any]]) -> None:
    path = cache_dir / "full_energies.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_chgnet_screening(
    spec: CandidateSpec,
    cache_dir: Path,
    device: str = "cuda",
) -> CHGNetResult:
    """Relax 5 delithiation states with CHGNet, compute E_hull, OCP curve, and Validation 1."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{spec.candidate_id}.json"
    if cache_file.exists():
        cached = CHGNetResult.from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
        # Lightweight re-evaluation against updated reference phases & Validation 1 thresholds
        # without re-running 5-point delithiation relaxations.
        if spec.structure_dict:
            ref_phases = get_reference_phases(cache_dir, device=device)
            full_energies = _load_full_energies(cache_dir)
            if spec.candidate_id not in full_energies:
                _, optimizer, _ = _get_model_and_optimizer(device)
                relaxed_full, e_full = _relax_structure(
                    optimizer,
                    Structure.from_dict(spec.structure_dict),
                    fmax=0.08,
                    steps=80,
                    relax_cell=True,
                )
                full_energies[spec.candidate_id] = {
                    "composition": relaxed_full.composition.as_dict(),
                    "energy": float(e_full),
                    "n_atoms": len(relaxed_full),
                }
                _save_full_energies(cache_dir, full_energies)
            fe_info = full_energies[spec.candidate_id]
            new_ehull = _compute_ehull_mev(
                Composition.from_dict(fe_info["composition"]),
                float(fe_info["energy"]),
                ref_phases,
            )
            new_label, new_passed, new_notes = _evaluate_validation1(
                e_hull_mev_atom=new_ehull,
                volume_change_pct=cached.volume_change_pct,
                avg_voltage_v=cached.avg_voltage_v,
                theoretical_capacity_mah_g=cached.theoretical_capacity_mah_g,
            )
            if (
                new_ehull != cached.e_hull_mev_atom
                or new_label != cached.stability_label
                or new_passed != cached.validation1_passed
                or new_notes != cached.validation1_notes
            ):
                cached.e_hull_mev_atom = new_ehull
                cached.stability_label = new_label
                cached.validation1_passed = new_passed
                cached.validation1_notes = new_notes
                cache_file.write_text(json.dumps(cached.to_dict(), indent=2), encoding="utf-8")
        return cached

    _, optimizer, _ = _get_model_and_optimizer(device)
    ref_phases = get_reference_phases(cache_dir, device=device)

    li_ref = ref_phases["Li_bcc"]
    e_li_bcc_per_atom = float(li_ref["energy"]) / float(li_ref["n_atoms"])

    full_struct = Structure.from_dict(spec.structure_dict)
    li_order = _li_removal_order(full_struct)
    n_li_full = len(li_order)
    if n_li_full == 0:
        raise ValueError(f"Candidate {spec.candidate_id} contains no Li atoms.")

    target_counts = sorted({round(frac * n_li_full) for frac in (1.0, 0.75, 0.5, 0.25, 0.0)}, reverse=True)
    if target_counts[0] != n_li_full:
        target_counts[0] = n_li_full
    if target_counts[-1] != 0:
        target_counts.append(0)

    x_values: list[float] = []
    energies_ev: list[float] = []
    relaxed_by_n: dict[int, tuple[Structure, float]] = {}

    for n_keep in target_counts:
        s_work = full_struct.copy()
        n_remove = n_li_full - n_keep
        if n_remove > 0:
            s_work.remove_sites(li_order[:n_remove])
        relaxed_s, energy_ev = _relax_structure(optimizer, s_work, fmax=0.08, steps=80, relax_cell=True)
        x_frac = n_keep / n_li_full
        x_values.append(x_frac)
        energies_ev.append(energy_ev)
        relaxed_by_n[n_keep] = (relaxed_s, energy_ev)

    relaxed_full, e_full = relaxed_by_n[n_li_full]
    relaxed_empty, _ = relaxed_by_n[0]
    half_n = min(relaxed_by_n.keys(), key=lambda n: abs((n / n_li_full) - 0.5))
    relaxed_half, _ = relaxed_by_n[half_n]

    profile = compute_voltage_profile(
        x_values=x_values,
        energies_ev=energies_ev,
        e_li_bcc_per_atom=e_li_bcc_per_atom,
        lithiated_molar_mass_g_mol=float(relaxed_full.composition.weight),
        lithiated_volume_a3=float(relaxed_full.volume),
        delithiated_volume_a3=float(relaxed_empty.volume),
        n_li_full=n_li_full,
    )

    # Energy above hull in chemical subsystem of the lithiated candidate
    full_energies = _load_full_energies(cache_dir)
    full_energies[spec.candidate_id] = {
        "composition": relaxed_full.composition.as_dict(),
        "energy": float(e_full),
        "n_atoms": len(relaxed_full),
    }
    _save_full_energies(cache_dir, full_energies)

    e_hull_mev_atom = _compute_ehull_mev(relaxed_full.composition, float(e_full), ref_phases)

    stability_label, v1_passed, v1_notes = _evaluate_validation1(
        e_hull_mev_atom=e_hull_mev_atom,
        volume_change_pct=profile["volume_change_pct"],
        avg_voltage_v=profile["avg_voltage_v"],
        theoretical_capacity_mah_g=profile["theoretical_capacity_mah_g"],
    )

    result = CHGNetResult(
        candidate_id=spec.candidate_id,
        x_grid=profile["x_grid"],
        ocp_v=profile["ocp_v"],
        avg_voltage_v=profile["avg_voltage_v"],
        theoretical_capacity_mah_g=profile["theoretical_capacity_mah_g"],
        density_g_cm3=round(float(relaxed_full.density), 3),
        volume_change_pct=profile["volume_change_pct"],
        e_hull_mev_atom=e_hull_mev_atom,
        stability_label=stability_label,
        relaxed_half_struct_dict=relaxed_half.as_dict(),
        validation1_passed=v1_passed,
        validation1_notes=v1_notes,
    )
    cache_file.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result
