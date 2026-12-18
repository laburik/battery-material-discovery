"""Multi-objective Pareto frontier analysis, CSV export, and publication plots."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.schemas import (
    CandidateSpec,
    CHGNetResult,
    MDKineticsResult,
    PyBaMMResult,
    RateTempResult,
)

SUMMARY_COLUMNS: list[str] = [
    "candidate_id",
    "formula",
    "family",
    "is_benchmark",
    "raw_cost_usd_per_kg",
    "precursor_score",
    "validation4_passed",
    "validation4_notes",
    "avg_voltage_v",
    "theoretical_capacity_mah_g",
    "density_g_cm3",
    "volume_change_pct",
    "e_hull_mev_atom",
    "stability_label",
    "validation1_passed",
    "validation1_notes",
    "cell_energy_wh_kg",
    "cell_cost_usd_kwh",
    "cycles_to_80_soh",
    "np_ratio",
    "converged",
    "pybamm_notes",
    "diffusivity_cm2_s_300k",
    "relative_diffusivity_vs_lfp",
    "msd_converged",
    "retention_2c_vs_1c",
    "cycles_25c",
    "cycles_45c",
    "validation3_passed",
    "is_pareto",
    "composite_score",
]

KINETICS_COLUMNS: list[str] = [
    "candidate_id",
    "formula",
    "family",
    "is_benchmark",
    "is_pareto",
    "cell_energy_wh_kg",
    "cell_cost_usd_kwh",
    "cycles_to_80_soh",
    "diffusivity_cm2_s_300k",
    "relative_diffusivity_vs_lfp",
    "md_temps_k",
    "msd_converged",
    "md_notes",
    "wh_kg_0_5c",
    "wh_kg_1c",
    "wh_kg_2c",
    "retention_2c_vs_1c",
    "cycles_25c",
    "cycles_45c",
    "validation3_passed",
    "rate_temp_notes",
]


def _is_finite_pos(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f > 0.0


def _is_eligible(record: dict[str, Any]) -> bool:
    """Return True if a candidate record passed Val 1, Val 4, converged, and has positive metrics."""
    return (
        bool(record.get("validation1_passed", False)) is True
        and bool(record.get("validation4_passed", False)) is True
        and bool(record.get("converged", False)) is True
        and _is_finite_pos(record.get("cell_energy_wh_kg"))
        and _is_finite_pos(record.get("cell_cost_usd_kwh"))
        and _is_finite_pos(record.get("cycles_to_80_soh"))
    )


def _compute_normalized_scores(records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute min-max balanced composite score in [0, 1] across eligible records."""
    eligible = [r for r in records if _is_eligible(r)]
    if not eligible:
        return {}

    energies = [float(r["cell_energy_wh_kg"]) for r in eligible]
    costs = [float(r["cell_cost_usd_kwh"]) for r in eligible]
    cycles = [float(r["cycles_to_80_soh"]) for r in eligible]

    e_min, e_max = min(energies), max(energies)
    c_min, c_max = min(costs), max(costs)
    cy_min, cy_max = min(cycles), max(cycles)

    scores: dict[str, float] = {}
    for r in eligible:
        cid = str(r["candidate_id"])
        e = float(r["cell_energy_wh_kg"])
        c = float(r["cell_cost_usd_kwh"])
        cy = float(r["cycles_to_80_soh"])

        norm_e = (e - e_min) / (e_max - e_min) if e_max > e_min else 1.0
        norm_c = (c_max - c) / (c_max - c_min) if c_max > c_min else 1.0
        norm_cy = (cy - cy_min) / (cy_max - cy_min) if cy_max > cy_min else 1.0
        scores[cid] = (norm_e + norm_c + norm_cy) / 3.0
    return scores


def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True if record `a` strictly Pareto-dominates record `b`."""
    a_cost, b_cost = float(a["cell_cost_usd_kwh"]), float(b["cell_cost_usd_kwh"])
    a_eng, b_eng = float(a["cell_energy_wh_kg"]), float(b["cell_energy_wh_kg"])
    a_cyc, b_cyc = float(a["cycles_to_80_soh"]), float(b["cycles_to_80_soh"])

    no_worse = a_cost <= b_cost and a_eng >= b_eng and a_cyc >= b_cyc
    strictly_better = a_cost < b_cost or a_eng > b_eng or a_cyc > b_cyc
    return no_worse and strictly_better


def compute_pareto_front(records: list[dict[str, Any]]) -> list[str]:
    """Identify non-dominated 3-objective Pareto front candidate IDs.

    Objectives:
      - minimize cell_cost_usd_kwh
      - maximize cell_energy_wh_kg
      - maximize cycles_to_80_soh
    """
    eligible = [r for r in records if _is_eligible(r)]
    if not eligible:
        return []

    scores = _compute_normalized_scores(eligible)
    front: list[dict[str, Any]] = []
    for i, cand in enumerate(eligible):
        dominated = any(
            i != j and _dominates(other, cand) for j, other in enumerate(eligible)
        )
        if not dominated:
            front.append(cand)

    front.sort(
        key=lambda r: (
            scores.get(str(r["candidate_id"]), 0.0),
            float(r["cell_energy_wh_kg"]),
            float(r["cycles_to_80_soh"]),
            -float(r["cell_cost_usd_kwh"]),
        ),
        reverse=True,
    )
    return [str(r["candidate_id"]) for r in front]


def select_top_k_for_kinetics(
    pareto_ids: list[str],
    records: list[dict[str, Any]],
    top_k: int = 5,
    include_lfp: bool = False,
) -> list[str]:
    """Select up to `top_k` best eligible non-benchmark candidates for MD/rate-temp validation.

    Prioritizes non-benchmark Pareto front candidates first, then fills any remaining
    slots with the highest composite-score eligible non-benchmark candidates.
    Optionally appends `"LFP"` if present in `records` and `include_lfp=True`.
    """
    if top_k <= 0:
        selected: list[str] = []
    else:
        scores = _compute_normalized_scores(records)
        eligible_non_bench = [
            r
            for r in records
            if _is_eligible(r) and not bool(r.get("is_benchmark", False))
        ]
        pareto_rank = {cid: idx for idx, cid in enumerate(pareto_ids)}

        pareto_cands = [
            r for r in eligible_non_bench if str(r["candidate_id"]) in pareto_rank
        ]
        pareto_cands.sort(
            key=lambda r: (
                -scores.get(str(r["candidate_id"]), 0.0),
                pareto_rank[str(r["candidate_id"])],
            )
        )

        other_cands = [
            r for r in eligible_non_bench if str(r["candidate_id"]) not in pareto_rank
        ]
        other_cands.sort(
            key=lambda r: (
                scores.get(str(r["candidate_id"]), 0.0),
                float(r["cell_energy_wh_kg"]),
                float(r["cycles_to_80_soh"]),
            ),
            reverse=True,
        )

        ordered = pareto_cands + other_cands
        selected = [str(r["candidate_id"]) for r in ordered[:top_k]]

    if include_lfp and any(str(r.get("candidate_id")) == "LFP" for r in records):
        if "LFP" not in selected:
            selected.append("LFP")

    return selected


def build_candidate_records(
    specs: list[CandidateSpec],
    chgnet_results: dict[str, CHGNetResult],
    pybamm_results: dict[str, PyBaMMResult],
    md_results: dict[str, MDKineticsResult] | None = None,
    rate_temp_results: dict[str, RateTempResult] | None = None,
) -> list[dict[str, Any]]:
    """Merge dataclass outputs into flat per-candidate dictionary records."""
    md_results = md_results or {}
    rate_temp_results = rate_temp_results or {}
    records: list[dict[str, Any]] = []

    for spec in specs:
        cid = spec.candidate_id
        chg = chgnet_results.get(cid)
        pyb = pybamm_results.get(cid)
        md = md_results.get(cid)
        rt = rate_temp_results.get(cid)

        rec: dict[str, Any] = {
            "candidate_id": cid,
            "formula": spec.formula,
            "family": spec.family,
            "is_benchmark": spec.is_benchmark,
            "raw_cost_usd_per_kg": spec.raw_cost_usd_per_kg,
            "precursor_score": spec.precursor_score,
            "validation4_passed": spec.validation4_passed,
            "validation4_notes": spec.validation4_notes,
            "avg_voltage_v": chg.avg_voltage_v if chg else None,
            "theoretical_capacity_mah_g": chg.theoretical_capacity_mah_g if chg else None,
            "density_g_cm3": chg.density_g_cm3 if chg else None,
            "volume_change_pct": chg.volume_change_pct if chg else None,
            "e_hull_mev_atom": chg.e_hull_mev_atom if chg else None,
            "stability_label": chg.stability_label if chg else "",
            "validation1_passed": chg.validation1_passed if chg else False,
            "validation1_notes": chg.validation1_notes if chg else "",
            "cell_energy_wh_kg": pyb.cell_energy_wh_kg if pyb else None,
            "cell_cost_usd_kwh": pyb.cell_cost_usd_kwh if pyb else None,
            "cycles_to_80_soh": pyb.cycles_to_80_soh if pyb else None,
            "np_ratio": pyb.np_ratio if pyb else None,
            "converged": pyb.converged if pyb else False,
            "pybamm_notes": pyb.notes if pyb else "",
            "diffusivity_cm2_s_300k": md.diffusivity_cm2_s_300k if md else None,
            "relative_diffusivity_vs_lfp": md.relative_diffusivity_vs_lfp if md else None,
            "md_temps_k": ",".join(str(t) for t in md.md_temps_k) if md else "",
            "msd_converged": md.msd_converged if md else None,
            "md_notes": md.notes if md else "",
            "wh_kg_0_5c": rt.wh_kg_by_crate.get("0.5C") if rt else None,
            "wh_kg_1c": rt.wh_kg_by_crate.get("1C") if rt else None,
            "wh_kg_2c": rt.wh_kg_by_crate.get("2C") if rt else None,
            "retention_2c_vs_1c": rt.retention_2c_vs_1c if rt else None,
            "cycles_25c": rt.cycles_25c if rt else None,
            "cycles_45c": rt.cycles_45c if rt else None,
            "validation3_passed": rt.validation3_passed if rt else None,
            "rate_temp_notes": rt.notes if rt else "",
        }
        records.append(rec)

    return records


def _render_pareto_plot(
    records: list[dict[str, Any]],
    pareto_ids: list[str],
    output_path: Path,
) -> None:
    """Render high-DPI Cost vs Specific Energy scatter plot colored/sized by cycle life."""
    pareto_set = set(pareto_ids)
    plottable = [
        r
        for r in records
        if bool(r.get("converged", False))
        and _is_finite_pos(r.get("cell_cost_usd_kwh"))
        and _is_finite_pos(r.get("cell_energy_wh_kg"))
        and _is_finite_pos(r.get("cycles_to_80_soh"))
    ]

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    if not plottable:
        ax.text(
            0.5,
            0.5,
            "No converged candidates with valid metrics to plot",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=12,
        )
        ax.set_title("Cathode Screening: Cost vs Specific Energy")
        fig.savefig(output_path, dpi=250, bbox_inches="tight")
        plt.close(fig)
        return

    all_cycles = np.array([float(r["cycles_to_80_soh"]) for r in plottable])
    cy_min, cy_max = float(all_cycles.min()), float(all_cycles.max())

    def _marker_size(cy_val: float) -> float:
        if cy_max > cy_min:
            return 70.0 + 180.0 * ((cy_val - cy_min) / (cy_max - cy_min))
        return 130.0

    non_bench = [r for r in plottable if not bool(r.get("is_benchmark", False))]
    bench = [r for r in plottable if bool(r.get("is_benchmark", False))]

    scatter_mappable = None
    if non_bench:
        nb_x = [float(r["cell_cost_usd_kwh"]) for r in non_bench]
        nb_y = [float(r["cell_energy_wh_kg"]) for r in non_bench]
        nb_c = [float(r["cycles_to_80_soh"]) for r in non_bench]
        nb_s = [_marker_size(cy) for cy in nb_c]
        scatter_mappable = ax.scatter(
            nb_x,
            nb_y,
            c=nb_c,
            s=nb_s,
            cmap="viridis",
            vmin=cy_min,
            vmax=cy_max if cy_max > cy_min else cy_min + 1.0,
            alpha=0.85,
            edgecolors="#222222",
            linewidths=0.7,
            label="Novel Candidates",
            zorder=3,
        )

    bench_markers = {"LFP": "s", "LMO": "^", "NMC111": "D"}
    for r in bench:
        cid = str(r["candidate_id"])
        bx = float(r["cell_cost_usd_kwh"])
        by = float(r["cell_energy_wh_kg"])
        bc = float(r["cycles_to_80_soh"])
        marker = bench_markers.get(cid, "P")
        sc = ax.scatter(
            [bx],
            [by],
            c=[bc],
            s=[_marker_size(bc) * 1.15],
            cmap="viridis",
            vmin=cy_min,
            vmax=cy_max if cy_max > cy_min else cy_min + 1.0,
            marker=marker,
            edgecolors="black",
            linewidths=1.4,
            label=f"Benchmark: {cid}",
            zorder=4,
        )
        if scatter_mappable is None:
            scatter_mappable = sc
        ax.annotate(
            cid,
            (bx, by),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color="#111111",
            zorder=6,
        )

    pareto_recs = [r for r in plottable if str(r["candidate_id"]) in pareto_set]
    if pareto_recs:
        pareto_sorted = sorted(pareto_recs, key=lambda r: float(r["cell_cost_usd_kwh"]))
        px = [float(r["cell_cost_usd_kwh"]) for r in pareto_sorted]
        py = [float(r["cell_energy_wh_kg"]) for r in pareto_sorted]
        ax.plot(
            px,
            py,
            linestyle="--",
            color="crimson",
            linewidth=1.8,
            label="Pareto Frontier",
            zorder=4,
        )
        ax.scatter(
            px,
            py,
            s=260,
            facecolors="none",
            edgecolors="crimson",
            linewidths=2.0,
            zorder=5,
        )
        for r in pareto_sorted:
            cid = str(r["candidate_id"])
            if not bool(r.get("is_benchmark", False)):
                ax.annotate(
                    cid,
                    (float(r["cell_cost_usd_kwh"]), float(r["cell_energy_wh_kg"])),
                    xytext=(6, -11),
                    textcoords="offset points",
                    fontsize=8.5,
                    color="crimson",
                    fontweight="semibold",
                    zorder=6,
                )

    if scatter_mappable is not None:
        cbar = fig.colorbar(scatter_mappable, ax=ax, pad=0.02)
        cbar.set_label("Cycle Life (Cycles to 80% SOH)", fontsize=10)

    ax.set_xlabel("Estimated Cell Cost ($/kWh)", fontsize=11)
    ax.set_ylabel("Cell Specific Energy (Wh/kg)", fontsize=11)
    ax.set_title("Cathode Screening: Cost vs. Specific Energy & Cycle Life", fontsize=12.5)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.9)

    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def _render_top_curves(
    pareto_ids: list[str],
    records: list[dict[str, Any]],
    chgnet_results: dict[str, CHGNetResult],
    pybamm_results: dict[str, PyBaMMResult],
    output_path: Path,
) -> None:
    """Render 1x3 multi-panel figure of OCP V(x), 1C discharge curves, and SOH trajectories."""
    non_bench_pareto = [
        cid
        for cid in pareto_ids
        if not any(
            str(r["candidate_id"]) == cid and bool(r.get("is_benchmark", False))
            for r in records
        )
    ]
    plot_ids = non_bench_pareto[:5]
    if not plot_ids:
        eligible = [
            str(r["candidate_id"])
            for r in records
            if _is_eligible(r) and not bool(r.get("is_benchmark", False))
        ]
        plot_ids = eligible[:5]
    if any(str(r["candidate_id"]) == "LFP" for r in records) or "LFP" in chgnet_results or "LFP" in pybamm_results:
        if "LFP" not in plot_ids:
            plot_ids.append("LFP")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    ax_ocp, ax_dis, ax_soh = axes

    cmap = plt.get_cmap("tab10")
    color_idx = 0
    colors: dict[str, Any] = {}
    for cid in plot_ids:
        if cid == "LFP":
            colors[cid] = "#222222"
        else:
            colors[cid] = cmap(color_idx % 10)
            color_idx += 1

    has_ocp = False
    has_dis = False
    has_soh = False

    for cid in plot_ids:
        ls = "--" if cid == "LFP" else "-"
        lw = 2.1 if cid == "LFP" else 1.8
        color = colors[cid]

        chg = chgnet_results.get(cid)
        if chg and chg.x_grid and chg.ocp_v and len(chg.x_grid) == len(chg.ocp_v):
            ax_ocp.plot(chg.x_grid, chg.ocp_v, linestyle=ls, linewidth=lw, color=color, label=cid)
            has_ocp = True

        pyb = pybamm_results.get(cid)
        if (
            pyb
            and pyb.discharge_q_1c
            and pyb.discharge_v_1c
            and len(pyb.discharge_q_1c) == len(pyb.discharge_v_1c)
        ):
            ax_dis.plot(
                pyb.discharge_q_1c,
                pyb.discharge_v_1c,
                linestyle=ls,
                linewidth=lw,
                color=color,
                label=cid,
            )
            has_dis = True

        if (
            pyb
            and pyb.soh_cycles
            and pyb.soh_values
            and len(pyb.soh_cycles) == len(pyb.soh_values)
        ):
            ax_soh.plot(
                pyb.soh_cycles,
                pyb.soh_values,
                linestyle=ls,
                linewidth=lw,
                color=color,
                label=cid,
            )
            has_soh = True

    ax_ocp.set_title("(a) CHGNet OCP Profile V(x)")
    ax_ocp.set_xlabel("Li Content x")
    ax_ocp.set_ylabel("Open-Circuit Potential (V vs Li/Li+)")
    ax_ocp.grid(True, linestyle=":", alpha=0.55)
    if has_ocp:
        ax_ocp.legend(fontsize=8, loc="best")
    else:
        ax_ocp.text(0.5, 0.5, "No OCP curve data", ha="center", va="center", transform=ax_ocp.transAxes)

    ax_dis.set_title("(b) PyBaMM 1C Discharge Curve")
    ax_dis.set_xlabel("Discharge Capacity (Ah or normalized Q)")
    ax_dis.set_ylabel("Cell Voltage (V)")
    ax_dis.grid(True, linestyle=":", alpha=0.55)
    if has_dis:
        ax_dis.legend(fontsize=8, loc="best")
    else:
        ax_dis.text(0.5, 0.5, "No 1C discharge curve data", ha="center", va="center", transform=ax_dis.transAxes)

    ax_soh.set_title("(c) SOH Degradation Trajectory")
    ax_soh.set_xlabel("Cycle Count")
    ax_soh.set_ylabel("State of Health (SOH)")
    ax_soh.axhline(0.80, color="gray", linestyle=":", linewidth=1.2, label="80% SOH")
    ax_soh.grid(True, linestyle=":", alpha=0.55)
    if has_soh:
        ax_soh.legend(fontsize=8, loc="best")
    else:
        ax_soh.text(0.5, 0.5, "No SOH trajectory data", ha="center", va="center", transform=ax_soh.transAxes)

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def analyze_and_plot(
    specs: list[CandidateSpec],
    chgnet_results: dict[str, CHGNetResult],
    pybamm_results: dict[str, PyBaMMResult],
    md_results: dict[str, MDKineticsResult],
    rate_temp_results: dict[str, RateTempResult],
    results_dir: Path,
) -> list[str]:
    """Compute Pareto front, export summary/top CSVs, and render diagnostic plots."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    records = build_candidate_records(
        specs=specs,
        chgnet_results=chgnet_results,
        pybamm_results=pybamm_results,
        md_results=md_results,
        rate_temp_results=rate_temp_results,
    )
    pareto_ids = compute_pareto_front(records)
    pareto_set = set(pareto_ids)
    scores = _compute_normalized_scores(records)

    for rec in records:
        cid = str(rec["candidate_id"])
        rec["is_pareto"] = cid in pareto_set
        rec["composite_score"] = scores.get(cid)

    summary_df = pd.DataFrame(records, columns=SUMMARY_COLUMNS)
    summary_df.to_csv(results_dir / "candidates_summary.csv", index=False)

    pareto_rank = {cid: idx for idx, cid in enumerate(pareto_ids)}
    pareto_rows = [r for r in records if str(r["candidate_id"]) in pareto_set]
    pareto_rows.sort(key=lambda r: pareto_rank[str(r["candidate_id"])])
    pareto_df = pd.DataFrame(pareto_rows, columns=SUMMARY_COLUMNS)
    pareto_df.to_csv(results_dir / "pareto_top_candidates.csv", index=False)

    kinetics_rows = [
        r
        for r in records
        if str(r["candidate_id"]) in md_results or str(r["candidate_id"]) in rate_temp_results
    ]
    kinetics_df = pd.DataFrame(kinetics_rows, columns=KINETICS_COLUMNS)
    kinetics_df.to_csv(results_dir / "top5_kinetics_validation.csv", index=False)

    _render_pareto_plot(records, pareto_ids, results_dir / "pareto_plot.png")
    _render_top_curves(
        pareto_ids=pareto_ids,
        records=records,
        chgnet_results=chgnet_results,
        pybamm_results=pybamm_results,
        output_path=results_dir / "top_curves.png",
    )

    return pareto_ids
