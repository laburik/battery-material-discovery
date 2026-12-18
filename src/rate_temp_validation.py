"""Validation 3: Multi-C-rate capability and elevated-temperature aging sensitivity."""

from __future__ import annotations

import config
from src.pybamm_runner import run_pybamm_cell
from src.schemas import CHGNetResult, CandidateSpec, MDKineticsResult, RateTempResult


def run_rate_temp_sensitivity(
    spec: CandidateSpec,
    chgnet_res: CHGNetResult,
    md_res: MDKineticsResult,
) -> RateTempResult:
    """Evaluate 0.5C/1C/2C rate capability at 25 C and cycle aging at 25 C vs 45 C."""
    d_override = (
        float(md_res.diffusivity_cm2_s_300k)
        if md_res.diffusivity_cm2_s_300k > 0.0
        else None
    )

    rate_map = [("0.5C", 0.5), ("1C", 1.0), ("2C", 2.0)]
    wh_kg_by_crate: dict[str, float] = {}
    failed_runs: list[str] = []

    for label, crate in rate_map:
        res = run_pybamm_cell(
            spec=spec,
            chgnet_res=chgnet_res,
            diffusivity_override=d_override,
            c_rate=crate,
            ambient_temp_c=25.0,
            run_aging=False,
        )
        wh_kg_by_crate[label] = float(res.cell_energy_wh_kg) if res.converged else 0.0
        if not res.converged:
            failed_runs.append(f"{label}@25C")

    wh_1c = wh_kg_by_crate.get("1C", 0.0)
    wh_2c = wh_kg_by_crate.get("2C", 0.0)
    retention_2c_vs_1c = float(wh_2c / wh_1c) if (wh_1c > 0.0 and wh_2c > 0.0) else 0.0

    aging_25 = run_pybamm_cell(
        spec=spec,
        chgnet_res=chgnet_res,
        diffusivity_override=d_override,
        c_rate=1.0,
        ambient_temp_c=25.0,
        run_aging=True,
    )
    if not aging_25.converged:
        failed_runs.append("aging@25C")

    aging_45 = run_pybamm_cell(
        spec=spec,
        chgnet_res=chgnet_res,
        diffusivity_override=d_override,
        c_rate=1.0,
        ambient_temp_c=45.0,
        run_aging=True,
    )
    if not aging_45.converged:
        failed_runs.append("aging@45C")

    cycles_25c = float(aging_25.cycles_to_80_soh) if aging_25.converged else 0.0
    cycles_45c = float(aging_45.cycles_to_80_soh) if aging_45.converged else 0.0

    min_ret = config.VALIDATION3_CONFIG["min_retention_2c_vs_1c"]
    min_cyc_45 = config.VALIDATION3_CONFIG["min_cycles_45c"]

    validation3_passed = bool(
        not failed_runs
        and retention_2c_vs_1c >= min_ret
        and cycles_45c >= min_cyc_45
    )

    notes_parts = [
        f"2C/1C={retention_2c_vs_1c:.3f} (min={min_ret:.2f})",
        f"cycles_25C={cycles_25c:.0f}",
        f"cycles_45C={cycles_45c:.0f} (min={min_cyc_45:.0f})",
    ]
    if d_override is None:
        notes_parts.append("diffusivity=OKane2022_default")
    else:
        notes_parts.append(f"D_300K={d_override:.2e}cm2/s")
    if failed_runs:
        notes_parts.append(f"failed={','.join(failed_runs)}")

    return RateTempResult(
        candidate_id=spec.candidate_id,
        wh_kg_by_crate=wh_kg_by_crate,
        retention_2c_vs_1c=retention_2c_vs_1c,
        cycles_25c=cycles_25c,
        cycles_45c=cycles_45c,
        validation3_passed=validation3_passed,
        notes="; ".join(notes_parts),
    )
