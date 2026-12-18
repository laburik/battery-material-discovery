"""Unit and integration tests for PyBaMM cell runner, Validation 2, and Validation 3."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pybamm_runner import run_pybamm_cell
from src.rate_temp_validation import run_rate_temp_sensitivity
from src.schemas import (
    CHGNetResult,
    CalibrationReport,
    CandidateSpec,
    MDKineticsResult,
    PyBaMMResult,
    RateTempResult,
)
from src.validation import evaluate_benchmarks


def _make_lfp_inputs(reverse_x: bool = False) -> tuple[CandidateSpec, CHGNetResult]:
    spec = CandidateSpec(
        candidate_id="LFP",
        formula="LiFePO4",
        family="olivine",
        is_benchmark=True,
        structure_dict={},
        raw_cost_usd_per_kg=5.2,
        precursor_score=0.92,
        validation4_passed=True,
        validation4_notes="benchmark",
    )
    x_grid = [0.0, 0.08, 0.25, 0.50, 0.75, 0.92, 1.0]
    ocp_v = [3.62, 3.47, 3.455, 3.45, 3.445, 3.42, 3.10]
    if reverse_x:
        x_grid = list(reversed(x_grid))
        ocp_v = list(reversed(ocp_v))

    chgnet_res = CHGNetResult(
        candidate_id="LFP",
        x_grid=x_grid,
        ocp_v=ocp_v,
        avg_voltage_v=3.45,
        theoretical_capacity_mah_g=165.0,
        density_g_cm3=3.6,
        volume_change_pct=6.5,
        e_hull_mev_atom=0.0,
        stability_label="stable",
        relaxed_half_struct_dict={},
        validation1_passed=True,
        validation1_notes="benchmark",
    )
    return spec, chgnet_res


def test_run_pybamm_cell_lfp_aging_and_orientation() -> None:
    spec, chgnet_res = _make_lfp_inputs(reverse_x=False)
    res = run_pybamm_cell(
        spec=spec,
        chgnet_res=chgnet_res,
        diffusivity_override=1e-10,  # 1e-14 m^2/s
        c_rate=1.0,
        ambient_temp_c=25.0,
        run_aging=True,
    )

    assert res.converged is True, res.notes
    assert 130.0 <= res.cell_energy_wh_kg <= 210.0
    assert 50.0 <= res.cell_cost_usd_kwh <= 120.0
    assert res.cycles_to_80_soh > 200.0
    assert 1.0 <= res.np_ratio <= 1.25
    assert len(res.discharge_v_1c) > 5
    assert len(res.discharge_q_1c) == len(res.discharge_v_1c)
    assert res.discharge_q_1c[-1] >= 3.5  # ~0.8-1.1 of balanced ~4.5 Ah nominal capacity
    assert len(res.soh_cycles) >= 10
    assert abs(res.soh_values[0] - 1.0) < 1e-6

    # Verify descending [1.0 -> 0.0] x_grid yields equivalent results
    spec_rev, chgnet_rev = _make_lfp_inputs(reverse_x=True)
    res_rev = run_pybamm_cell(
        spec=spec_rev,
        chgnet_res=chgnet_rev,
        diffusivity_override=1e-10,
        c_rate=1.0,
        ambient_temp_c=25.0,
        run_aging=False,
    )
    assert res_rev.converged is True
    assert abs(res_rev.cell_energy_wh_kg - res.cell_energy_wh_kg) < 1.0


def test_evaluate_benchmarks_generates_report(tmp_path: Path) -> None:
    specs = [
        CandidateSpec("LFP", "LiFePO4", "olivine", True, {}, 5.2, 0.92, True, "ok"),
        CandidateSpec("LMO", "LiMn2O4", "spinel", True, {}, 5.1, 0.90, True, "ok"),
        CandidateSpec("NMC111", "LiNi0.333Mn0.333Co0.333O2", "layered", True, {}, 17.4, 0.70, True, "ok"),
    ]
    chgnet_results = {
        "LFP": CHGNetResult("LFP", [0.0, 1.0], [3.5, 3.3], 3.45, 165.0, 3.6, 6.5, 0.0, "stable", {}, True, "ok"),
        "LMO": CHGNetResult("LMO", [0.0, 1.0], [4.2, 3.8], 4.02, 140.0, 4.2, 7.0, 0.0, "stable", {}, True, "ok"),
        "NMC111": CHGNetResult("NMC111", [0.0, 1.0], [4.3, 3.5], 3.80, 240.0, 4.7, 5.0, 0.0, "stable", {}, True, "ok"),
    }
    pybamm_results = {
        "LFP": PyBaMMResult("LFP", 178.0, 82.0, 3500.0, [3.4, 2.8], [0.0, 4.5], [0, 1], [1.0, 0.999], 1.10, True, "ok"),
        "LMO": PyBaMMResult("LMO", 182.0, 85.0, 2200.0, [4.1, 3.2], [0.0, 4.4], [0, 1], [1.0, 0.998], 1.10, True, "ok"),
        "NMC111": PyBaMMResult("NMC111", 238.0, 96.0, 2800.0, [4.2, 3.1], [0.0, 4.3], [0, 1], [1.0, 0.998], 1.10, True, "ok"),
    }

    report_path = tmp_path / "calibration_report.md"
    report = evaluate_benchmarks(specs, chgnet_results, pybamm_results, report_path)

    assert isinstance(report, CalibrationReport)
    assert report.status == "PASS"
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "Benchmark Calibration Report" in text
    assert "LFP" in text and "LMO" in text and "NMC111" in text

    # Unconverged benchmark triggers FAIL
    pybamm_bad = dict(pybamm_results)
    pybamm_bad["NMC111"] = PyBaMMResult("NMC111", 0.0, 0.0, 0.0, [], [], [], [], 1.10, False, "failed")
    fail_report = evaluate_benchmarks(specs, chgnet_results, pybamm_bad, tmp_path / "fail.md")
    assert fail_report.status == "FAIL"


def test_run_rate_temp_sensitivity_lfp() -> None:
    spec, chgnet_res = _make_lfp_inputs()
    md_res = MDKineticsResult(
        candidate_id="LFP",
        diffusivity_cm2_s_300k=1.0e-10,
        relative_diffusivity_vs_lfp=1.0,
        md_temps_k=[300, 600, 900],
        msd_converged=True,
        notes="synthetic MD",
    )

    rt_res = run_rate_temp_sensitivity(spec, chgnet_res, md_res)

    assert isinstance(rt_res, RateTempResult)
    assert set(rt_res.wh_kg_by_crate.keys()) == {"0.5C", "1C", "2C"}
    assert rt_res.wh_kg_by_crate["0.5C"] >= rt_res.wh_kg_by_crate["1C"] >= rt_res.wh_kg_by_crate["2C"] > 100.0
    assert 0.65 <= rt_res.retention_2c_vs_1c <= 1.0
    assert rt_res.cycles_25c > 250.0
    assert rt_res.cycles_45c > 250.0
    assert rt_res.cycles_25c >= rt_res.cycles_45c
    assert rt_res.validation3_passed is True
