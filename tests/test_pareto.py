"""Unit tests for src/pareto.py and run_pipeline.py CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pareto import (
    analyze_and_plot,
    compute_pareto_front,
    select_top_k_for_kinetics,
)
from src.schemas import (
    CandidateSpec,
    CHGNetResult,
    MDKineticsResult,
    PyBaMMResult,
    RateTempResult,
)


def _make_record(
    cid: str,
    energy: float,
    cost: float,
    cycles: float,
    *,
    val1: bool = True,
    val4: bool = True,
    converged: bool = True,
    is_benchmark: bool = False,
) -> dict:
    return {
        "candidate_id": cid,
        "cell_energy_wh_kg": energy,
        "cell_cost_usd_kwh": cost,
        "cycles_to_80_soh": cycles,
        "validation1_passed": val1,
        "validation4_passed": val4,
        "converged": converged,
        "is_benchmark": is_benchmark,
    }


def test_compute_pareto_front_filters_ineligible_and_finds_nondominated() -> None:
    records = [
        # Dominated by A (lower energy, higher cost, fewer cycles)
        _make_record("DOM", energy=180.0, cost=90.0, cycles=600.0),
        # Pareto A: high energy, moderate cost, moderate cycles
        _make_record("A", energy=230.0, cost=75.0, cycles=900.0),
        # Pareto B: lowest cost, moderate energy, moderate cycles
        _make_record("B", energy=190.0, cost=55.0, cycles=850.0),
        # Pareto C: highest cycles, moderate energy and cost
        _make_record("C", energy=195.0, cost=78.0, cycles=1500.0),
        # Ineligible: validation1_passed=False (even though metrics dominate all!)
        _make_record("BAD_VAL1", energy=350.0, cost=30.0, cycles=3000.0, val1=False),
        # Ineligible: validation4_passed=False
        _make_record("BAD_VAL4", energy=340.0, cost=35.0, cycles=2500.0, val4=False),
        # Ineligible: converged=False
        _make_record("BAD_CONV", energy=330.0, cost=40.0, cycles=2200.0, converged=False),
        # Ineligible: zero cycles
        _make_record("BAD_ZERO", energy=300.0, cost=45.0, cycles=0.0),
    ]

    front = compute_pareto_front(records)
    assert set(front) == {"A", "B", "C"}
    assert len(front) == 3


def test_select_top_k_for_kinetics_excludes_benchmarks_from_slots() -> None:
    records = [
        _make_record("LFP", energy=165.0, cost=60.0, cycles=2000.0, is_benchmark=True),
        _make_record("C1", energy=220.0, cost=70.0, cycles=1100.0),
        _make_record("C2", energy=200.0, cost=65.0, cycles=950.0),
        _make_record("C3", energy=190.0, cost=80.0, cycles=800.0),
    ]
    pareto_ids = compute_pareto_front(records)
    assert "LFP" in pareto_ids

    selected_clean = select_top_k_for_kinetics(pareto_ids, records, top_k=2, include_lfp=False)
    assert len(selected_clean) == 2
    assert "LFP" not in selected_clean
    assert set(selected_clean) == {"C1", "C2"}

    selected_with_lfp = select_top_k_for_kinetics(pareto_ids, records, top_k=2, include_lfp=True)
    assert selected_with_lfp[-1] == "LFP"
    assert set(selected_with_lfp) == {"C1", "C2", "LFP"}


def test_analyze_and_plot_creates_csvs_and_pngs(tmp_path: Path) -> None:
    specs = [
        CandidateSpec(
            candidate_id="LFP",
            formula="LiFePO4",
            family="olivine",
            is_benchmark=True,
            structure_dict={},
            raw_cost_usd_per_kg=12.0,
            precursor_score=0.92,
            validation4_passed=True,
            validation4_notes="benchmark",
        ),
        CandidateSpec(
            candidate_id="CAND_1",
            formula="LiFe0.5Mn0.5PO4",
            family="olivine",
            is_benchmark=False,
            structure_dict={},
            raw_cost_usd_per_kg=11.0,
            precursor_score=0.90,
            validation4_passed=True,
            validation4_notes="ok",
        ),
        CandidateSpec(
            candidate_id="CAND_2",
            formula="LiMn1.5Ni0.5O4",
            family="spinel",
            is_benchmark=False,
            structure_dict={},
            raw_cost_usd_per_kg=15.0,
            precursor_score=0.86,
            validation4_passed=True,
            validation4_notes="ok",
        ),
        CandidateSpec(
            candidate_id="CAND_FAIL",
            formula="LiCoO2",
            family="layered",
            is_benchmark=False,
            structure_dict={},
            raw_cost_usd_per_kg=35.0,
            precursor_score=0.45,
            validation4_passed=False,
            validation4_notes="forbidden Co",
        ),
    ]

    chgnet_results = {
        "LFP": CHGNetResult(
            candidate_id="LFP",
            x_grid=[1.0, 0.5, 0.1],
            ocp_v=[3.35, 3.42, 3.55],
            avg_voltage_v=3.42,
            theoretical_capacity_mah_g=168.0,
            density_g_cm3=3.55,
            volume_change_pct=6.2,
            e_hull_mev_atom=0.0,
            stability_label="stable",
            relaxed_half_struct_dict={},
            validation1_passed=True,
            validation1_notes="ok",
        ),
        "CAND_1": CHGNetResult(
            candidate_id="CAND_1",
            x_grid=[1.0, 0.5, 0.1],
            ocp_v=[3.55, 3.72, 3.95],
            avg_voltage_v=3.74,
            theoretical_capacity_mah_g=170.0,
            density_g_cm3=3.50,
            volume_change_pct=7.0,
            e_hull_mev_atom=18.0,
            stability_label="stable",
            relaxed_half_struct_dict={},
            validation1_passed=True,
            validation1_notes="ok",
        ),
        "CAND_2": CHGNetResult(
            candidate_id="CAND_2",
            x_grid=[],
            ocp_v=[],
            avg_voltage_v=4.20,
            theoretical_capacity_mah_g=142.0,
            density_g_cm3=4.10,
            volume_change_pct=4.5,
            e_hull_mev_atom=22.0,
            stability_label="stable",
            relaxed_half_struct_dict={},
            validation1_passed=True,
            validation1_notes="ok",
        ),
    }

    pybamm_results = {
        "LFP": PyBaMMResult(
            candidate_id="LFP",
            cell_energy_wh_kg=165.0,
            cell_cost_usd_kwh=68.0,
            cycles_to_80_soh=1400.0,
            discharge_v_1c=[3.55, 3.40, 3.20, 2.80],
            discharge_q_1c=[0.0, 0.5, 1.0, 1.2],
            soh_cycles=[0, 500, 1000, 1400],
            soh_values=[1.0, 0.93, 0.86, 0.80],
            np_ratio=1.10,
            converged=True,
            notes="ok",
        ),
        "CAND_1": PyBaMMResult(
            candidate_id="CAND_1",
            cell_energy_wh_kg=188.0,
            cell_cost_usd_kwh=62.0,
            cycles_to_80_soh=1150.0,
            discharge_v_1c=[3.95, 3.72, 3.50, 3.00],
            discharge_q_1c=[0.0, 0.5, 1.0, 1.25],
            soh_cycles=[0, 400, 800, 1150],
            soh_values=[1.0, 0.92, 0.85, 0.80],
            np_ratio=1.10,
            converged=True,
            notes="ok",
        ),
        "CAND_2": PyBaMMResult(
            candidate_id="CAND_2",
            cell_energy_wh_kg=210.0,
            cell_cost_usd_kwh=74.0,
            cycles_to_80_soh=850.0,
            discharge_v_1c=[],
            discharge_q_1c=[],
            soh_cycles=[],
            soh_values=[],
            np_ratio=1.10,
            converged=True,
            notes="ok",
        ),
    }

    md_results = {
        "LFP": MDKineticsResult(
            candidate_id="LFP",
            diffusivity_cm2_s_300k=1.2e-10,
            relative_diffusivity_vs_lfp=1.0,
            md_temps_k=[600, 800, 1000],
            msd_converged=True,
            notes="ok",
        ),
        "CAND_1": MDKineticsResult(
            candidate_id="CAND_1",
            diffusivity_cm2_s_300k=2.4e-10,
            relative_diffusivity_vs_lfp=2.0,
            md_temps_k=[600, 800, 1000],
            msd_converged=True,
            notes="ok",
        ),
    }

    rate_temp_results = {
        "CAND_1": RateTempResult(
            candidate_id="CAND_1",
            wh_kg_by_crate={"0.5C": 195.0, "1C": 188.0, "2C": 152.0},
            retention_2c_vs_1c=0.808,
            cycles_25c=1150.0,
            cycles_45c=520.0,
            validation3_passed=True,
            notes="pass",
        ),
    }

    out_dir = tmp_path / "results"
    pareto_ids = analyze_and_plot(
        specs=specs,
        chgnet_results=chgnet_results,
        pybamm_results=pybamm_results,
        md_results=md_results,
        rate_temp_results=rate_temp_results,
        results_dir=out_dir,
    )

    assert set(pareto_ids) == {"LFP", "CAND_1", "CAND_2"}

    summary_csv = out_dir / "candidates_summary.csv"
    pareto_csv = out_dir / "pareto_top_candidates.csv"
    kinetics_csv = out_dir / "top5_kinetics_validation.csv"
    pareto_png = out_dir / "pareto_plot.png"
    curves_png = out_dir / "top_curves.png"

    for p in (summary_csv, pareto_csv, kinetics_csv, pareto_png, curves_png):
        assert p.exists(), f"Missing output file: {p}"
        assert p.stat().st_size > 0, f"Empty output file: {p}"

    summary_df = pd.read_csv(summary_csv)
    assert len(summary_df) == 4
    assert bool(summary_df.loc[summary_df["candidate_id"] == "CAND_1", "is_pareto"].iloc[0])
    assert not bool(summary_df.loc[summary_df["candidate_id"] == "CAND_FAIL", "is_pareto"].iloc[0])

    pareto_df = pd.read_csv(pareto_csv)
    assert len(pareto_df) == 3

    kinetics_df = pd.read_csv(kinetics_csv)
    assert set(kinetics_df["candidate_id"]) == {"LFP", "CAND_1"}


def test_analyze_and_plot_empty_eligible_graceful(tmp_path: Path) -> None:
    out_dir = tmp_path / "empty_results"
    pareto_ids = analyze_and_plot(
        specs=[],
        chgnet_results={},
        pybamm_results={},
        md_results={},
        rate_temp_results={},
        results_dir=out_dir,
    )
    assert pareto_ids == []
    for fname in (
        "candidates_summary.csv",
        "pareto_top_candidates.csv",
        "top5_kinetics_validation.csv",
        "pareto_plot.png",
        "top_curves.png",
    ):
        assert (out_dir / fname).exists()


def test_run_pipeline_help_exits_zero() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "run_pipeline.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--mode" in proc.stdout
    assert "--device" in proc.stdout
    assert "--skip-md" in proc.stdout
    assert "--top-k" in proc.stdout


def test_run_pipeline_orchestration_mocked(tmp_path: Path, monkeypatch) -> None:
    import types
    import config
    import run_pipeline
    from src.schemas import CalibrationReport

    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")

    specs = [
        CandidateSpec(
            candidate_id="LFP",
            formula="LiFePO4",
            family="olivine",
            is_benchmark=True,
            structure_dict={},
            raw_cost_usd_per_kg=12.0,
            precursor_score=0.92,
            validation4_passed=True,
            validation4_notes="benchmark",
        ),
        CandidateSpec(
            candidate_id="CAND_TOP",
            formula="LiFe0.6Mn0.4PO4",
            family="olivine",
            is_benchmark=False,
            structure_dict={},
            raw_cost_usd_per_kg=10.5,
            precursor_score=0.91,
            validation4_passed=True,
            validation4_notes="ok",
        ),
    ]

    def fake_gen(mode: str = "quick"):
        assert mode == "quick"
        return specs

    def fake_chgnet(spec, cache_dir, device="cuda"):
        return CHGNetResult(
            candidate_id=spec.candidate_id,
            x_grid=[1.0, 0.5, 0.1],
            ocp_v=[3.4, 3.5, 3.6],
            avg_voltage_v=3.5,
            theoretical_capacity_mah_g=165.0,
            density_g_cm3=3.5,
            volume_change_pct=5.0,
            e_hull_mev_atom=10.0,
            stability_label="stable",
            relaxed_half_struct_dict={},
            validation1_passed=True,
            validation1_notes="ok",
        )

    def fake_pybamm(spec, chg_res):
        energy = 195.0 if spec.candidate_id == "CAND_TOP" else 165.0
        return PyBaMMResult(
            candidate_id=spec.candidate_id,
            cell_energy_wh_kg=energy,
            cell_cost_usd_kwh=62.0,
            cycles_to_80_soh=1300.0,
            discharge_v_1c=[3.6, 3.4, 3.0],
            discharge_q_1c=[0.0, 0.5, 1.0],
            soh_cycles=[0, 650, 1300],
            soh_values=[1.0, 0.9, 0.8],
            np_ratio=1.1,
            converged=True,
            notes="ok",
        )

    def fake_eval_bench(s, c, p, report_path):
        return CalibrationReport(
            status="PASS",
            benchmarks=[{"candidate_id": "LFP", "status": "PASS", "avg_voltage_v": 3.5}],
            markdown_summary="# Pass",
        )

    md_calls = []

    def fake_md(spec, chgnet_res, cache_dir, device="cuda", lfp_diffusivity=None):
        md_calls.append((spec.candidate_id, lfp_diffusivity))
        d = 1.0e-10 if spec.candidate_id == "LFP" else 2.0e-10
        rel = 1.0 if spec.candidate_id == "LFP" else (d / lfp_diffusivity if lfp_diffusivity else 0.0)
        return MDKineticsResult(
            candidate_id=spec.candidate_id,
            diffusivity_cm2_s_300k=d,
            relative_diffusivity_vs_lfp=rel,
            md_temps_k=[600, 800, 1000],
            msd_converged=True,
            notes="ok",
        )

    def fake_rt(spec, chgnet_res, md_res=None):
        return RateTempResult(
            candidate_id=spec.candidate_id,
            wh_kg_by_crate={"0.5C": 200.0, "1C": 195.0, "2C": 160.0},
            retention_2c_vs_1c=0.82,
            cycles_25c=1300.0,
            cycles_45c=600.0,
            validation3_passed=True,
            notes="ok",
        )

    import src

    monkeypatch.setitem(sys.modules, "src.candidates", types.SimpleNamespace(generate_candidates=fake_gen))
    monkeypatch.setitem(sys.modules, "src.chgnet_runner", types.SimpleNamespace(run_chgnet_screening=fake_chgnet))
    monkeypatch.setitem(sys.modules, "src.pybamm_runner", types.SimpleNamespace(run_pybamm_cell=fake_pybamm))
    monkeypatch.setitem(sys.modules, "src.validation", types.SimpleNamespace(evaluate_benchmarks=fake_eval_bench))
    monkeypatch.setitem(sys.modules, "src.md_kinetics", types.SimpleNamespace(run_md_diffusivity=fake_md))
    monkeypatch.setitem(sys.modules, "src.rate_temp_validation", types.SimpleNamespace(run_rate_temp_sensitivity=fake_rt))
    monkeypatch.setattr(src, "candidates", sys.modules["src.candidates"], raising=False)
    monkeypatch.setattr(src, "chgnet_runner", sys.modules["src.chgnet_runner"], raising=False)
    monkeypatch.setattr(src, "pybamm_runner", sys.modules["src.pybamm_runner"], raising=False)
    monkeypatch.setattr(src, "validation", sys.modules["src.validation"], raising=False)
    monkeypatch.setattr(src, "md_kinetics", sys.modules["src.md_kinetics"], raising=False)
    monkeypatch.setattr(src, "rate_temp_validation", sys.modules["src.rate_temp_validation"], raising=False)

    rc = run_pipeline.main(["--mode", "quick", "--device", "cpu", "--top-k", "1"])
    assert rc == 0
    assert md_calls == [("LFP", None), ("CAND_TOP", 1.0e-10)]
    assert (config.RESULTS_DIR / "candidates_summary.csv").exists()
    assert (config.RESULTS_DIR / "pareto_plot.png").exists()

