"""Unit tests for pre-flight env_check, flexible BatteryLab API, precursor recipes, and baterai_cli."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import config
from src.env_check import is_google_colab, run_env_check
from src.research_api import BatteryLab, compute_precursor_recipe, list_profiles


def test_env_check_passes_on_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    report = run_env_check(require_cuda=False, deep=False)
    assert report.ok is True
    assert report.recommended_device in ("cuda", "cpu")
    assert "PRE-FLIGHT ENVIRONMENT CHECK" in report.format_table()

    # Verify Google Colab detection reports PASS for Runtime Environment
    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab-test")
    assert is_google_colab() is True
    colab_report = run_env_check(require_cuda=False, deep=False)
    runtime_item = next(c for c in colab_report.checks if c.name == "Runtime Environment")
    assert runtime_item.status == "PASS"
    assert "Google Colab" in runtime_item.detail


def test_run_screening_passes_namespace_to_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse
    import run_pipeline as rp

    captured: dict[str, object] = {}

    def fake_run_pipeline(args: argparse.Namespace) -> list[str]:
        assert isinstance(args, argparse.Namespace)
        captured["mode"] = args.mode
        captured["stage"] = args.stage
        captured["device"] = args.device
        captured["skip_md"] = args.skip_md
        captured["top_k"] = args.top_k
        return ["LFP"]

    monkeypatch.setattr(rp, "run_pipeline", fake_run_pipeline)
    lab = BatteryLab.from_profile("balanced_strict")
    lab.mode = "broad"
    lab.stage = "screen-v4"
    lab.device = "cpu"
    lab.skip_md = True
    lab.top_k = 3
    out = lab.run_screening(check_env=False)
    assert out == ["LFP"]
    assert captured == {"mode": "broad", "stage": "screen-v4", "device": "cpu", "skip_md": True, "top_k": 3}


def test_profiles_load_override_and_save(tmp_path: Path) -> None:
    profs = list_profiles()
    names = {p["name"] for p in profs}
    assert {"balanced_strict", "ev_high_energy", "ess_long_cycle", "fast_charge"}.issubset(names)

    lab = (
        BatteryLab.from_profile("ess_long_cycle")
        .set_validation1(max_volume_change_pct=4.5)
        .set_cell_params(aging_cycles=120, np_ratio=1.15)
        .set_element_costs(Li=75.0)
    )
    assert "Ni" in lab.forbidden_elements
    assert lab.validation1["max_volume_change_pct"] == 4.5
    assert lab.pybamm_aging_cycles == 120
    assert lab.cell["np_ratio"] == 1.15
    assert lab.element_cost_usd_per_kg["Li"] == 75.0

    saved = lab.save_profile(tmp_path / "my_custom.yaml")
    reloaded = BatteryLab.from_profile(saved)
    assert reloaded.validation1["max_volume_change_pct"] == 4.5
    assert reloaded.pybamm_aging_cycles == 120

    # Verify apply_to_config / restore_config does not leak global state
    orig_max_dv = config.VALIDATION1_CONFIG["max_volume_change_pct"]
    snap = lab.apply_to_config()
    try:
        assert config.VALIDATION1_CONFIG["max_volume_change_pct"] == 4.5
    finally:
        BatteryLab.restore_config(snap)
    assert config.VALIDATION1_CONFIG["max_volume_change_pct"] == orig_max_dv


def test_build_custom_spec_ratios_and_validation() -> None:
    lab = BatteryLab.from_profile("balanced_strict")
    spec = lab.build_custom_spec("layered", {"Ni": 0.50, "Mn": 0.33, "Al": 0.17})
    assert spec.family == "layered"
    assert spec.validation4_passed is True
    assert spec.raw_cost_usd_per_kg > 0

    # Under ess_long_cycle (Ni forbidden), Ni-containing custom formula should fail Validation 4
    ess_lab = BatteryLab.from_profile("ess_long_cycle")
    spec_ess = ess_lab.build_custom_spec("layered", {"Ni": 3, "Mn": 2, "Al": 1})
    assert spec_ess.validation4_passed is False
    assert "Ni" in spec_ess.validation4_notes


def test_precursor_recipe_routes() -> None:
    for route in ("coprecipitation", "sol-gel", "solid-state"):
        rows = compute_precursor_recipe("Li6Mn2Al(NiO4)3", target_grams=50.0, li_excess_pct=5.0, route=route)
        elems = {r["element"] for r in rows}
        assert {"Li", "Ni", "Mn", "Al"} == elems
        assert all(r["grams"] > 0 for r in rows)


def test_cli_check_profiles_and_recipe() -> None:
    for args in (
        ["baterai_cli.py", "check", "--json"],
        ["baterai_cli.py", "profiles", "--json"],
        ["baterai_cli.py", "schema"],
        ["baterai_cli.py", "recipe", "--formula", "Li6Mn2Al(NiO4)3", "--grams", "50", "--json"],
    ):
        proc = subprocess.run(
            [sys.executable, *args],
            cwd=str(config.WORKSPACE_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed for {args}: {proc.stderr}"
        parsed = json.loads(proc.stdout)
        assert parsed is not None


def test_universal_set_param_and_schema() -> None:
    schema = BatteryLab.get_parameter_schema()
    assert "cell" in schema and "validation1" in schema and "element_cost_usd_per_kg" in schema

    lab = (
        BatteryLab.from_profile("balanced_strict")
        .set_param("cell.anode_specific_capacity_mah_g", 450.0)
        .set_param("validation1.max_voltage_v", 4.2)
        .set_param("costs.Li", 65.0)
        .set_param("pybamm_aging_cycles", 180)
        .set_param("forbidden_elements", "Co,Ni,V")
    )
    assert lab.cell["anode_specific_capacity_mah_g"] == 450.0
    assert lab.validation1["max_voltage_v"] == 4.2
    assert lab.element_cost_usd_per_kg["Li"] == 65.0
    assert lab.pybamm_aging_cycles == 180
    assert lab.forbidden_elements == ["Co", "Ni", "V"]

    with pytest.raises(KeyError):
        lab.set_param("cell.nonexistent_param", 1.0)
