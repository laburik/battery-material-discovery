"""Pure CPU/mock unit tests for candidates, convex-hull voltage math, and MD diffusivity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.candidates import (
    filter_raw_candidates,
    generate_candidates,
    load_raw_candidates,
    save_raw_candidates,
    validate_candidate_chemistry,
)
from src.chgnet_runner import compute_voltage_profile, run_chgnet_screening
from src.md_kinetics import (
    compute_msd_and_diffusivity,
    extrapolate_arrhenius_300k,
    run_md_diffusivity,
)
from src.schemas import CHGNetResult


def test_generate_candidates_quick_and_full() -> None:
    quick = generate_candidates("quick")
    full = generate_candidates("full")

    assert len(quick) == 8
    assert len(full) >= 35

    for dataset in (quick, full):
        ids = [c.candidate_id for c in dataset]
        assert len(ids) == len(set(ids))
        benchmarks = {c.candidate_id: c for c in dataset if c.is_benchmark}
        assert set(benchmarks.keys()) == {"LFP", "LMO", "NMC111"}
        assert benchmarks["NMC111"].validation4_passed is True
        assert benchmarks["NMC111"].raw_cost_usd_per_kg > benchmarks["LFP"].raw_cost_usd_per_kg
        assert benchmarks["NMC111"].precursor_score < benchmarks["LFP"].precursor_score

    for c in full:
        s = Structure.from_dict(c.structure_dict)
        if c.family == "olivine":
            assert len(s) == 28
            assert sum(1 for site in s if site.species_string == "Li") == 4
            assert sum(1 for site in s if site.species_string == "O") == 16
        elif c.family == "spinel":
            assert len(s) == 28
            assert sum(1 for site in s if site.species_string == "Li") == 4
            assert sum(1 for site in s if site.species_string == "O") == 16
        elif c.family == "layered":
            assert len(s) == 24
            assert sum(1 for site in s if site.species_string == "Li") == 6
            assert sum(1 for site in s if site.species_string == "O") == 12
        else:
            pytest.fail(f"Unexpected family {c.family}")

        assert c.validation4_passed is True, f"{c.candidate_id} failed V4: {c.validation4_notes}"
        if not c.is_benchmark:
            elems = {el.symbol for el in s.composition.elements}
            assert not (elems & config.FORBIDDEN_ELEMENTS)


def test_broad_candidates_filter_and_raw_json_roundtrip(tmp_path: Path) -> None:
    broad = generate_candidates("broad")
    assert len(broad) >= 100
    ids = [c.candidate_id for c in broad]
    assert len(ids) == len(set(ids))

    filtered = filter_raw_candidates(broad, max_raw_cost=20.0, max_candidates=25)
    benchmarks = [c for c in filtered if c.is_benchmark]
    non_bench = [c for c in filtered if not c.is_benchmark]
    assert len(benchmarks) == 3
    assert len(non_bench) <= 25
    assert all(c.raw_cost_usd_per_kg <= 20.0 for c in non_bench)

    raw_path = save_raw_candidates(filtered, tmp_path / "candidates_raw.json")
    reloaded = load_raw_candidates(raw_path)
    assert len(reloaded) == len(filtered)
    assert [c.candidate_id for c in reloaded] == [c.candidate_id for c in filtered]
    assert reloaded[0].structure_dict == filtered[0].structure_dict


def test_validation4_rejects_cobalt_non_benchmark_and_charge_imbalance() -> None:
    full = generate_candidates("full")
    nmc = next(c for c in full if c.candidate_id == "NMC111")
    nmc_struct = Structure.from_dict(nmc.structure_dict)

    # Non-benchmark Co-containing candidate must fail Validation 4
    passed, notes = validate_candidate_chemistry(nmc_struct, is_benchmark=False)
    assert passed is False
    assert "Co" in notes

    # Charge-imbalanced candidate (LiFe4P4O16 -> replacing all Fe2+ with Al3+) must fail
    lfp = next(c for c in full if c.candidate_id == "LFP")
    imbalanced = Structure.from_dict(lfp.structure_dict)
    for i, site in enumerate(imbalanced):
        if site.species_string == "Fe":
            imbalanced.replace(i, "Al")
    passed_imb, notes_imb = validate_candidate_chemistry(imbalanced, is_benchmark=False)
    assert passed_imb is False
    assert "imbalance" in notes_imb.lower()


def test_compute_voltage_profile_lfp_capacity_and_hull_monotonicity() -> None:
    # Synthetic LFP supercell (4 LiFePO4 formula units: molar mass = 4 * 157.756 g/mol)
    e_li = -1.90
    e_host = -200.0
    # Intermediate point x=0.5 sits ABOVE the chord (phase separating -> convex hull drops it)
    x_vals = [1.0, 0.75, 0.5, 0.25, 0.0]
    energies = [
        e_host + 4 * e_li - 4 * 3.45,
        e_host + 3 * e_li - 3 * 3.40,
        e_host + 2 * e_li - 2 * 3.30,
        e_host + 1 * e_li - 1 * 3.40,
        e_host,
    ]
    prof = compute_voltage_profile(
        x_values=x_vals,
        energies_ev=energies,
        e_li_bcc_per_atom=e_li,
        lithiated_molar_mass_g_mol=4 * 157.756,
        lithiated_volume_a3=291.0,
        delithiated_volume_a3=272.0,
        n_li_full=4,
    )
    assert prof["avg_voltage_v"] == pytest.approx(3.45, abs=1e-3)
    assert prof["theoretical_capacity_mah_g"] == pytest.approx(169.9, abs=0.5)
    assert prof["volume_change_pct"] == pytest.approx(6.53, abs=0.1)
    assert all(a >= b for a, b in zip(prof["ocp_v"], prof["ocp_v"][1:]))

    # Two-plateau convex hull: 4.1 V on [0, 0.5] and 3.3 V on [0.5, 1.0]
    energies_2p = [
        e_host + 4 * e_li - 2 * 4.10 - 2 * 3.30,
        e_host + 2 * e_li - 2 * 4.10,
        e_host,
    ]
    prof_2p = compute_voltage_profile(
        x_values=[1.0, 0.5, 0.0],
        energies_ev=energies_2p,
        e_li_bcc_per_atom=e_li,
        lithiated_molar_mass_g_mol=4 * 157.756,
        lithiated_volume_a3=291.0,
        delithiated_volume_a3=275.0,
        n_li_full=4,
    )
    assert prof_2p["ocp_v"][0] == pytest.approx(4.10, abs=1e-3)
    assert prof_2p["ocp_v"][-1] == pytest.approx(3.30, abs=1e-3)
    assert prof_2p["avg_voltage_v"] == pytest.approx(3.70, abs=1e-3)
    assert all(a >= b for a, b in zip(prof_2p["ocp_v"], prof_2p["ocp_v"][1:]))


def test_run_chgnet_screening_mocked_and_cached(tmp_path: Path) -> None:
    lfp_spec = next(c for c in generate_candidates("quick") if c.candidate_id == "LFP")
    lfp_struct = Structure.from_dict(lfp_spec.structure_dict)
    ref_phases = {
        "Li_bcc": {"composition": {"Li": 2}, "energy": -3.80, "n_atoms": 2},
        "Fe": {"composition": {"Fe": 1}, "energy": -8.30, "n_atoms": 1},
        "P": {"composition": {"P": 4}, "energy": -21.0, "n_atoms": 4},
        "O2": {"composition": {"O": 2}, "energy": -9.80, "n_atoms": 2},
        "LiFePO4": {"composition": lfp_struct.composition.as_dict(), "energy": -221.40, "n_atoms": 28},
    }

    def fake_relax(optimizer: object, struct: Structure, fmax: float = 0.08, steps: int = 80, relax_cell: bool = True):
        n_li = sum(1 for site in struct if site.species_string == "Li")
        # E(n_li) = -200.0 + n_li * (-1.90 - 3.45) -> exact 3.45 V plateau & E_hull = 0
        s_out = struct.copy()
        if n_li == 0:
            s_out.scale_lattice(s_out.volume * 0.955)
        return s_out, -200.0 + n_li * (-5.35)

    with (
        patch("src.chgnet_runner._get_model_and_optimizer", return_value=(MagicMock(), MagicMock(), "cpu")),
        patch("src.chgnet_runner.get_reference_phases", return_value=ref_phases),
        patch("src.chgnet_runner._relax_structure", side_effect=fake_relax) as mock_relax,
    ):
        res1 = run_chgnet_screening(lfp_spec, tmp_path, device="cpu")
        assert mock_relax.call_count == 5
        assert res1.avg_voltage_v == pytest.approx(3.45, abs=1e-2)
        assert res1.theoretical_capacity_mah_g == pytest.approx(169.9, abs=1.0)
        assert res1.e_hull_mev_atom == pytest.approx(0.0, abs=1e-2)
        assert res1.stability_label == "stable"
        assert res1.validation1_passed is True

        # Second call should load from cache without calling _relax_structure again
        res2 = run_chgnet_screening(lfp_spec, tmp_path, device="cpu")
        assert mock_relax.call_count == 5
        assert res2.avg_voltage_v == res1.avg_voltage_v
        assert res2.e_hull_mev_atom == res1.e_hull_mev_atom
        assert Structure.from_dict(res2.relaxed_half_struct_dict) == Structure.from_dict(
            res1.relaxed_half_struct_dict
        )


def test_compute_msd_and_diffusivity_random_walk() -> None:
    rng = np.random.default_rng(42)
    dt_fs = 10.0
    n_frames = 400
    n_li = 64
    d_target = 1.0e-5  # cm^2/s -> 6*D = 6e-4 A^2/fs -> step variance per axis = 2*D*dt = 2e-3 A^2
    step_std = np.sqrt(2.0 * (d_target * 10.0) * dt_fs)  # 1 cm^2/s = 10 A^2/fs
    steps = rng.normal(0.0, step_std, size=(n_frames - 1, n_li, 3))
    positions = np.concatenate([np.zeros((1, n_li, 3)), np.cumsum(steps, axis=0)], axis=0)

    d_est = compute_msd_and_diffusivity(positions, dt_fs=dt_fs)
    assert d_est == pytest.approx(d_target, rel=0.25)

    # Zero displacement should return 0.0
    static_pos = np.zeros((100, 8, 3))
    assert compute_msd_and_diffusivity(static_pos, dt_fs=10.0) == 0.0


def test_extrapolate_arrhenius_and_mocked_md(tmp_path: Path) -> None:
    # Exact Arrhenius pair: Ea = 0.30 eV, D(300K) = 1e-10
    kb = 8.617333262e-5
    ea = 0.30
    d300_true = 1.0e-10
    d800 = d300_true * np.exp(-(ea / kb) * (1.0 / 800.0 - 1.0 / 300.0))
    d1000 = d300_true * np.exp(-(ea / kb) * (1.0 / 1000.0 - 1.0 / 300.0))

    d300_est, converged, _ = extrapolate_arrhenius_300k({800: float(d800), 1000: float(d1000)})
    assert converged is True
    assert d300_est == pytest.approx(d300_true, rel=1e-4)

    # Zero diffusivities safely clamp to 1e-15
    d_zero, conv_zero, _ = extrapolate_arrhenius_300k({800: 0.0, 1000: 0.0})
    assert conv_zero is False
    assert d_zero == pytest.approx(1e-15)

    # Mocked run_md_diffusivity + cache check
    lfp_spec = next(c for c in generate_candidates("quick") if c.candidate_id == "LFP")
    chg_res = CHGNetResult(
        candidate_id="LFP",
        x_grid=[0.0, 0.5, 1.0],
        ocp_v=[3.45, 3.45, 3.45],
        avg_voltage_v=3.45,
        theoretical_capacity_mah_g=169.9,
        density_g_cm3=3.5,
        volume_change_pct=6.5,
        e_hull_mev_atom=0.0,
        stability_label="stable",
        relaxed_half_struct_dict=lfp_spec.structure_dict,
        validation1_passed=True,
        validation1_notes="ok",
    )

    rng = np.random.default_rng(7)
    def fake_nvt(struct, model, device, temp_k, steps=1200, timestep_fs=2.0, loginterval=5):
        d_sim = float(d800) if temp_k == 800 else float(d1000)
        dt_fs = timestep_fs * loginterval
        std = np.sqrt(2.0 * (d_sim * 10.0) * dt_fs)
        inc = rng.normal(0.0, std, size=(240, 8, 3))
        return np.concatenate([np.zeros((1, 8, 3)), np.cumsum(inc, axis=0)], axis=0)

    with (
        patch("src.md_kinetics._get_model_and_optimizer", return_value=(MagicMock(), MagicMock(), "cpu")),
        patch("src.md_kinetics._run_nvt_and_track_li", side_effect=fake_nvt) as mock_md,
    ):
        md_res1 = run_md_diffusivity(chg_res, tmp_path, device="cpu", lfp_diffusivity_ref=1e-10)
        assert mock_md.call_count == 2
        assert md_res1.md_temps_k == [800, 1000]
        assert 1e-15 <= md_res1.diffusivity_cm2_s_300k <= 1e-7
        assert (tmp_path / "LFP_md.json").exists()

        md_res2 = run_md_diffusivity(chg_res, tmp_path, device="cpu", lfp_diffusivity_ref=1e-10)
        assert mock_md.call_count == 2
        assert md_res2.diffusivity_cm2_s_300k == md_res1.diffusivity_cm2_s_300k
