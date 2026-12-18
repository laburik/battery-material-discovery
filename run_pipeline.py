"""End-to-end CLI entrypoint for the CHGNet + PyBaMM cathode screening pipeline."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
from pathlib import Path
from typing import Any

import config
from src import pareto
from src.schemas import (
    CalibrationReport,
    CandidateSpec,
    CHGNetResult,
    MDKineticsResult,
    PyBaMMResult,
    RateTempResult,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="High-throughput Li-ion cathode screening via CHGNet + PyBaMM."
    )
    parser.add_argument(
        "--mode",
        choices=["quick", "full", "broad"],
        default="quick",
        help="Candidate generation scope ('quick', 'full', or 'broad' for 100+ candidates; default: quick).",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "screen-v4", "chgnet-only", "md-only", "pybamm-only"],
        default="all",
        help="Pipeline stage to execute ('all', 'screen-v4' [CPU], 'chgnet-only' [GPU], 'md-only' [GPU], 'pybamm-only' [CPU]).",
    )
    parser.add_argument(
        "--candidates-file",
        default=None,
        help="Path to save/load raw CandidateSpec JSON (default: data/candidates_raw.json in staged runs).",
    )
    parser.add_argument(
        "--max-raw-cost",
        type=float,
        default=None,
        help="Optional max raw cathode cost (USD/kg) filter during 'screen-v4'.",
    )
    parser.add_argument(
        "--min-precursor-score",
        type=float,
        default=None,
        help="Optional min precursor sustainability score (0..1) filter during 'screen-v4'.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Optional cap on non-benchmark candidates saved during 'screen-v4'.",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="Torch device for CHGNet relaxation and MD ('cuda' or 'cpu', default: cuda).",
    )
    parser.add_argument(
        "--skip-md",
        action="store_true",
        help="Skip Validation 3 (CHGNet NVT-MD diffusivity & rate/temperature sweep).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top non-benchmark candidates to evaluate in Validation 3 (default: 5).",
    )
    return parser


def _call_md_diffusivity(
    fn: Any,
    spec: CandidateSpec,
    chgnet_res: CHGNetResult,
    cache_dir: Path,
    device: str,
    lfp_diffusivity: float | None,
) -> MDKineticsResult:
    """Invoke `md_kinetics.run_md_diffusivity` matching its parameter signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}

    if "spec" in params:
        kwargs["spec"] = spec
    elif "candidate" in params:
        kwargs["candidate"] = spec

    if "chgnet_res" in params:
        kwargs["chgnet_res"] = chgnet_res
    elif "chgnet_result" in params:
        kwargs["chgnet_result"] = chgnet_res

    if "cache_dir" in params:
        kwargs["cache_dir"] = cache_dir
    if "device" in params:
        kwargs["device"] = device

    for ref_name in ("lfp_diffusivity_ref", "lfp_diffusivity", "lfp_ref_diffusivity", "ref_diffusivity", "lfp_d_300k"):
        if ref_name in params:
            kwargs[ref_name] = lfp_diffusivity
            break

    if kwargs:
        return fn(**kwargs)
    return fn(spec, chgnet_res)


def _call_rate_temp(
    fn: Any,
    spec: CandidateSpec,
    chgnet_res: CHGNetResult,
    md_res: MDKineticsResult | None,
) -> RateTempResult:
    """Invoke `rate_temp_validation.run_rate_temp_sensitivity` matching its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}

    if "spec" in params:
        kwargs["spec"] = spec
    elif "candidate" in params:
        kwargs["candidate"] = spec

    if "chgnet_res" in params:
        kwargs["chgnet_res"] = chgnet_res
    elif "chgnet_result" in params:
        kwargs["chgnet_result"] = chgnet_res

    if "md_res" in params:
        kwargs["md_res"] = md_res
    elif "md_result" in params:
        kwargs["md_result"] = md_res

    if kwargs:
        return fn(**kwargs)
    return fn(spec, chgnet_res)


def _print_summary(
    specs: list[CandidateSpec],
    chgnet_results: dict[str, CHGNetResult],
    pybamm_results: dict[str, PyBaMMResult],
    md_results: dict[str, MDKineticsResult],
    rate_temp_results: dict[str, RateTempResult],
    report: CalibrationReport,
    pareto_ids: list[str],
) -> None:
    """Print clean terminal summary of benchmark calibration and top Pareto candidates."""
    val4_pass = sum(1 for s in specs if s.validation4_passed)
    val1_pass = sum(1 for r in chgnet_results.values() if r.validation1_passed)
    converged = sum(1 for r in pybamm_results.values() if r.converged)

    print("\n" + "=" * 78)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 78)
    print(
        f"Candidates: {len(specs)} total | Val4 passed: {val4_pass} | "
        f"CHGNet Val1 passed: {val1_pass} | PyBaMM converged: {converged} | "
        f"Pareto front: {len(pareto_ids)}"
    )
    print(f"Benchmark Calibration (Validation 2): {report.status}")
    for bm in report.benchmarks:
        cid = bm.get("candidate_id", "?")
        status = bm.get("status", bm.get("passed", ""))
        v = bm.get("avg_voltage_v", "-")
        wh = bm.get("cell_energy_wh_kg", "-")
        cost = bm.get("cell_cost_usd_kwh", "-")
        print(f"  - {cid:<8} | status={status} | V={v} | Wh/kg={wh} | $/kWh={cost}")

    spec_map = {s.candidate_id: s for s in specs}
    print("\nTOP PARETO CANDIDATES")
    print("-" * 78)
    header = (
        f"{'ID':<16} {'Formula':<16} {'Wh/kg':>8} {'$/kWh':>8} "
        f"{'Cycles':>8} {'D_rel_LFP':>10} {'Val3':>6}"
    )
    print(header)
    print("-" * 78)
    if not pareto_ids:
        print("  (No eligible candidates on Pareto front)")
    else:
        for cid in pareto_ids[:15]:
            s = spec_map.get(cid)
            p = pybamm_results.get(cid)
            m = md_results.get(cid)
            rt = rate_temp_results.get(cid)
            formula = s.formula if s else "-"
            wh = f"{p.cell_energy_wh_kg:.1f}" if p else "-"
            cost = f"{p.cell_cost_usd_kwh:.1f}" if p else "-"
            cyc = f"{p.cycles_to_80_soh:.0f}" if p else "-"
            d_rel = f"{m.relative_diffusivity_vs_lfp:.2f}" if m else "-"
            v3 = ("PASS" if rt.validation3_passed else "FAIL") if rt else "-"
            print(
                f"{cid:<16} {formula:<16} {wh:>8} {cost:>8} "
                f"{cyc:>8} {d_rel:>10} {v3:>6}"
            )
    print("=" * 78)
    print(f"Outputs written to: {config.RESULTS_DIR}\n")


def _evaluate_v1_pure_cpu(chg: CHGNetResult) -> CHGNetResult:
    """Re-evaluate Validation 1 thresholds against current config without importing PyTorch/CHGNet."""
    cfg = config.VALIDATION1_CONFIG
    if chg.e_hull_mev_atom <= cfg["e_hull_stable_mev"]:
        label = "stable"
    elif chg.e_hull_mev_atom <= cfg["e_hull_metastable_mev"]:
        label = "metastable"
    else:
        label = "unstable"

    failures: list[str] = []
    if chg.e_hull_mev_atom > cfg["e_hull_metastable_mev"]:
        failures.append(f"E_hull={chg.e_hull_mev_atom:.1f}>{cfg['e_hull_metastable_mev']:.0f} meV/atom")
    if chg.volume_change_pct > cfg["max_volume_change_pct"]:
        failures.append(f"dV={chg.volume_change_pct:.1f}%>{cfg['max_volume_change_pct']:.0f}%")
    if not (cfg["min_voltage_v"] <= chg.avg_voltage_v <= cfg["max_voltage_v"]):
        failures.append(
            f"V_avg={chg.avg_voltage_v:.2f}V outside [{cfg['min_voltage_v']:.1f},{cfg['max_voltage_v']:.1f}]V"
        )
    if chg.theoretical_capacity_mah_g < cfg["min_capacity_mah_g"]:
        failures.append(f"Cap={chg.theoretical_capacity_mah_g:.1f}<{cfg['min_capacity_mah_g']:.0f} mAh/g")

    chg.stability_label = label
    chg.validation1_passed = not failures
    chg.validation1_notes = f"Passed all Validation 1 gates ({label})" if not failures else "; ".join(failures)
    return chg


def _load_specs_for_stage(args: argparse.Namespace, candidates_mod: Any, stage: str) -> list[CandidateSpec]:
    """Load raw candidates from JSON when available, or generate them via `candidates.generate_candidates`."""
    raw_file_arg = getattr(args, "candidates_file", None)
    default_raw = config.DATA_DIR / "candidates_raw.json"

    if raw_file_arg:
        cand_path = Path(raw_file_arg)
        if cand_path.exists():
            specs = candidates_mod.load_raw_candidates(cand_path)
            print(f"      Loaded {len(specs)} raw candidates from {cand_path}.")
            return specs
        raise FileNotFoundError(f"Candidates file not found: {cand_path}")

    if stage in {"chgnet-only", "md-only", "pybamm-only"} and default_raw.exists():
        specs = candidates_mod.load_raw_candidates(default_raw)
        print(f"      Loaded {len(specs)} raw candidates from {default_raw}.")
        return specs

    specs = candidates_mod.generate_candidates(mode=args.mode)
    print(f"      Generated {len(specs)} candidates (mode={args.mode}).")
    return specs


def _write_v4_preview_csv(specs: list[CandidateSpec], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate_id",
        "formula",
        "family",
        "is_benchmark",
        "raw_cost_usd_per_kg",
        "precursor_score",
        "validation4_passed",
        "validation4_notes",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s in specs:
            writer.writerow({k: getattr(s, k) for k in fieldnames})


def _write_chgnet_v1_summary_csv(
    specs: list[CandidateSpec],
    chgnet_results: dict[str, CHGNetResult],
    output_csv: Path,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate_id",
        "formula",
        "family",
        "is_benchmark",
        "raw_cost_usd_per_kg",
        "avg_voltage_v",
        "theoretical_capacity_mah_g",
        "density_g_cm3",
        "volume_change_pct",
        "e_hull_mev_atom",
        "stability_label",
        "validation1_passed",
        "validation1_notes",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s in specs:
            c = chgnet_results.get(s.candidate_id)
            if c is None:
                continue
            writer.writerow(
                {
                    "candidate_id": s.candidate_id,
                    "formula": s.formula,
                    "family": s.family,
                    "is_benchmark": s.is_benchmark,
                    "raw_cost_usd_per_kg": s.raw_cost_usd_per_kg,
                    "avg_voltage_v": c.avg_voltage_v,
                    "theoretical_capacity_mah_g": c.theoretical_capacity_mah_g,
                    "density_g_cm3": c.density_g_cm3,
                    "volume_change_pct": c.volume_change_pct,
                    "e_hull_mev_atom": c.e_hull_mev_atom,
                    "stability_label": c.stability_label,
                    "validation1_passed": c.validation1_passed,
                    "validation1_notes": c.validation1_notes,
                }
            )


def _load_cached_chgnet_only(specs: list[CandidateSpec], cache_dir: Path) -> dict[str, CHGNetResult]:
    """Load precomputed CHGNet results from cache_dir on CPU without importing PyTorch/CHGNet."""
    loaded: dict[str, CHGNetResult] = {}
    missing = 0
    for spec in specs:
        if not (spec.validation4_passed or spec.is_benchmark):
            continue
        cache_file = cache_dir / f"{spec.candidate_id}.json"
        if cache_file.exists():
            res = CHGNetResult.from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
            loaded[spec.candidate_id] = _evaluate_v1_pure_cpu(res)
        else:
            missing += 1
    print(f"      Loaded {len(loaded)} cached CHGNet results from {cache_dir} (missing: {missing}).")
    return loaded


def run_pipeline(args: argparse.Namespace) -> list[str]:
    """Run the full or staged (CPU/GPU split) screening pipeline."""
    from src import candidates

    stage = getattr(args, "stage", "all") or "all"
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # STAGE: screen-v4 (Pure CPU — generate, filter, and save raw specs)
    # ------------------------------------------------------------------
    if stage == "screen-v4":
        print(f"[CPU Stage: screen-v4] Generating candidates (mode={args.mode})...")
        raw_specs = candidates.generate_candidates(mode=args.mode)
        filtered = candidates.filter_raw_candidates(
            raw_specs,
            max_raw_cost=getattr(args, "max_raw_cost", None),
            min_precursor_score=getattr(args, "min_precursor_score", None),
            max_candidates=getattr(args, "max_candidates", None),
            only_v4_passed=True,
        )
        out_path = Path(getattr(args, "candidates_file", None) or (config.DATA_DIR / "candidates_raw.json"))
        candidates.save_raw_candidates(filtered, out_path)
        preview_csv = config.RESULTS_DIR / "candidates_v4_preview.csv"
        _write_v4_preview_csv(filtered, preview_csv)

        fam_counts: dict[str, int] = {}
        for s in filtered:
            fam_counts[s.family] = fam_counts.get(s.family, 0) + 1
        print(f"      Generated {len(raw_specs)} -> kept {len(filtered)} raw candidates (incl. benchmarks).")
        print(f"      Families: {fam_counts}")
        print(f"      Saved raw candidates JSON : {out_path}")
        print(f"      Saved preview CSV         : {preview_csv}")
        print(
            f"\nNext (switch to T4 GPU): python baterai_cli.py run --stage chgnet-only --candidates-file {out_path}\n"
        )
        return []

    # 1. Candidate loading / generation
    print(f"[1/7] Loading candidates (stage={stage}, mode={args.mode})...")
    specs: list[CandidateSpec] = _load_specs_for_stage(args, candidates, stage)

    # ------------------------------------------------------------------
    # STAGE: chgnet-only (GPU T4 — relax & cache CHGNet, stop before PyBaMM)
    # ------------------------------------------------------------------
    if stage == "chgnet-only":
        from src import chgnet_runner

        eligible_specs = [s for s in specs if s.validation4_passed or s.is_benchmark]
        print(
            f"[GPU Stage: chgnet-only] Running CHGNet screening for {len(eligible_specs)} candidates "
            f"on device={args.device}..."
        )
        chgnet_results: dict[str, CHGNetResult] = {}
        for idx, spec in enumerate(eligible_specs, 1):
            was_cached = (config.CACHE_DIR / f"{spec.candidate_id}.json").exists()
            res = chgnet_runner.run_chgnet_screening(spec, config.CACHE_DIR, device=args.device)
            chgnet_results[spec.candidate_id] = res
            tag = "cache" if was_cached else args.device
            status = "PASS" if res.validation1_passed else "FAIL"
            print(
                f"  [{idx:>3}/{len(eligible_specs)}] {spec.candidate_id:<24s} ({tag}) | "
                f"V={res.avg_voltage_v:.2f}V Cap={res.theoretical_capacity_mah_g:.0f} "
                f"Ehull={res.e_hull_mev_atom:.1f} dV={res.volume_change_pct:.1f}% -> V1:{status}"
            )
        summary_csv = config.RESULTS_DIR / "chgnet_v1_summary.csv"
        _write_chgnet_v1_summary_csv(specs, chgnet_results, summary_csv)
        v1_pass = sum(1 for r in chgnet_results.values() if r.validation1_passed)
        print(f"\nCHGNet stage complete: {len(chgnet_results)} cached | Validation 1 passed: {v1_pass}")
        print(f"Summary written to: {summary_csv}")
        print("Next (switch to CPU runtime): python baterai_cli.py run --stage pybamm-only --device cpu\n")
        return []

    # ------------------------------------------------------------------
    # STAGE: md-only (GPU T4 — run CHGNet NVT-MD only for LFP + top-K)
    # ------------------------------------------------------------------
    if stage == "md-only":
        from src import md_kinetics

        chgnet_results = _load_cached_chgnet_only(specs, config.CACHE_DIR)
        spec_map = {s.candidate_id: s for s in specs}

        pareto_csv = config.RESULTS_DIR / "pareto_top_candidates.csv"
        top_non_bench: list[str] = []
        if pareto_csv.exists():
            with pareto_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    cid = row.get("candidate_id", "")
                    is_bm = str(row.get("is_benchmark", "")).lower() == "true"
                    if cid and not is_bm and cid in chgnet_results:
                        top_non_bench.append(cid)
            top_non_bench = top_non_bench[: args.top_k]

        if not top_non_bench:
            v1_non_bench = [
                (cid, r.theoretical_capacity_mah_g * r.avg_voltage_v)
                for cid, r in chgnet_results.items()
                if r.validation1_passed and cid in spec_map and not spec_map[cid].is_benchmark
            ]
            v1_non_bench.sort(key=lambda kv: kv[1], reverse=True)
            top_non_bench = [cid for cid, _ in v1_non_bench[: args.top_k]]

        kinetics_queue = (["LFP"] if "LFP" in chgnet_results else []) + [
            cid for cid in top_non_bench if cid != "LFP"
        ]
        print(f"[GPU Stage: md-only] Running CHGNet MD for {len(kinetics_queue)} candidates on device={args.device}...")
        lfp_diffusivity: float | None = None
        for idx, cid in enumerate(kinetics_queue, 1):
            spec = spec_map.get(cid)
            chg_res = chgnet_results.get(cid)
            if spec is None or chg_res is None:
                continue
            md_res = _call_md_diffusivity(
                md_kinetics.run_md_diffusivity,
                spec=spec,
                chgnet_res=chg_res,
                cache_dir=config.CACHE_DIR,
                device=args.device,
                lfp_diffusivity=lfp_diffusivity,
            )
            if cid == "LFP" and md_res.diffusivity_cm2_s_300k > 0:
                lfp_diffusivity = md_res.diffusivity_cm2_s_300k
            print(
                f"  [{idx}/{len(kinetics_queue)}] {cid:<24s} | "
                f"D(300K)={md_res.diffusivity_cm2_s_300k:.2e} cm^2/s (rel LFP={md_res.relative_diffusivity_vs_lfp:.2f}x)"
            )
        print("\nMD stage complete. Next (CPU runtime): python baterai_cli.py run --stage pybamm-only --device cpu\n")
        return []

    # ------------------------------------------------------------------
    # STAGE: all or pybamm-only
    # ------------------------------------------------------------------
    from src import pybamm_runner, rate_temp_validation, validation

    if stage == "pybamm-only":
        print("[2/7] Loading cached CHGNet results on CPU (skipping GPU relaxation)...")
        chgnet_results = _load_cached_chgnet_only(specs, config.CACHE_DIR)
    else:
        from src import chgnet_runner

        print(f"[2/7] Running CHGNet screening sequentially on device={args.device}...")
        chgnet_results = {}
        for spec in specs:
            if not (spec.validation4_passed or spec.is_benchmark):
                continue
            res = chgnet_runner.run_chgnet_screening(spec, config.CACHE_DIR, device=args.device)
            chgnet_results[spec.candidate_id] = res

    # 3. PyBaMM SPMe cell simulation (Validation 1 passers + benchmarks)
    print("[3/7] Running PyBaMM cell simulations (CPU)...")
    pybamm_results: dict[str, PyBaMMResult] = {}
    for spec in specs:
        chg_res = chgnet_results.get(spec.candidate_id)
        if chg_res is None:
            continue
        if not (spec.is_benchmark or chg_res.validation1_passed):
            continue
        pyb_res = pybamm_runner.run_pybamm_cell(spec, chg_res)
        pybamm_results[spec.candidate_id] = pyb_res

    # 4. Benchmark calibration (Validation 2)
    print("[4/7] Evaluating benchmark calibration (Validation 2)...")
    report = validation.evaluate_benchmarks(
        specs,
        chgnet_results,
        pybamm_results,
        config.RESULTS_DIR / "calibration_report.md",
    )

    # 5. Initial Pareto front & Top-K kinetics selection
    print("[5/7] Computing initial Pareto front and selecting top-K for kinetics...")
    records = pareto.build_candidate_records(specs, chgnet_results, pybamm_results)
    initial_pareto_ids = pareto.compute_pareto_front(records)
    kinetics_ids = pareto.select_top_k_for_kinetics(
        initial_pareto_ids,
        records,
        top_k=args.top_k,
        include_lfp=False,
    )
    if "LFP" in chgnet_results and "LFP" not in kinetics_ids:
        kinetics_queue = ["LFP", *kinetics_ids]
    else:
        kinetics_queue = kinetics_ids

    # 6. Validation 3: MD diffusivity & Rate/Temperature PyBaMM sweep
    md_results: dict[str, MDKineticsResult] = {}
    rate_temp_results: dict[str, RateTempResult] = {}
    spec_map = {s.candidate_id: s for s in specs}

    if args.skip_md:
        print("[6/7] Skipping Validation 3 (--skip-md enabled).")
    elif stage == "pybamm-only":
        print(f"[6/7] Running Validation 3 on CPU using cached MD files for {len(kinetics_queue)} candidates...")
        lfp_diffusivity = None
        missing_md: list[str] = []
        for cid in kinetics_queue:
            spec = spec_map.get(cid)
            chg_res = chgnet_results.get(cid)
            md_cache_file = config.CACHE_DIR / f"{cid}_md.json"
            if spec is None or chg_res is None:
                continue
            if not md_cache_file.exists():
                missing_md.append(cid)
                continue
            md_res = MDKineticsResult.from_dict(json.loads(md_cache_file.read_text(encoding="utf-8")))
            if cid == "LFP" and md_res.diffusivity_cm2_s_300k > 0:
                lfp_diffusivity = md_res.diffusivity_cm2_s_300k
                md_res.relative_diffusivity_vs_lfp = 1.0
            elif lfp_diffusivity and lfp_diffusivity > 0:
                md_res.relative_diffusivity_vs_lfp = round(md_res.diffusivity_cm2_s_300k / lfp_diffusivity, 4)
            md_results[cid] = md_res
            rt_res = _call_rate_temp(
                rate_temp_validation.run_rate_temp_sensitivity,
                spec=spec,
                chgnet_res=chg_res,
                md_res=md_res,
            )
            rate_temp_results[cid] = rt_res
        if missing_md:
            print(
                f"      Note: {len(missing_md)} top candidate(s) lack cached MD ({', '.join(missing_md)}). "
                "Run `--stage md-only` on T4 GPU to compute their MD diffusivity."
            )
    else:
        from src import md_kinetics

        print(f"[6/7] Running Validation 3 (MD + Rate/Temp) for {len(kinetics_queue)} candidates...")
        lfp_diffusivity = None
        for cid in kinetics_queue:
            spec = spec_map.get(cid)
            chg_res = chgnet_results.get(cid)
            if spec is None or chg_res is None:
                continue

            md_res = _call_md_diffusivity(
                md_kinetics.run_md_diffusivity,
                spec=spec,
                chgnet_res=chg_res,
                cache_dir=config.CACHE_DIR,
                device=args.device,
                lfp_diffusivity=lfp_diffusivity,
            )
            if cid == "LFP" and md_res.diffusivity_cm2_s_300k > 0:
                lfp_diffusivity = md_res.diffusivity_cm2_s_300k
                if md_res.relative_diffusivity_vs_lfp <= 0:
                    md_res.relative_diffusivity_vs_lfp = 1.0
            elif lfp_diffusivity and lfp_diffusivity > 0 and md_res.relative_diffusivity_vs_lfp <= 0:
                md_res.relative_diffusivity_vs_lfp = (
                    md_res.diffusivity_cm2_s_300k / lfp_diffusivity
                )
            md_results[cid] = md_res

            rt_res = _call_rate_temp(
                rate_temp_validation.run_rate_temp_sensitivity,
                spec=spec,
                chgnet_res=chg_res,
                md_res=md_res,
            )
            rate_temp_results[cid] = rt_res

    # 7. Final Pareto export & plots
    print("[7/7] Exporting CSV reports and rendering plots...")
    final_pareto_ids = pareto.analyze_and_plot(
        specs=specs,
        chgnet_results=chgnet_results,
        pybamm_results=pybamm_results,
        md_results=md_results,
        rate_temp_results=rate_temp_results,
        results_dir=config.RESULTS_DIR,
    )

    _print_summary(
        specs=specs,
        chgnet_results=chgnet_results,
        pybamm_results=pybamm_results,
        md_results=md_results,
        rate_temp_results=rate_temp_results,
        report=report,
        pareto_ids=final_pareto_ids,
    )
    return final_pareto_ids


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
