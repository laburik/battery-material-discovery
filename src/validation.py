"""Validation 2: Benchmark calibration of LFP, LMO, and NMC111 against literature bands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import config
from src.schemas import CHGNetResult, CalibrationReport, CandidateSpec, PyBaMMResult

_BENCHMARK_ALIASES: dict[str, tuple[str, ...]] = {
    "LFP": ("LFP", "LIFEPO4"),
    "LMO": ("LMO", "LIMN2O4"),
    "NMC111": ("NMC111", "NMC", "LINI0.333MN0.333CO0.333O2", "LINI1/3MN1/3CO1/3O2"),
}


def _match_benchmark_spec(
    benchmark_key: str,
    specs: list[CandidateSpec],
) -> CandidateSpec | None:
    """Find the CandidateSpec corresponding to a benchmark key (LFP, LMO, NMC111)."""
    aliases = _BENCHMARK_ALIASES.get(benchmark_key, (benchmark_key,))
    for spec in specs:
        cid_upper = spec.candidate_id.upper()
        formula_upper = spec.formula.upper().replace(" ", "")
        if cid_upper == benchmark_key or any(alias in cid_upper for alias in aliases):
            return spec
        if any(alias in formula_upper for alias in aliases):
            return spec
    return None


def _relative_band_deviation(value: float, lo: float, hi: float) -> float:
    """Return fractional distance outside [lo, hi] (0.0 if inside band)."""
    if lo <= value <= hi:
        return 0.0
    if value < lo:
        return (lo - value) / lo if lo > 0 else 1.0
    return (value - hi) / hi if hi > 0 else 1.0


def evaluate_benchmarks(
    specs: list[CandidateSpec],
    chgnet_results: dict[str, CHGNetResult],
    pybamm_results: dict[str, PyBaMMResult],
    output_md: Path,
) -> CalibrationReport:
    """Evaluate LFP, LMO, and NMC111 benchmarks against literature bands and trend ordering."""
    benchmark_entries: list[dict[str, Any]] = []
    sim_by_key: dict[str, dict[str, float]] = {}

    total_checks = 0
    passed_checks = 0
    max_deviation = 0.0
    missing_or_failed: list[str] = []

    for bench_key, bands in config.BENCHMARK_LITERATURE.items():
        spec = _match_benchmark_spec(bench_key, specs)
        if spec is None:
            missing_or_failed.append(f"{bench_key} (missing spec)")
            benchmark_entries.append(
                {
                    "benchmark": bench_key,
                    "candidate_id": None,
                    "converged": False,
                    "metrics": {},
                    "passed_count": 0,
                    "total_count": len(bands),
                }
            )
            total_checks += len(bands)
            continue

        cid = spec.candidate_id
        c_res = chgnet_results.get(cid)
        p_res = pybamm_results.get(cid)
        if c_res is None or p_res is None or not p_res.converged:
            reason = "missing CHGNet/PyBaMM result" if (c_res is None or p_res is None) else "PyBaMM did not converge"
            missing_or_failed.append(f"{bench_key} ({reason})")
            benchmark_entries.append(
                {
                    "benchmark": bench_key,
                    "candidate_id": cid,
                    "converged": False,
                    "metrics": {},
                    "passed_count": 0,
                    "total_count": len(bands),
                }
            )
            total_checks += len(bands)
            continue

        metric_values = {
            "avg_voltage_v": float(c_res.avg_voltage_v),
            "theoretical_capacity_mah_g": float(c_res.theoretical_capacity_mah_g),
            "cell_energy_wh_kg": float(p_res.cell_energy_wh_kg),
            "cell_cost_usd_kwh": float(p_res.cell_cost_usd_kwh),
        }
        sim_by_key[bench_key] = {
            **metric_values,
            "cycles_to_80_soh": float(p_res.cycles_to_80_soh),
        }

        metrics_report: dict[str, dict[str, Any]] = {}
        bench_passed = 0
        for metric_name, (lo, hi) in bands.items():
            val = metric_values[metric_name]
            in_band = bool(lo <= val <= hi)
            dev = _relative_band_deviation(val, lo, hi)
            max_deviation = max(max_deviation, dev)
            total_checks += 1
            if in_band:
                passed_checks += 1
                bench_passed += 1
            metrics_report[metric_name] = {
                "value": val,
                "band": [lo, hi],
                "in_band": in_band,
                "deviation_pct": round(dev * 100.0, 2),
            }

        benchmark_entries.append(
            {
                "benchmark": bench_key,
                "candidate_id": cid,
                "converged": True,
                "cycles_to_80_soh": float(p_res.cycles_to_80_soh),
                "metrics": metrics_report,
                "passed_count": bench_passed,
                "total_count": len(bands),
            }
        )

    # Check physical relative trend ordering across benchmarks
    trend_checks: list[dict[str, Any]] = []

    def _add_trend(label: str, lhs_key: str, rhs_key: str, metric: str, op: str) -> None:
        if lhs_key not in sim_by_key or rhs_key not in sim_by_key:
            trend_checks.append(
                {"trend": label, "detail": "skipped (missing benchmark)", "passed": False}
            )
            return
        lhs = sim_by_key[lhs_key][metric]
        rhs = sim_by_key[rhs_key][metric]
        passed = (lhs > rhs) if op == ">" else (lhs < rhs)
        trend_checks.append(
            {
                "trend": label,
                "detail": f"{lhs_key}={lhs:.2f} {op} {rhs_key}={rhs:.2f}",
                "passed": bool(passed),
            }
        )

    _add_trend("NMC111 higher Wh/kg than LFP", "NMC111", "LFP", "cell_energy_wh_kg", ">")
    _add_trend("NMC111 higher Wh/kg than LMO", "NMC111", "LMO", "cell_energy_wh_kg", ">")
    _add_trend("LMO higher voltage than LFP", "LMO", "LFP", "avg_voltage_v", ">")
    _add_trend("LFP lower $/kWh than NMC111", "LFP", "NMC111", "cell_cost_usd_kwh", "<")

    trends_passed = sum(1 for t in trend_checks if t["passed"])
    trends_total = len(trend_checks)

    # Determine overall PASS / WARN / FAIL status
    if missing_or_failed or passed_checks < max(1, total_checks // 2) or (trends_total - trends_passed) >= 2:
        status = "FAIL"
    elif trends_passed == trends_total and passed_checks >= total_checks - 2 and max_deviation <= 0.15:
        status = "PASS"
    else:
        status = "WARN"

    lines = [
        "# Benchmark Calibration Report (Validation 2)",
        "",
        f"**Overall Status:** `{status}` ({passed_checks}/{total_checks} band checks passed, "
        f"{trends_passed}/{trends_total} relative trends passed)",
        "",
    ]
    if missing_or_failed:
        lines.append(f"**Missing / Unconverged Benchmarks:** {', '.join(missing_or_failed)}")
        lines.append("")

    lines.extend(
        [
            "## Literature Band Comparison",
            "",
            "| Benchmark | Candidate ID | Metric | Simulated | Literature Band | Status |",
            "|---|---|---|---|---|---|",
        ]
    )
    for entry in benchmark_entries:
        bkey = entry["benchmark"]
        cid = entry["candidate_id"] or "N/A"
        if not entry["converged"]:
            lines.append(f"| {bkey} | {cid} | ALL | N/A | - | FAIL (not converged) |")
            continue
        for mname, minfo in entry["metrics"].items():
            lo, hi = minfo["band"]
            badge = "PASS" if minfo["in_band"] else f"OUT ({minfo['deviation_pct']:.1f}%)"
            lines.append(
                f"| {bkey} | {cid} | `{mname}` | {minfo['value']:.3f} | [{lo:.2f}, {hi:.2f}] | {badge} |"
            )

    lines.extend(
        [
            "",
            "## Relative Trend Checks",
            "",
            "| Trend | Observed Comparison | Result |",
            "|---|---|---|",
        ]
    )
    for t in trend_checks:
        res_str = "PASS" if t["passed"] else "FAIL"
        lines.append(f"| {t['trend']} | {t['detail']} | {res_str} |")

    markdown_summary = "\n".join(lines) + "\n"
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown_summary, encoding="utf-8")

    return CalibrationReport(
        status=status,
        benchmarks=benchmark_entries,
        markdown_summary=markdown_summary,
    )
