"""Unified code-first & AI-agent-friendly CLI for battery cathode research (CHGNet + PyBaMM).

Examples (Google Colab / Linux / local):
    python baterai_cli.py check --deep --json
    python baterai_cli.py schema
    python baterai_cli.py profiles --json
    python baterai_cli.py run --profile balanced_strict --set cell.anode_specific_capacity_mah_g=450
    python baterai_cli.py custom --family layered --metals Ni=3,Mn=2,Al=1 --json
    python baterai_cli.py recipe --formula Li6Mn2Al(NiO4)3 --grams 50 --route coprecipitation --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.env_check import run_env_check
from src.research_api import BatteryLab, compute_precursor_recipe, list_profiles


def _parse_kv_floats(raw: str) -> dict[str, float]:
    """Parse comma-separated `Key=Val` pairs such as `Ni=3,Mn=2,Al=1` or `Li=80,Ni=15`."""
    out: dict[str, float] = {}
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Expected Key=Value format, got '{token}'")
        k, v = token.split("=", 1)
        out[k.strip()] = float(v.strip())
    if not out:
        raise ValueError("At least one Key=Value pair is required.")
    return out


def _cmd_check(args: argparse.Namespace) -> int:
    report = run_env_check(require_cuda=args.require_cuda, deep=args.deep)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_table())
    return 0 if report.ok else 1


def _cmd_schema(_args: argparse.Namespace) -> int:
    print(json.dumps(BatteryLab.get_parameter_schema(), indent=2))
    return 0


def _cmd_profiles(args: argparse.Namespace) -> int:
    profs = list_profiles()
    if args.json:
        print(json.dumps(profs, indent=2))
        return 0
    if not profs:
        print("No profiles found in profiles/.")
        return 0
    print("=" * 78)
    print("AVAILABLE RESEARCH PROFILES (profiles/*.yaml)")
    print("=" * 78)
    for p in profs:
        print(f"- {p['name']:<18s} | {p['description']}")
    print("=" * 78)
    return 0


def _apply_cli_overrides(lab: BatteryLab, args: argparse.Namespace) -> BatteryLab:
    if getattr(args, "mode", None):
        lab.mode = args.mode
    if getattr(args, "stage", None):
        lab.stage = args.stage
    if getattr(args, "candidates_file", None):
        lab.candidates_file = Path(args.candidates_file)
    if getattr(args, "max_raw_cost", None) is not None:
        lab.max_raw_cost = args.max_raw_cost
    if getattr(args, "min_precursor_score", None) is not None:
        lab.min_precursor_score = args.min_precursor_score
    if getattr(args, "max_candidates", None) is not None:
        lab.max_candidates = args.max_candidates
    if getattr(args, "device", None):
        lab.device = args.device
    if getattr(args, "top_k", None) is not None:
        lab.top_k = args.top_k
    if getattr(args, "skip_md", False):
        lab.skip_md = True
    if getattr(args, "aging_cycles", None) is not None:
        lab.pybamm_aging_cycles = args.aging_cycles
    if getattr(args, "max_dv", None) is not None:
        lab.set_validation1(max_volume_change_pct=args.max_dv)
    if getattr(args, "max_v", None) is not None:
        lab.set_validation1(max_voltage_v=args.max_v)
    if getattr(args, "max_ehull", None) is not None:
        lab.set_validation1(e_hull_metastable_mev=args.max_ehull)
    if getattr(args, "min_cap", None) is not None:
        lab.set_validation1(min_capacity_mah_g=args.min_cap)
    if getattr(args, "forbid", None):
        lab.set_forbidden_elements([x.strip() for x in args.forbid.split(",") if x.strip()])
    if getattr(args, "costs", None):
        lab.set_element_costs(**_parse_kv_floats(args.costs))
    if getattr(args, "results_dir", None):
        lab.results_dir = Path(args.results_dir)
    # Universal repeatable --set section.key=value overrides
    for expr in getattr(args, "set", None) or []:
        if "=" not in expr:
            raise ValueError(f"Invalid --set expression '{expr}'. Expected section.key=value.")
        k, v = expr.split("=", 1)
        lab.set_param(k.strip(), v.strip())
    return lab


def _cmd_run(args: argparse.Namespace) -> int:
    lab = BatteryLab.from_profile(args.profile) if args.profile else BatteryLab()
    _apply_cli_overrides(lab, args)
    if args.save_profile:
        saved = lab.save_profile(args.save_profile)
        if not args.json:
            print(f"Saved customized profile to: {saved}")
    pareto_ids = lab.run_screening(check_env=not args.no_env_check, deep_env_check=args.deep_check)
    if args.json:
        print(
            json.dumps(
                {
                    "profile": lab.name,
                    "mode": lab.mode,
                    "stage": lab.stage,
                    "device": lab.device,
                    "candidates_file": str(lab.candidates_file) if lab.candidates_file else None,
                    "results_dir": str(lab.results_dir),
                    "pareto_ids": pareto_ids,
                },
                indent=2,
            )
        )
    return 0


def _cmd_custom(args: argparse.Namespace) -> int:
    lab = BatteryLab.from_profile(args.profile) if args.profile else BatteryLab()
    _apply_cli_overrides(lab, args)
    metals = _parse_kv_floats(args.metals)
    p_sub = _parse_kv_floats(args.p_sub) if args.p_sub else None
    res = lab.test_custom(
        family=args.family,
        metals=metals,
        candidate_id=args.name,
        p_sub=p_sub,
        run_md=args.with_md,
        check_env=not args.no_env_check,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(res.format_summary())
    return 0


def _cmd_recipe(args: argparse.Namespace) -> int:
    rows = compute_precursor_recipe(
        formula=args.formula,
        target_grams=args.grams,
        li_excess_pct=args.li_excess,
        route=args.route,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "formula": args.formula,
                    "target_grams": args.grams,
                    "li_excess_pct": args.li_excess,
                    "route": args.route,
                    "precursors": rows,
                },
                indent=2,
            )
        )
        return 0
    print("=" * 72)
    print(f"LAB PRECURSOR RECIPE: {args.formula} | Target={args.grams:g} g | Route={args.route}")
    print("=" * 72)
    print(f"{'Elem':<6s} {'Precursor':<22s} {'Moles':>10s} {'Mass (g)':>12s}  Note")
    print("-" * 72)
    for r in rows:
        print(
            f"{r['element']:<6s} {r['precursor']:<22s} "
            f"{r['moles_precursor']:>10.4f} {r['grams']:>12.3f}  {r['note']}"
        )
    print("=" * 72)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="baterai_cli.py",
        description="Code-first & AI-agent-friendly CHGNet + PyBaMM battery cathode research CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # check
    p_chk = sub.add_parser("check", help="Verify Python, packages, GPU/CUDA, PyBaMM solver, and disk/cache.")
    p_chk.add_argument("--deep", action="store_true", help="Also load CHGNet weights and run 1 inference check.")
    p_chk.add_argument("--require-cuda", action="store_true", help="Fail if CUDA GPU is unavailable.")
    p_chk.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_chk.set_defaults(func=_cmd_check)

    # schema
    p_sch = sub.add_parser("schema", help="Print full JSON schema of all customizable parameters and defaults.")
    p_sch.set_defaults(func=_cmd_schema)

    # profiles
    p_prof = sub.add_parser("profiles", help="List available preset YAML research profiles.")
    p_prof.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_prof.set_defaults(func=_cmd_profiles)

    # run
    p_run = sub.add_parser("run", help="Run full, broad, or staged (CPU/GPU) screening with a preset profile.")
    p_run.add_argument("--profile", default="balanced_strict", help="Profile name in profiles/ or path to YAML/JSON.")
    p_run.add_argument("--mode", choices=["quick", "full", "broad"], default=None, help="Candidate scope ('quick', 'full', or 'broad' for 100+ candidates).")
    p_run.add_argument(
        "--stage",
        choices=["all", "screen-v4", "chgnet-only", "md-only", "pybamm-only"],
        default="all",
        help="Execution stage for CPU/GPU quota splitting (default: all).",
    )
    p_run.add_argument(
        "--candidates-file",
        default=None,
        help="Path to save/load raw CandidateSpec JSON (default: data/candidates_raw.json in staged runs).",
    )
    p_run.add_argument("--max-raw-cost", type=float, default=None, help="Max raw cathode cost (USD/kg) filter for screen-v4.")
    p_run.add_argument("--min-precursor-score", type=float, default=None, help="Min precursor score (0..1) filter for screen-v4.")
    p_run.add_argument("--max-candidates", type=int, default=None, help="Max non-benchmark candidates saved in screen-v4.")
    p_run.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None, help="Override compute device.")
    p_run.add_argument("--top-k", type=int, default=None, help="Number of top Pareto candidates for Validation 3.")
    p_run.add_argument("--skip-md", action="store_true", help="Skip MD + multi-C-rate/temp Validation 3.")
    p_run.add_argument("--aging-cycles", type=int, default=None, help="PyBaMM aging cycles (e.g. 50, 150, 200).")
    p_run.add_argument("--max-dv", type=float, default=None, help="Override max volume expansion %% (Validation 1).")
    p_run.add_argument("--max-v", type=float, default=None, help="Override max average voltage V (Validation 1).")
    p_run.add_argument("--max-ehull", type=float, default=None, help="Override max metastable E_hull meV/atom.")
    p_run.add_argument("--min-cap", type=float, default=None, help="Override min active capacity mAh/g.")
    p_run.add_argument("--forbid", default=None, help="Comma-separated forbidden elements (e.g. Co,Ni,V,Cr).")
    p_run.add_argument("--costs", default=None, help="Override element USD/kg (e.g. Li=70,Ni=14).")
    p_run.add_argument(
        "--set",
        action="append",
        default=[],
        help="Repeatable universal parameter override: section.key=value (see `baterai_cli.py schema`).",
    )
    p_run.add_argument("--results-dir", default=None, help="Custom output folder for CSVs and PNGs.")
    p_run.add_argument("--save-profile", default=None, help="Save this customized configuration to a YAML/JSON file.")
    p_run.add_argument("--deep-check", action="store_true", help="Include CHGNet model load in pre-flight check.")
    p_run.add_argument("--no-env-check", action="store_true", help="Skip pre-flight environment check.")
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary at the end.")
    p_run.set_defaults(func=_cmd_run)

    # custom
    p_cust = sub.add_parser("custom", help="Test a single custom cathode composition (CHGNet + PyBaMM).")
    p_cust.add_argument("--family", required=True, choices=["olivine", "spinel", "layered"], help="Crystal family.")
    p_cust.add_argument("--metals", required=True, help="Metal ratios/counts, e.g. Ni=3,Mn=2,Al=1 or Fe=0.5,Mn=0.5.")
    p_cust.add_argument("--p-sub", default=None, help="Optional olivine P-site substitution, e.g. P=3,Si=1.")
    p_cust.add_argument("--name", default=None, help="Custom candidate ID.")
    p_cust.add_argument("--profile", default="balanced_strict", help="Base parameter profile.")
    p_cust.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p_cust.add_argument("--aging-cycles", type=int, default=None)
    p_cust.add_argument(
        "--set",
        action="append",
        default=[],
        help="Repeatable universal parameter override: section.key=value (see `baterai_cli.py schema`).",
    )
    p_cust.add_argument("--with-md", action="store_true", help="Also run CHGNet MD + PyBaMM multi-C-rate/temp.")
    p_cust.add_argument("--no-env-check", action="store_true")
    p_cust.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_cust.set_defaults(func=_cmd_custom)

    # recipe
    p_rec = sub.add_parser("recipe", help="Calculate lab precursor weights (g) for any cathode formula.")
    p_rec.add_argument("--formula", required=True, help="Cathode formula, e.g. Li6Mn2Al(NiO4)3 or LiFePO4.")
    p_rec.add_argument("--grams", type=float, default=50.0, help="Target cathode powder mass in grams.")
    p_rec.add_argument("--li-excess", type=float, default=5.0, help="Lithium molar excess percentage (default 5%%).")
    p_rec.add_argument(
        "--route",
        choices=["coprecipitation", "sol-gel", "solid-state"],
        default="coprecipitation",
        help="Synthesis route.",
    )
    p_rec.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_rec.set_defaults(func=_cmd_recipe)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
