"""Pre-flight environment verification for the CHGNet + PyBaMM battery research toolkit."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import config

REQUIRED_PACKAGES: tuple[str, ...] = (
    "torch",
    "chgnet",
    "pymatgen",
    "ase",
    "pybamm",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "yaml",
)


@dataclass
class CheckItem:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EnvCheckReport:
    ok: bool
    recommended_device: str  # "cuda" | "cpu"
    checks: list[CheckItem] = field(default_factory=list)

    def format_table(self) -> str:
        lines = [
            "=" * 76,
            "PRE-FLIGHT ENVIRONMENT CHECK",
            "=" * 76,
        ]
        for item in self.checks:
            tag = f"[{item.status:4s}]"
            lines.append(f"{tag} {item.name:<24s} : {item.detail}")
        lines.append("-" * 76)
        overall = "READY" if self.ok else "BLOCKED (fix FAIL items before running)"
        lines.append(f"Overall Status: {overall} | Recommended device: {self.recommended_device}")
        lines.append("=" * 76)
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "recommended_device": self.recommended_device,
            "checks": [c.to_dict() for c in self.checks],
        }


def is_google_colab() -> bool:
    """Return True when running inside a Google Colab runtime (notebook or shell subprocess)."""
    return (
        "google.colab" in sys.modules
        or bool(os.environ.get("COLAB_RELEASE_TAG"))
        or bool(os.environ.get("COLAB_GPU"))
    )


def run_env_check(
    require_cuda: bool = False,
    deep: bool = False,
) -> EnvCheckReport:
    """Verify Python, runtime environment, packages, GPU/CUDA, disk space, and optional CHGNet smoke test."""
    checks: list[CheckItem] = []
    recommended_device = "cpu"
    on_colab = is_google_colab()

    # 1. Python version check (3.10 - 3.13 supported for torch/chgnet/pybamm on Colab & local)
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro} ({platform.system()} {platform.architecture()[0]})"
    if (3, 10) <= (ver.major, ver.minor) <= (3, 13):
        checks.append(CheckItem("Python Version", "PASS", ver_str))
    else:
        checks.append(
            CheckItem(
                "Python Version",
                "WARN",
                f"{ver_str} (Python 3.10-3.13 recommended for torch/chgnet/pybamm)",
            )
        )

    # 2. Runtime / virtual environment check
    in_venv = sys.prefix != sys.base_prefix
    venv_path = config.WORKSPACE_DIR / ".venv"
    if on_colab:
        colab_tag = os.environ.get("COLAB_RELEASE_TAG", "managed runtime")
        checks.append(CheckItem("Runtime Environment", "PASS", f"Google Colab ({colab_tag})"))
    elif in_venv:
        checks.append(CheckItem("Runtime Environment", "PASS", f"Virtualenv active: {sys.prefix}"))
    elif venv_path.exists():
        hint = ".venv\\Scripts\\python.exe" if platform.system() == "Windows" else ".venv/bin/python"
        checks.append(
            CheckItem(
                "Runtime Environment",
                "WARN",
                f"Not using .venv (found at {venv_path}). Run via {hint}",
            )
        )
    else:
        checks.append(CheckItem("Runtime Environment", "PASS", f"System/container Python ({sys.prefix})"))

    # 3. Required packages check
    missing_pkgs: list[str] = []
    versions: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            v = getattr(mod, "__version__", "ok")
            if pkg in ("torch", "chgnet", "pybamm", "pymatgen"):
                versions.append(f"{pkg}={v}")
        except Exception:
            missing_pkgs.append(pkg)

    if not missing_pkgs:
        checks.append(CheckItem("Core Packages", "PASS", ", ".join(versions)))
    else:
        checks.append(
            CheckItem(
                "Core Packages",
                "FAIL",
                f"Missing: {', '.join(missing_pkgs)}",
            )
        )

    # 4. GPU / CUDA check
    if "torch" not in missing_pkgs:
        try:
            import torch

            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                total_gb = props.total_memory / (1024 ** 3)
                cuda_ver = torch.version.cuda or "unknown"
                # Quick tensor op on GPU to catch sm_120 / kernel mismatch early
                x = torch.zeros(4, device="cuda") + 1.0
                _ = float(x.sum().item())
                recommended_device = "cuda"
                checks.append(
                    CheckItem(
                        "GPU / CUDA",
                        "PASS",
                        f"{gpu_name} ({total_gb:.1f} GB VRAM, CUDA {cuda_ver})",
                    )
                )
            else:
                status = "FAIL" if require_cuda else "WARN"
                checks.append(
                    CheckItem(
                        "GPU / CUDA",
                        status,
                        "CUDA not available; will fall back to CPU (slower for CHGNet)",
                    )
                )
        except Exception as exc:
            status = "FAIL" if require_cuda else "WARN"
            checks.append(CheckItem("GPU / CUDA", status, f"CUDA init error: {exc}"))
    else:
        checks.append(CheckItem("GPU / CUDA", "FAIL", "Skipped because torch is not installed"))

    # 5. PyBaMM solver check
    if "pybamm" not in missing_pkgs:
        try:
            import pybamm

            solver_cls = getattr(pybamm, config.PYBAMM_SOLVER_NAME, None)
            if solver_cls is not None:
                _ = solver_cls()
                checks.append(CheckItem("PyBaMM Solver", "PASS", f"{config.PYBAMM_SOLVER_NAME} ready"))
            else:
                checks.append(
                    CheckItem("PyBaMM Solver", "FAIL", f"Solver {config.PYBAMM_SOLVER_NAME} not found")
                )
        except Exception as exc:
            checks.append(CheckItem("PyBaMM Solver", "FAIL", f"Solver init failed: {exc}"))

    # 6. Writable workspace directories & disk space
    try:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        probe = config.CACHE_DIR / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        free_gb = shutil.disk_usage(config.WORKSPACE_DIR).free / (1024 ** 3)
        disk_status = "PASS" if free_gb >= 2.0 else "WARN"
        cached_count = len([p for p in config.CACHE_DIR.glob("*.json") if not p.name.endswith("_md.json") and p.name not in ("reference_phases.json", "full_energies.json")])
        checks.append(
            CheckItem(
                "Cache & Disk",
                disk_status,
                f"Writable | {free_gb:.1f} GB free | {cached_count} cached candidates",
            )
        )
    except Exception as exc:
        checks.append(CheckItem("Cache & Disk", "FAIL", f"Directory not writable: {exc}"))

    # 7. Optional deep smoke check (loads CHGNet weights + predicts 1 small cell)
    if deep and not missing_pkgs:
        try:
            from chgnet.model.model import CHGNet
            from pymatgen.core import Lattice, Structure

            model = CHGNet.load(use_device=recommended_device, verbose=False)
            s = Structure(Lattice.cubic(4.0), ["Li", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
            out = model.predict_structure(s)
            checks.append(
                CheckItem(
                    "CHGNet Deep Smoke",
                    "PASS",
                    f"Loaded on {recommended_device}, test E={float(out['e']):.3f} eV/atom",
                )
            )
        except Exception as exc:
            checks.append(CheckItem("CHGNet Deep Smoke", "FAIL", f"CHGNet inference failed: {exc}"))

    ok = all(item.status != "FAIL" for item in checks)
    return EnvCheckReport(ok=ok, recommended_device=recommended_device, checks=checks)


def assert_env_ready(require_cuda: bool = False, deep: bool = False, quiet: bool = False) -> EnvCheckReport:
    """Run environment check, optionally print report, and raise RuntimeError if any FAIL exists."""
    report = run_env_check(require_cuda=require_cuda, deep=deep)
    if not quiet:
        print(report.format_table())
    if not report.ok:
        failed = [f"{c.name}: {c.detail}" for c in report.checks if c.status == "FAIL"]
        raise RuntimeError("Environment check failed:\n  - " + "\n  - ".join(failed))
    return report


if __name__ == "__main__":
    deep_flag = "--deep" in sys.argv
    req_cuda = "--require-cuda" in sys.argv
    rep = run_env_check(require_cuda=req_cuda, deep=deep_flag)
    print(rep.format_table())
    sys.exit(0 if rep.ok else 1)
