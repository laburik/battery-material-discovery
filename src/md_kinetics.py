"""CHGNet NVT molecular dynamics and Arrhenius Li-ion diffusivity estimation."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from chgnet.model.dynamics import MolecularDynamics
from pymatgen.core import Structure

from src.chgnet_runner import _get_model_and_optimizer
from src.schemas import CHGNetResult, MDKineticsResult

logger = logging.getLogger(__name__)

KB_EV_PER_K = 8.617333262e-5
DIFF_MIN_CM2_S = 1e-15
DIFF_MAX_CM2_S = 1e-7


def compute_msd_and_diffusivity(positions_history: np.ndarray, dt_fs: float) -> float:
    """Compute 3D diffusivity (cm^2/s) from unwrapped Li positions (n_frames, n_li, 3) in Angstrom."""
    arr = np.asarray(positions_history, dtype=float)
    if arr.ndim != 3 or arr.shape[0] < 5 or arr.shape[1] == 0 or arr.shape[2] != 3 or dt_fs <= 0:
        return 0.0

    start = int(0.2 * arr.shape[0])
    traj = arr[start:]
    n_frames = traj.shape[0]
    if n_frames < 4:
        return 0.0

    max_lag = max(2, n_frames // 2)
    lags = np.arange(1, max_lag + 1, dtype=int)
    msd_vals = np.empty(len(lags), dtype=float)

    for idx, lag in enumerate(lags):
        disp = traj[lag:] - traj[:-lag]  # shape: (n_frames - lag, n_li, 3)
        sq_dist = np.sum(disp * disp, axis=-1)
        msd_vals[idx] = float(np.mean(sq_dist))

    fit_start = max(0, len(lags) // 10)
    t_lags = lags[fit_start:] * float(dt_fs)
    y_msd = msd_vals[fit_start:]
    if len(t_lags) < 2:
        t_lags = lags * float(dt_fs)
        y_msd = msd_vals

    # Linear fit MSD(t) = slope * t + intercept; 1 A^2/fs = 0.1 cm^2/s, D = slope / 6
    slope = float(np.polyfit(t_lags, y_msd, 1)[0])
    if not math.isfinite(slope) or slope <= 0.0:
        return 0.0

    diffusivity_cm2_s = (slope * 0.1) / 6.0
    if not math.isfinite(diffusivity_cm2_s) or diffusivity_cm2_s <= 0.0:
        return 0.0
    return float(diffusivity_cm2_s)


def extrapolate_arrhenius_300k(
    d_by_temp: dict[int, float],
    fallback_ea_ev: float = 0.35,
) -> tuple[float, bool, str]:
    """Arrhenius-extrapolate high-T diffusivities to 300 K with safe physical clamping."""
    valid = {t: d for t, d in sorted(d_by_temp.items()) if d > 0.0 and math.isfinite(d)}
    if not valid:
        return DIFF_MIN_CM2_S, False, "Zero/non-positive MSD slope at all MD temperatures; clamped to 1e-15 cm^2/s"

    if len(valid) >= 2:
        temps = sorted(valid.keys())
        t_low, t_high = temps[0], temps[-1]
        d_low, d_high = valid[t_low], valid[t_high]

        if d_high > d_low:
            inv_t_low = 1.0 / t_low
            inv_t_high = 1.0 / t_high
            slope = (math.log(d_high) - math.log(d_low)) / (inv_t_high - inv_t_low)
            ea_ev = -slope * KB_EV_PER_K
            # Clamp extreme apparent activation energies from short MD trajectories
            if 0.05 <= ea_ev <= 1.2:
                ln_d_300 = math.log(d_low) + slope * ((1.0 / 300.0) - inv_t_low)
                d_300 = min(DIFF_MAX_CM2_S, max(DIFF_MIN_CM2_S, math.exp(ln_d_300)))
                return float(d_300), True, f"Arrhenius fit Ea={ea_ev:.3f} eV from {temps} K"

        # Non-monotonic or extreme apparent Ea fallback using highest-T measurement
        d_ref = d_high
        ln_d_300 = math.log(d_ref) - (fallback_ea_ev / KB_EV_PER_K) * ((1.0 / 300.0) - (1.0 / t_high))
        d_300 = min(DIFF_MAX_CM2_S, max(DIFF_MIN_CM2_S, math.exp(ln_d_300)))
        return (
            float(d_300),
            False,
            f"Noisy Arrhenius slope (D({t_low}K)={d_low:.2e}, D({t_high}K)={d_high:.2e}); fallback Ea={fallback_ea_ev:.2f} eV",
        )

    # Single valid temperature
    t_only, d_only = next(iter(valid.items()))
    ln_d_300 = math.log(d_only) - (fallback_ea_ev / KB_EV_PER_K) * ((1.0 / 300.0) - (1.0 / t_only))
    d_300 = min(DIFF_MAX_CM2_S, max(DIFF_MIN_CM2_S, math.exp(ln_d_300)))
    return float(d_300), False, f"Single-T ({t_only} K) extrapolation with fallback Ea={fallback_ea_ev:.2f} eV"


def _make_md_supercell(struct: Structure, min_atoms: int = 32, max_atoms: int = 64) -> Structure:
    """Scale small cells along shortest lattice vectors to reach 32..64 atoms for NVT MD."""
    s = struct.copy()
    if len(s) >= min_atoms:
        return s

    scaling = [1, 1, 1]
    abc = list(s.lattice.abc)
    while len(s) * int(np.prod(scaling)) < min_atoms:
        # Pick axis with smallest current supercell length
        eff_lengths = [abc[i] * scaling[i] for i in range(3)]
        axis = int(np.argmin(eff_lengths))
        candidate = list(scaling)
        candidate[axis] += 1
        if len(s) * int(np.prod(candidate)) > max_atoms and int(np.prod(scaling)) > 1:
            break
        scaling = candidate
        if len(s) * int(np.prod(scaling)) >= max_atoms:
            break

    if scaling != [1, 1, 1]:
        s.make_supercell(scaling)
    return s


def _run_nvt_and_track_li(
    struct: Structure,
    model: Any,
    device: str,
    temp_k: int,
    steps: int = 700,
    timestep_fs: float = 2.0,
    loginterval: int = 5,
) -> np.ndarray:
    """Run CHGNet NVT MD and return unwrapped Li Cartesian positions (n_frames, n_li, 3)."""
    li_indices = [i for i, site in enumerate(struct) if site.species_string == "Li"]
    if not li_indices:
        return np.zeros((0, 0, 3), dtype=float)

    md = MolecularDynamics(
        atoms=struct.copy(),
        model=model,
        ensemble="nvt",
        temperature=temp_k,
        timestep=timestep_fs,
        loginterval=loginterval,
        use_device=device,
    )
    MaxwellBoltzmannDistribution(md.atoms, temperature_K=temp_k)

    unwrapped_frames: list[np.ndarray] = []
    state: dict[str, np.ndarray | None] = {"prev_frac": None, "unwrapped_frac": None}

    def _record_step() -> None:
        frac_all = md.atoms.get_scaled_positions(wrap=False)
        li_frac = np.asarray(frac_all[li_indices], dtype=float)
        if state["prev_frac"] is None:
            state["prev_frac"] = li_frac.copy()
            state["unwrapped_frac"] = li_frac.copy()
        else:
            df = li_frac - state["prev_frac"]
            df -= np.round(df)
            state["unwrapped_frac"] = state["unwrapped_frac"] + df
            state["prev_frac"] = li_frac.copy()
        cell = np.asarray(md.atoms.get_cell(), dtype=float)
        unwrapped_cart = state["unwrapped_frac"] @ cell
        unwrapped_frames.append(unwrapped_cart.copy())

    md.dyn.attach(_record_step, interval=loginterval)
    md.run(steps)

    if not unwrapped_frames:
        return np.zeros((0, len(li_indices), 3), dtype=float)
    return np.stack(unwrapped_frames, axis=0)


def run_md_diffusivity(
    chgnet_res: CHGNetResult,
    cache_dir: Path,
    device: str = "cuda",
    lfp_diffusivity_ref: float | None = 1e-10,
) -> MDKineticsResult:
    """Run 800 K and 1000 K CHGNet NVT MD on x~0.5 structure and extrapolate D(300 K)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    lfp_ref = float(lfp_diffusivity_ref) if (lfp_diffusivity_ref is not None and lfp_diffusivity_ref > 0) else 1e-10
    cache_file = cache_dir / f"{chgnet_res.candidate_id}_md.json"
    if cache_file.exists():
        cached = MDKineticsResult.from_dict(json.loads(cache_file.read_text(encoding="utf-8")))
        cached.relative_diffusivity_vs_lfp = round(cached.diffusivity_cm2_s_300k / lfp_ref, 4)
        return cached

    half_struct = Structure.from_dict(chgnet_res.relaxed_half_struct_dict)
    md_struct = _make_md_supercell(half_struct, min_atoms=32, max_atoms=64)
    n_li = sum(1 for s in md_struct if s.species_string == "Li")
    temps_k = [800, 1000]

    if n_li == 0:
        res = MDKineticsResult(
            candidate_id=chgnet_res.candidate_id,
            diffusivity_cm2_s_300k=DIFF_MIN_CM2_S,
            relative_diffusivity_vs_lfp=round(DIFF_MIN_CM2_S / max(lfp_ref, 1e-30), 4),
            md_temps_k=temps_k,
            msd_converged=False,
            notes="No Li atoms present in half-delithiated structure.",
        )
        cache_file.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
        return res

    model, _, resolved_device = _get_model_and_optimizer(device)
    timestep_fs = 2.0
    loginterval = 5
    steps = 700

    d_by_temp: dict[int, float] = {}
    for temp in temps_k:
        pos_hist = _run_nvt_and_track_li(
            md_struct,
            model=model,
            device=resolved_device,
            temp_k=temp,
            steps=steps,
            timestep_fs=timestep_fs,
            loginterval=loginterval,
        )
        d_by_temp[temp] = compute_msd_and_diffusivity(pos_hist, dt_fs=timestep_fs * loginterval)

    d_300, converged, extrap_note = extrapolate_arrhenius_300k(d_by_temp)
    rel_lfp = d_300 / max(lfp_ref, 1e-30)

    notes = (
        f"D(800K)={d_by_temp[800]:.2e}, D(1000K)={d_by_temp[1000]:.2e} cm^2/s "
        f"(supercell {len(md_struct)} atoms, {n_li} Li); {extrap_note}"
    )

    result = MDKineticsResult(
        candidate_id=chgnet_res.candidate_id,
        diffusivity_cm2_s_300k=float(d_300),
        relative_diffusivity_vs_lfp=round(float(rel_lfp), 4),
        md_temps_k=temps_k,
        msd_converged=converged,
        notes=notes,
    )
    cache_file.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result
