"""PyBaMM SPMe electrochemical and cycle-aging cell simulation runner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pybamm
from scipy.interpolate import PchipInterpolator

import config
from src.schemas import CHGNetResult, CandidateSpec, PyBaMMResult

FARADAY_C_PER_MOL = 96485.332
MAX_POINTS_STORED = 100
DEFAULT_AGING_CYCLES = int(getattr(config, "PYBAMM_AGING_CYCLES", 150))
MAX_CYCLES_CAP = 8000.0
BASE_OMEGA_M3_PER_MOL = 1.25e-5


def _make_pybamm_solver() -> Any:
    """Instantiate IDAKLUSolver with cross-version compatibility across PyBaMM releases."""
    try:
        return pybamm.IDAKLUSolver(options={"silence_sundials_errors": True})
    except Exception:  # noqa: BLE001
        return pybamm.IDAKLUSolver()


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Integrate y(x) with trapezoidal rule across NumPy 1.x (trapz) and NumPy 2.x (trapezoid)."""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


def _prepare_cathode_ocp(
    x_grid: list[float],
    ocp_v: list[float],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Sanitize CHGNet OCP curve into ascending sto [0->1], monotonic non-increasing V, with smooth tails."""
    x_arr = np.asarray(x_grid, dtype=float)
    v_arr = np.asarray(ocp_v, dtype=float)
    finite_mask = np.isfinite(x_arr) & np.isfinite(v_arr)
    x_arr = x_arr[finite_mask]
    v_arr = v_arr[finite_mask]

    if len(x_arr) < 2:
        sto_grid = np.linspace(0.0, 1.0, 61)
        ocp_grid = 3.50 - 0.15 * (sto_grid - 0.5)
        ocp_grid = ocp_grid + 0.35 * np.exp(-sto_grid / 0.018) - 0.40 * np.exp(-(1.0 - sto_grid) / 0.018)
        return sto_grid, np.clip(ocp_grid, 1.8, 4.85), 2.5, 4.0

    # Sort ascending by stoichiometry and deduplicate identical sto points
    order = np.argsort(x_arr)
    x_sorted = np.clip(x_arr[order], 0.0, 1.0)
    v_sorted = v_arr[order]
    uniq_x, uniq_inv = np.unique(x_sorted, return_inverse=True)
    uniq_v = np.zeros_like(uniq_x)
    for idx in range(len(uniq_x)):
        uniq_v[idx] = float(np.mean(v_sorted[uniq_inv == idx]))

    if len(uniq_x) < 2:
        uniq_x = np.array([0.0, 1.0])
        uniq_v = np.array([float(uniq_v[0]) + 0.15, float(uniq_v[0]) - 0.15])

    # Ensure endpoints span [0.0, 1.0] smoothly
    if uniq_x[0] > 0.0:
        uniq_x = np.insert(uniq_x, 0, 0.0)
        uniq_v = np.insert(uniq_v, 0, uniq_v[0])
    if uniq_x[-1] < 1.0:
        uniq_x = np.append(uniq_x, 1.0)
        uniq_v = np.append(uniq_v, uniq_v[-1])

    # PyBaMM positive electrode stoichiometry: 0 = delithiated (high V), 1 = lithiated (low V)
    if uniq_v[0] < uniq_v[-1]:
        uniq_v = uniq_v[::-1]

    uniq_v = np.clip(uniq_v, 1.8, 4.85)
    uniq_v = np.minimum.accumulate(uniq_v)

    v_raw_max = float(np.max(uniq_v))
    v_raw_min = float(np.min(uniq_v))
    v_high = min(4.65, v_raw_max + 0.15)
    v_low = max(2.0, v_raw_min - 0.35)
    if v_high <= v_low + 0.2:
        v_high = min(4.65, v_low + 0.8)

    sto_grid = np.linspace(0.0, 1.0, 61)
    interpolator = PchipInterpolator(uniq_x, uniq_v)
    ocp_grid = interpolator(sto_grid)

    # Gentle Nernstian-like boundary tails so sto stays strictly inside (0, 1) during CV holds
    ocp_grid = (
        ocp_grid
        + 0.35 * np.exp(-sto_grid / 0.018)
        - 0.40 * np.exp(-(1.0 - sto_grid) / 0.018)
    )
    ocp_grid = np.clip(ocp_grid, 1.8, 4.85)

    # Enforce strict monotonic decrease by tiny epsilon for smooth cubic interpolation
    for i in range(1, len(ocp_grid)):
        if ocp_grid[i] >= ocp_grid[i - 1]:
            ocp_grid[i] = ocp_grid[i - 1] - 1e-4

    return sto_grid, ocp_grid, v_low, v_high


def _make_ocp_callable(sto_grid: np.ndarray, ocp_grid: np.ndarray):
    """Return a 1-argument PyBaMM parameter callable for Positive electrode OCP [V]."""
    sg = sto_grid.copy()
    og = ocp_grid.copy()

    def _cathode_ocp(sto):
        return pybamm.Interpolant(sg, og, sto, name="cathode_ocp")

    return _cathode_ocp


def _compute_cell_mass_and_cost(
    spec: CandidateSpec,
    density_kg_m3: float,
    thickness_p_m: float,
    eps_p: float,
    area_m2: float,
    q_n_ah: float,
    energy_wh: float,
) -> tuple[float, float]:
    """Compute cell-level specific energy (Wh/kg) and BoM cost ($/kWh) from CELL_CONFIG."""
    cc = config.CELL_CONFIG

    m_anode_active_kg = q_n_ah / cc["anode_specific_capacity_mah_g"]
    m_anode_coat_kg = m_anode_active_kg / cc["anode_active_mass_fraction"]

    m_cathode_active_kg = thickness_p_m * eps_p * density_kg_m3 * area_m2
    m_cathode_coat_kg = m_cathode_active_kg / cc["cathode_active_mass_fraction"]

    m_inactive_kg = (
        cc["separator_areal_mass_kg_m2"]
        + cc["al_foil_areal_mass_kg_m2"]
        + cc["cu_foil_areal_mass_kg_m2"]
    ) * area_m2

    m_dry_kg = m_anode_coat_kg + m_cathode_coat_kg + m_inactive_kg
    elyte_frac = cc["electrolyte_mass_fraction_of_jellyroll"]
    m_elyte_kg = m_dry_kg * elyte_frac / (1.0 - elyte_frac)
    m_wet_kg = m_dry_kg + m_elyte_kg
    m_cell_kg = m_wet_kg / (1.0 - cc["casing_overhead_fraction"])

    cell_wh_kg = energy_wh / m_cell_kg if m_cell_kg > 0.0 else 0.0

    energy_kwh = energy_wh / 1000.0
    if energy_kwh <= 0.0:
        return 0.0, 0.0

    cathode_cost = m_cathode_active_kg * (
        max(0.0, float(spec.raw_cost_usd_per_kg)) + cc["cathode_synthesis_premium_usd_kg"]
    )
    anode_cost = m_anode_active_kg * cc["anode_graphite_cost_usd_kg"]
    elyte_cost = m_elyte_kg * cc["electrolyte_cost_usd_kg"]
    overhead_cost = energy_kwh * (
        cc["separator_foil_overhead_usd_kwh"] + cc["manufacturing_overhead_usd_kwh"]
    )
    cell_usd_kwh = (cathode_cost + anode_cost + elyte_cost + overhead_cost) / energy_kwh

    return float(cell_wh_kg), float(cell_usd_kwh)


def _downsample_curve(values: np.ndarray, max_points: int = MAX_POINTS_STORED) -> list[float]:
    """Downsample a 1D curve evenly while preserving endpoints."""
    if len(values) <= max_points:
        return [float(v) for v in values]
    indices = np.linspace(0, len(values) - 1, max_points, dtype=int)
    return [float(values[i]) for i in indices]


def _extrapolate_cycles_to_80_soh(soh_values: list[float]) -> float:
    """Estimate cycle count to 80% SOH from simulated per-cycle SOH trajectory."""
    if not soh_values:
        return 0.0

    soh = np.asarray(soh_values, dtype=float)
    for idx in range(len(soh)):
        if soh[idx] <= 0.80:
            if idx == 0:
                return 1.0
            prev_soh = soh[idx - 1]
            curr_soh = soh[idx]
            if prev_soh > curr_soh:
                frac = (prev_soh - 0.80) / (prev_soh - curr_soh)
                return float(max(1.0, (idx - 1) + frac))
            return float(max(1.0, idx))

    # Fit linear fade trend on stabilized tail cycles (last 50% for long runs, or 5..N)
    if len(soh) >= 30:
        start_idx = max(5, len(soh) // 2)
    else:
        start_idx = min(5, max(1, len(soh) // 3))
    x_tail = np.arange(start_idx, len(soh), dtype=float)
    y_tail = soh[start_idx:]

    if len(x_tail) >= 3:
        slope, intercept = np.polyfit(x_tail, y_tail, 1)
    else:
        slope = (soh[-1] - soh[0]) / max(1, len(soh) - 1)
        intercept = soh[0]

    if slope >= -1e-6:
        overall_slope = (soh[-1] - soh[0]) / max(1, len(soh) - 1)
        if overall_slope >= -1e-7:
            return MAX_CYCLES_CAP
        c80 = (0.80 - soh[0]) / overall_slope
        return float(np.clip(c80, float(len(soh)), MAX_CYCLES_CAP))

    c80 = (0.80 - intercept) / slope
    return float(np.clip(c80, float(len(soh)), MAX_CYCLES_CAP))


def run_pybamm_cell(
    spec: CandidateSpec,
    chgnet_res: CHGNetResult,
    diffusivity_override: float | None = None,
    c_rate: float = 1.0,
    ambient_temp_c: float = 25.0,
    run_aging: bool = True,
    aging_cycles: int | None = None,
) -> PyBaMMResult:
    """Run PyBaMM SPMe simulation for a cathode candidate and return cell-level performance & aging."""
    sto_grid, ocp_grid, v_low, v_high = _prepare_cathode_ocp(chgnet_res.x_grid, chgnet_res.ocp_v)

    base_params = pybamm.ParameterValues("OKane2022")

    # Compute volumetric max Li concentration [mol/m^3] from gravimetric mAh/g and density g/cm^3
    cap_mah_g = max(10.0, float(chgnet_res.theoretical_capacity_mah_g))
    density_g_cm3 = max(1.0, float(chgnet_res.density_g_cm3))
    c_p_max = float(np.clip((cap_mah_g * 3.6) * (density_g_cm3 * 1e6) / FARADAY_C_PER_MOL, 15000.0, 90000.0))

    # Electrode balancing to target N/P ratio ~ 1.10
    l_n = float(base_params["Negative electrode thickness [m]"])
    eps_n = float(base_params["Negative electrode active material volume fraction"])
    c_n_max = float(base_params["Maximum concentration in negative electrode [mol.m-3]"])
    q_n_areal = l_n * eps_n * c_n_max * FARADAY_C_PER_MOL

    target_np = config.CELL_CONFIG["np_ratio"]
    target_q_p_areal = q_n_areal / target_np
    eps_p = float(base_params["Positive electrode active material volume fraction"])
    l_p = float(np.clip(target_q_p_areal / (eps_p * c_p_max * FARADAY_C_PER_MOL), 3e-5, 1.8e-4))
    actual_q_p_areal = l_p * eps_p * c_p_max * FARADAY_C_PER_MOL
    actual_np = float(q_n_areal / actual_q_p_areal)

    area_m2 = float(base_params["Electrode height [m]"]) * float(base_params["Electrode width [m]"])
    q_n_ah = q_n_areal * area_m2 / 3600.0
    nominal_cap_ah = float((actual_q_p_areal * area_m2 / 3600.0) * 0.85)

    # Partial molar volume scaled by CHGNet fractional volume change
    omega_p = BASE_OMEGA_M3_PER_MOL * max(0.2, float(chgnet_res.volume_change_pct) / 5.0)
    temp_k = 273.15 + float(ambient_temp_c)

    base_params["Positive electrode OCP [V]"] = _make_ocp_callable(sto_grid, ocp_grid)
    base_params["Maximum concentration in positive electrode [mol.m-3]"] = c_p_max
    base_params["Positive electrode thickness [m]"] = l_p
    base_params["Positive electrode density [kg.m-3]"] = density_g_cm3 * 1000.0
    base_params["Positive electrode partial molar volume [m3.mol-1]"] = omega_p
    base_params["Nominal cell capacity [A.h]"] = nominal_cap_ah
    base_params["Current function [A]"] = nominal_cap_ah
    base_params["Lower voltage cut-off [V]"] = v_low
    base_params["Upper voltage cut-off [V]"] = v_high
    base_params["Ambient temperature [K]"] = temp_k
    base_params["Initial temperature [K]"] = temp_k

    if diffusivity_override is not None and np.isfinite(diffusivity_override) and diffusivity_override > 0.0:
        d_m2_s = float(np.clip(float(diffusivity_override) * 1e-4, 1e-16, 1e-11))
        base_params["Positive particle diffusivity [m2.s-1]"] = d_m2_s

    precharge_cycle = (
        f"Charge at 0.5C until {v_high:.3f} V",
        f"Hold at {v_high:.3f} V until C/20",
    )
    n_aging = int(aging_cycles) if aging_cycles is not None else int(getattr(config, "PYBAMM_AGING_CYCLES", DEFAULT_AGING_CYCLES))
    if run_aging:
        aging_cycle = (
            f"Discharge at {c_rate:g}C until {v_low:.3f} V",
            f"Charge at 1C until {v_high:.3f} V",
            f"Hold at {v_high:.3f} V until C/20",
        )
        protocol: list[Any] = [precharge_cycle] + [aging_cycle] * n_aging
    else:
        protocol = [precharge_cycle, (f"Discharge at {c_rate:g}C until {v_low:.3f} V",)]

    experiment = pybamm.Experiment(protocol)
    model = pybamm.lithium_ion.SPMe(options=config.PYBAMM_DEGRADATION_OPTIONS)

    # Consistent Li-inventory initial stoichiometry candidates to guard against t=0 IDA sensitivity
    total_li_norm = min(1.04, 0.05 + 0.90 * actual_np)
    init_sto_candidates = [(0.08, 0.88), (0.15, 0.80), (0.22, 0.74), (0.85, 0.18)]

    sol = None
    last_error = ""
    for sto_p_init, _ in init_sto_candidates:
        sto_n_init = float(np.clip((total_li_norm - sto_p_init) / actual_np, 0.02, 0.92))
        params = base_params.copy()
        params["Initial concentration in positive electrode [mol.m-3]"] = sto_p_init * c_p_max
        params["Initial concentration in negative electrode [mol.m-3]"] = sto_n_init * c_n_max
        solver = _make_pybamm_solver()
        try:
            sim = pybamm.Simulation(
                model,
                parameter_values=params,
                experiment=experiment,
                solver=solver,
            )
            sol = sim.solve()
            if sol is not None and len(sol.cycles) >= 2:
                break
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            sol = None

    if sol is None or len(sol.cycles) < 2:
        return PyBaMMResult(
            candidate_id=spec.candidate_id,
            cell_energy_wh_kg=0.0,
            cell_cost_usd_kwh=0.0,
            cycles_to_80_soh=0.0,
            discharge_v_1c=[],
            discharge_q_1c=[],
            soh_cycles=[],
            soh_values=[],
            np_ratio=actual_np,
            converged=False,
            notes=f"PyBaMM solver failed to converge ({last_error[:180]})",
        )

    # Cycle 0 is precharge; Cycles 1..N begin with the target discharge step
    first_dis_step = sol.cycles[1].steps[0]
    v_entries = np.asarray(first_dis_step["Voltage [V]"].entries, dtype=float)
    i_entries = np.asarray(first_dis_step["Current [A]"].entries, dtype=float)
    t_entries = np.asarray(first_dis_step["Time [s]"].entries, dtype=float)
    q_entries = np.asarray(first_dis_step["Discharge capacity [A.h]"].entries, dtype=float)

    q_rel = q_entries - q_entries[0]
    q_dis_0 = float(q_rel[-1]) if len(q_rel) > 0 else 0.0
    energy_wh = float(_trapezoid(v_entries * i_entries, t_entries) / 3600.0) if len(t_entries) > 1 else 0.0

    if q_dis_0 <= 1e-4 or energy_wh <= 1e-4 or not np.isfinite(energy_wh):
        return PyBaMMResult(
            candidate_id=spec.candidate_id,
            cell_energy_wh_kg=0.0,
            cell_cost_usd_kwh=0.0,
            cycles_to_80_soh=0.0,
            discharge_v_1c=[],
            discharge_q_1c=[],
            soh_cycles=[],
            soh_values=[],
            np_ratio=actual_np,
            converged=False,
            notes=f"Invalid discharge output (Q={q_dis_0:.4f} Ah, E={energy_wh:.4f} Wh)",
        )

    cell_wh_kg, cell_usd_kwh = _compute_cell_mass_and_cost(
        spec=spec,
        density_kg_m3=density_g_cm3 * 1000.0,
        thickness_p_m=l_p,
        eps_p=eps_p,
        area_m2=area_m2,
        q_n_ah=q_n_ah,
        energy_wh=energy_wh,
    )

    soh_cycles: list[int] = []
    soh_values: list[float] = []
    cycles_to_80 = 0.0

    if run_aging:
        q_per_cycle: list[float] = []
        for cyc in sol.cycles[1:]:
            if not cyc.steps:
                continue
            step_q = np.asarray(cyc.steps[0]["Discharge capacity [A.h]"].entries, dtype=float)
            if len(step_q) < 2:
                continue
            delta_q = float(step_q[-1] - step_q[0])
            if delta_q > 0.0:
                q_per_cycle.append(delta_q)

        if len(q_per_cycle) >= 2:
            q_ref = q_per_cycle[0]
            soh_cycles = list(range(len(q_per_cycle)))
            soh_values = [float(q / q_ref) for q in q_per_cycle]
            cycles_to_80 = _extrapolate_cycles_to_80_soh(soh_values)
        else:
            soh_cycles = [0]
            soh_values = [1.0]
            cycles_to_80 = 0.0

    note_parts = [
        f"L_p={l_p * 1e6:.1f}um",
        f"c_p_max={c_p_max:.0f}mol/m3",
        f"Q_dis0={q_dis_0:.2f}Ah (nom={nominal_cap_ah:.2f}Ah)",
        f"V=[{v_low:.2f},{v_high:.2f}]V",
        f"T={ambient_temp_c:.1f}C",
    ]
    if run_aging:
        note_parts.append(f"sim_cycles={len(soh_values)}")

    return PyBaMMResult(
        candidate_id=spec.candidate_id,
        cell_energy_wh_kg=cell_wh_kg,
        cell_cost_usd_kwh=cell_usd_kwh,
        cycles_to_80_soh=cycles_to_80,
        discharge_v_1c=_downsample_curve(v_entries),
        discharge_q_1c=_downsample_curve(q_rel),
        soh_cycles=soh_cycles,
        soh_values=soh_values,
        np_ratio=actual_np,
        converged=True,
        notes="; ".join(note_parts),
    )
