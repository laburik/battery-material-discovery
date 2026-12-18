# AGENTS.md — AI Agent Guide for Battery Cathode Research Toolkit

This workspace contains a multiscale Li-ion cathode discovery pipeline (`CHGNet` + `PyBaMM`) configured for **Google Colab (Linux + NVIDIA Tesla T4 GPU)** as well as standard Linux/local Python environments. Everything is **code-first (no GUI)** with machine-readable `--json` CLI outputs, a ready-to-run Colab notebook (`colab_cathode_lab.ipynb`), and a flexible Python API (`BatteryLab`).

## 1. Google Colab Setup & Mandatory Pre-Flight Check

On Google Colab (T4 GPU runtime), install only the extra dependencies so Colab's preinstalled CUDA-matched PyTorch stays intact:
```bash
pip install -q -r requirements-colab.txt
```
(Outside Colab on a fresh environment, use `pip install -r requirements.txt`.)

Before running any simulation, verify the environment:
```bash
python baterai_cli.py check --json
```
Check `"ok": true` and `"recommended_device"` (`"cuda"` on T4 GPU, or `"cpu"`). Use `--deep` to also verify CHGNet weights load and infer cleanly.

## 2. GPU Concurrency Rule (Important)

Google Colab provides a single **NVIDIA Tesla T4 (15 GB VRAM)** per runtime.
- **Run CHGNet GPU processes sequentially** (`baterai_cli.py run` or `baterai_cli.py custom` on `--device auto` or `--device cuda`) to avoid GPU OOM and contention.
- Unit tests (`pytest -q`) run on CPU/mocks and are safe anytime.

## 3. Discovering & Overriding ANY Parameter (Non-Rigid)

Never hardcode edits into `config.py` for one-off experiments. Instead:

1. **Inspect all customizable parameters and defaults**:
   ```bash
   python baterai_cli.py schema
   ```
2. **List preset use-case profiles (`profiles/*.yaml`)**:
   ```bash
   python baterai_cli.py profiles --json
   ```
3. **Override ANY parameter via repeatable `--set section.key=value`**:
   - Sections: `validation1.*`, `validation3.*`, `cell.*`, `element_cost_usd_per_kg.*` (alias `costs.*`), or top-level (`mode`, `device`, `top_k`, `skip_md`, `pybamm_aging_cycles`, `forbidden_elements`, `results_dir`).
   - Example (Si-Graphite 450 mAh/g anode + strict 5% volume expansion + custom Li cost):
     ```bash
     python baterai_cli.py run \
       --profile balanced_strict \
       --set cell.anode_specific_capacity_mah_g=450 \
       --set validation1.max_volume_change_pct=5.0 \
       --set costs.Li=70 \
       --results-dir results_si_anode \
       --save-profile profiles/si_anode_case.yaml \
       --json
     ```

## 4. Machine-Readable CLI Commands for AI Agents

- **Test a single custom cathode formula** (`olivine` = 4 M sites, `spinel` = 8 M sites, `layered` = 6 M sites; accepts integer counts OR fractional ratios):
  ```bash
  python baterai_cli.py custom --family layered --metals Ni=0.5,Mn=0.33,Al=0.17 --json
  ```
- **Calculate lab precursor weights (g)**:
  ```bash
  python baterai_cli.py recipe --formula "Li6Mn2Al(NiO4)3" --grams 50 --route coprecipitation --json
  ```
- **Run full, broad, or staged CPU/GPU screening** (to save T4 GPU quota):
  ```bash
  # 1. CPU: generate 100+ candidates, filter Validation 4, save raw JSON
  python baterai_cli.py run --stage screen-v4 --mode broad --candidates-file data/candidates_raw.json --json
  # 2. T4 GPU: run CHGNet relaxation only (resumable via data/chgnet_cache/)
  python baterai_cli.py run --stage chgnet-only --candidates-file data/candidates_raw.json --device cuda --json
  # 3. CPU: run PyBaMM + Pareto + plots from cache (0% GPU)
  python baterai_cli.py run --stage pybamm-only --candidates-file data/candidates_raw.json --device cpu --json
  ```

## 5. Python API (`src/research_api.py`)

For custom optimization loops (e.g., Bayesian optimization or LLM-guided material search):
```python
from src.research_api import BatteryLab

lab = (
    BatteryLab.from_profile("balanced_strict")
    .set_param("cell.anode_specific_capacity_mah_g", 450.0)
    .set_param("validation1.max_volume_change_pct", 5.5)
    .set_param("costs.Li", 75.0)
)
lab.require_healthy_env(quiet=True)
res = lab.test_custom("layered", {"Ni": 3, "Mn": 2, "Al": 1}, run_md=False, check_env=False)
data = res.to_dict()  # JSON-serializable dict
```

## 6. Key Files & Persistent Cache on Colab

- `colab_cathode_lab.ipynb`: Interactive Google Colab T4 notebook with Google Drive persistence.
- `requirements-colab.txt`: Colab-safe extra packages (preserves Colab's CUDA PyTorch).
- `data/chgnet_cache/`: Cached CHGNet 5-point relaxations (`<id>.json`), `reference_phases.json` (58 competing phases), `full_energies.json`, and MD diffusivity (`<id>_md.json`). Mount Google Drive in Colab so cache persists across sessions (~1–3 min re-screening).
- `results/` (or custom `--results-dir`):
  - `calibration_report.md` — Benchmark validation (`LFP`, `LMO`, `NMC111`).
  - `candidates_summary.csv` — All candidates & Validation 1–4 metrics.
  - `pareto_top_candidates.csv` — Non-dominated 3-objective Pareto front.
  - `top5_kinetics_validation.csv` — MD diffusivity + 0.5C/1C/2C & 25°C/45°C validation.
  - `pareto_plot.png`, `top_curves.png` — Plots.
