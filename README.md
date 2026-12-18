# Battery Cathode Research Toolkit (CHGNet + PyBaMM)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)
![CHGNet](https://img.shields.io/badge/MLIP-CHGNet-0EA5E9)
![PyBaMM](https://img.shields.io/badge/Electrochemistry-PyBaMM-10B981)
![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/laburik/battery-material-discovery/blob/main/colab_cathode_lab.ipynb)

Toolkit riset katoda baterai Li-ion berbasis kode (**CLI**, **Python API**, dan **Google Colab Notebook**, tanpa GUI). Dirancang ringan (< 1 MB termasuk cache), fleksibel dengan konfigurasi profil YAML, serta dilengkapi pengecekan environment otomatis sebelum eksekusi.

### Fitur Utama
- **Siap untuk Google Colab (T4 GPU)** — tersedia notebook siap pakai dan mode eksekusi bertahap untuk menghemat kuota GPU.
- **Konfigurasi Fleksibel** — gunakan profil preset YAML atau override parameter langsung lewat CLI/Python.
- **Re-screening Cepat** — dilengkapi cache CHGNet bawaan (`data/chgnet_cache/`, ±0,5 MB) berisi 40+ struktur relaksasi dan 58 fase referensi sehingga screening ulang hanya butuh **~1–3 menit** di T4 GPU.
- **Validasi Environment Otomatis** — memverifikasi GPU, CHGNet, PyBaMM `IDAKLUSolver`, dan cache sebelum pipeline berjalan.

### Daftar Isi
1. [Mulai Cepat di Google Colab (T4 GPU)](#1-mulai-cepat-di-google-colab-t4-gpu)
2. [Profil Preset](#2-profil-preset)
3. [Mode Hemat Kuota GPU T4 (Bertahap)](#3-mode-hemat-kuota-gpu-t4-bertahap)
4. [Perintah CLI Lainnya](#4-perintah-cli-lainnya)
5. [Contoh Python API (`BatteryLab`)](#5-contoh-python-api-batterylab)
6. [Struktur Repositori](#6-struktur-repositori)

---

## 1. Mulai Cepat di Google Colab (T4 GPU)

### Opsi A — Buka Langsung dari GitHub di Colab (Direkomendasikan)
Cara tercepat adalah memakai notebook siap pakai **[`colab_cathode_lab.ipynb`](colab_cathode_lab.ipynb)**:

1. Buka [Google Colab](https://colab.research.google.com/).
2. Pilih **File → Open notebook → GitHub**, masukkan URL repositori ini, lalu buka `colab_cathode_lab.ipynb` *(atau upload folder proyek ke Google Drive, misal `MyDrive/baterai`)*.
3. Aktifkan GPU: **Runtime → Change runtime type → T4 GPU**.
4. Jalankan cell secara berurutan.

### Opsi B — Clone & Jalankan Manual di Cell Colab

```bash
# 1. Clone repositori dari GitHub
git clone https://github.com/laburik/battery-material-discovery.git
cd battery-material-discovery

# 2. Install paket tambahan tanpa menimpa PyTorch CUDA bawaan Colab
pip install -q -r requirements-colab.txt

# 3. Verifikasi GPU T4, CHGNet, PyBaMM IDAKLUSolver, dan cache
python baterai_cli.py check --deep

# 4. (Opsional) Jalankan unit test
pytest -q
```

<details>
<summary><strong>Instalasi Lokal (Non-Colab)</strong></summary>

Untuk menjalankan secara lokal (CPU atau GPU lokal), gunakan `requirements.txt` di dalam virtual environment:

```bash
python -m venv .venv
# Aktifkan virtual environment lalu install dependensi
pip install -r requirements.txt

# Verifikasi environment
python baterai_cli.py check --deep
```

</details>

> [!NOTE]
> **Cache CHGNet Bawaan:** Folder [`data/chgnet_cache/`](data/chgnet_cache) (±0,5 MB) sudah menyimpan 40+ struktur relaksasi CHGNet dan 58 fase referensi, sehingga re-screening dengan parameter baru di Colab T4 hanya membutuhkan **~1–3 menit**.

---

## 2. Profil Preset

Semua profil tersimpan di folder [`profiles/`](profiles) dan dapat dikustomisasi sesuai kebutuhan riset:

| Profil | Fokus Utama | Kriteria Kunci |
| :--- | :--- | :--- |
| `balanced_strict` | Keseimbangan performa & keamanan | Bebas Co, `E_hull ≤ 30/50 meV/atom`, `ΔV/V ≤ 6%`, `V̄ ≤ 4.35 V`, 150 siklus |
| `ev_high_energy` | Prioritas energi tinggi (Wh/kg) | `ΔV/V ≤ 8.5%`, `V̄ ≤ 4.45 V` |
| `ess_long_cycle` | Biaya rendah & umur siklus panjang | Bebas Co **dan** bebas Ni, `ΔV/V ≤ 5%`, 200 siklus |
| `fast_charge` | Pengisian cepat (rate capability) | Syarat retensi `2C/1C ≥ 80%` |

Melihat daftar profil dan skema parameter yang tersedia:

```bash
python baterai_cli.py profiles
python baterai_cli.py schema
```

---

## 3. Mode Hemat Kuota GPU T4 (Bertahap)

> [!TIP]
> Agar kuota GPU Colab tidak habis oleh proses non-GPU, jalankan pipeline secara bertahap (**CPU → GPU → CPU**).

```mermaid
flowchart LR
    S1["Tahap 1 (CPU): screen-v4"] --> S2["Tahap 2 (T4 GPU): chgnet-only"]
    S2 --> S3["Tahap 3 (CPU): pybamm-only"]
    S2 -. Opsional .-> S4["MD (T4 GPU): md-only"]
    S4 -. Ulang Tahap 3 .-> S3
```

| Tahap | Runtime Colab | Stage CLI | Proses yang Dijalankan |
| :---: | :---: | :--- | :--- |
| **1** | CPU (Gratis) | `screen-v4` | Generate kandidat & filter Validation 4 → simpan ke JSON |
| **2** | **T4 GPU** | `chgnet-only` | Jalankan CHGNet saja → otomatis tersimpan ke `data/chgnet_cache/` |
| **3** | CPU (Gratis) | `pybamm-only` | Simulasi PyBaMM, analisis Pareto, & plotting *(0% GPU)* |
| **Opsional** | **T4 GPU** | `md-only` | Hitung MD diffusivity untuk LFP + top-5 Pareto, lalu ulang Tahap 3 di CPU |

### Tahap 1 — Screening Awal *(Runtime CPU)*
Generate ratusan kandidat dan simpan hasil mentahnya:

```bash
python baterai_cli.py run --stage screen-v4 --mode broad --profile balanced_strict --candidates-file data/candidates_raw.json
```

*(Opsional)* Batasi biaya bahan mentah `≤ $15/kg` atau ambil 120 kandidat teratas saja:

```bash
python baterai_cli.py run --stage screen-v4 --mode broad --max-raw-cost 15 --max-candidates 120 --candidates-file data/candidates_raw.json
```

### Tahap 2 — Relaksasi CHGNet *(Pindah ke T4 GPU)*

```bash
python baterai_cli.py run --stage chgnet-only --candidates-file data/candidates_raw.json --device cuda
```

### Tahap 3 — PyBaMM, Pareto & Plot *(Kembali ke Runtime CPU)*

```bash
python baterai_cli.py run --stage pybamm-only --candidates-file data/candidates_raw.json --device cpu
```

### Tahap Opsional — MD Diffusivity *(T4 GPU)*
Jalankan hanya MD diffusivity untuk LFP + top-5 Pareto, lalu ulangi Tahap 3 di CPU:

```bash
python baterai_cli.py run --stage md-only --candidates-file data/candidates_raw.json --device cuda
```

---

## 4. Perintah CLI Lainnya

### Screening Langsung Sekali Jalan
Menjalankan seluruh tahap dalam satu perintah:

```bash
# Menggunakan profil default balanced_strict
python baterai_cli.py run --profile balanced_strict --mode full

# Profil ESS dengan batas perubahan volume & siklus kustom
python baterai_cli.py run --profile ess_long_cycle --max-dv 4.5 --aging-cycles 200 --results-dir results_ess
```

### Override Parameter Spesifik (`--set`)
Ubah parameter konfigurasi mana pun dengan format `section.key=value`:

```bash
python baterai_cli.py run --profile balanced_strict \
  --set cell.anode_specific_capacity_mah_g=450 \
  --set costs.Li=70
```

### Uji 1 Formula Katoda Kustom (CHGNet + PyBaMM)

```bash
# Struktur layered
python baterai_cli.py custom --family layered --metals Ni=3,Mn=2,Al=1

# Struktur olivine dengan substitusi P/Si + simulasi MD
python baterai_cli.py custom --family olivine --metals Fe=2,Mn=1,Al=1 --p-sub P=3,Si=1 --with-md
```

### Hitung Resep Prekursor Sintesis Lab
Menghitung takaran gram bahan prekursor untuk skala laboratorium:

```bash
python baterai_cli.py recipe --formula "Li6Mn2Al(NiO4)3" --grams 50 --route coprecipitation
```

---

## 5. Contoh Python API (`BatteryLab`)

Untuk integrasi ke skrip atau eksperimen notebook, gunakan kelas `BatteryLab` (lihat contoh lengkap di **[`example_research.py`](example_research.py)**):

```python
from src.research_api import BatteryLab

lab = (
    BatteryLab.from_profile("balanced_strict")
    .set_validation1(max_volume_change_pct=5.5, max_voltage_v=4.30)
    .set_cell_params(np_ratio=1.12, aging_cycles=150)
    .set_element_costs(Li=80.0, Ni=15.0)
)

# Pastikan environment & dependensi siap sebelum dijalankan
lab.require_healthy_env()

# Uji formula katoda kustom
res = lab.test_custom("layered", {"Ni": 0.50, "Mn": 0.33, "Al": 0.17})
print(res.format_summary())
```

---

## 6. Struktur Repositori

```text
.
├── colab_cathode_lab.ipynb   # Notebook siap pakai untuk Google Colab (T4 GPU)
├── baterai_cli.py            # Antarmuka CLI utama
├── run_pipeline.py           # Entrypoint pipeline screening
├── config.py                 # Konfigurasi & loader profil YAML
├── example_research.py       # Contoh penggunaan Python API (BatteryLab)
├── profiles/                 # Profil konfigurasi preset (.yaml)
├── data/chgnet_cache/        # Cache struktur CHGNet & fase referensi
├── src/                      # Kode inti pipeline & Research API
├── tests/                    # Unit test (pytest)
├── requirements-colab.txt    # Dependensi khusus Google Colab (T4 GPU)
└── requirements.txt          # Dependensi instalasi lokal (cross-platform)
```
