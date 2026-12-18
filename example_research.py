"""Contoh skrip riset baterai berbasis coding (tanpa GUI, fleksibel sesuai kasus).

Jalankan di Google Colab atau terminal:
    python example_research.py
"""

from src.research_api import BatteryLab


def main() -> None:
    # 1. Pilih profil kasus penggunaan (atau buat sendiri)
    lab = BatteryLab.from_profile("balanced_strict")

    # 2. Kustomisasi parameter bebas sesuai skenario riset Anda (tidak kaku)
    lab.set_validation1(max_volume_change_pct=6.0, max_voltage_v=4.35)
    lab.set_cell_params(np_ratio=1.10, aging_cycles=100)
    lab.set_element_costs(Li=85.0, Ni=16.0)

    # 3. Wajib cek seluruh environment sebelum simulasi jalan
    lab.require_healthy_env(deep=False)

    # 4. Uji 1 formula kustom (contoh: NMA bebas Co -> 50% Ni, 33% Mn, 17% Al)
    res = lab.test_custom(
        family="layered",
        metals={"Ni": 0.50, "Mn": 0.33, "Al": 0.17},
        candidate_id="Layered_Ni50Mn33Al17",  # memakai cache jika sudah pernah dihitung
        run_md=False,
        check_env=False,  # sudah dicek di langkah 3
    )
    print(res.format_summary())

    # 5. Hitung resep bahan prekursor lab untuk target 50 gram serbuk katoda
    recipe = lab.precursor_recipe(res.spec.formula, target_grams=50.0, li_excess_pct=5.0, route="coprecipitation")
    print("\nResep Prekursor (50 g serbuk aktif, rute kopresipitasi):")
    for row in recipe:
        print(f"  - {row['precursor']:<20s}: {row['grams']:>8.3f} g  ({row['note']})")


if __name__ == "__main__":
    main()
