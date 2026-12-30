"""Полный расчёт задачи 2. Запуск из каталога исследования: python run.py"""

import argparse
import csv
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from model import calculate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
HEIGHTS = [*range(500, 701, 10), 1336]
SIDE = 108.0
REF = 1260 * np.tan(np.deg2rad(4.5))


def job(arg):
    code, h, side, mode, fine = arg
    out, series, dist, state = calculate(h, side, mode, fine)
    if not fine and h == 630 and code in ("A", "flat"):
        np.savetxt(
            OUT / (code + "_orbit.csv"),
            dist,
            delimiter=",",
            fmt="%.9f",
            header="t_s,min_distance_km",
            comments="",
        )
        np.savetxt(
            OUT / (code + "_pass.csv"),
            series,
            delimiter=",",
            fmt="%.9f",
            header="t_s,eps,alpha_min_deg,diameter_deg,elevation_min_deg,d_min_km",
            comments="",
        )
    if not fine and (code, h) in [("A", 630), ("B", 700)]:
        np.savetxt(
            OUT / (code + str(h) + "_states.csv"),
            state,
            delimiter=",",
            fmt="%.15g",
            header="x_km,y_km,z_km,vx_kms,vy_kms,vz_kms",
            comments="",
        )
    return dict(case=code, **out)


def write(name, rows):
    with open(OUT / name, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: ("" if not np.isfinite(v) else f"{v:.9f}") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, help="число параллельных расчётов")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = [
        (code, h, SIDE if code == "A" else SIDE * h / 630, "equal", False)
        for code in ("A", "B")
        for h in HEIGHTS
    ]
    jobs += [
        ("flat", 630, SIDE, "flat", False),
        ("ref", 630, REF, "ref", False),
        ("ref21", 630, REF, "ref21", False),
    ]
    refined = [
        (*a[:-1], True)
        for a in jobs
        if (a[0], a[1]) in [("A", 570), ("A", 630), ("B", 700), ("B", 1336), ("ref", 630)]
    ]
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        records = list(executor.map(job, jobs + refined))
    rows, checks = records[: len(jobs)], records[len(jobs) :]
    write("summary.csv", rows)
    write("refined.csv", checks)
    for code in ("A", "B"):
        best = max(
            (x for x in rows if x["case"] == code and x["h_km"] <= 700), key=lambda x: x["T_main_s"]
        )
        print(
            f"{code}: h = {best['h_km']} км, T = {best['T_main_s']:.3f} с, "
            f"d = {best['d_orbit_km']:.4f} км"
        )
    for x in checks:
        y = next(r for r in rows if (r["case"], r["h_km"]) == (x["case"], x["h_km"]))
        assert abs(x["T_main_s"] - y["T_main_s"]) < 0.001
        assert abs(x["T_method_s"] - y["T_method_s"]) < 0.001
        assert abs(x["d_orbit_km"] - y["d_orbit_km"]) < 1e-4
    if not args.no_plots:
        from plots import draw

        draw(OUT)


if __name__ == "__main__":
    main()
