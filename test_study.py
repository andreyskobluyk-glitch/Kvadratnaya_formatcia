"""Проверки геометрии, динамики, интервалов и сохранённых результатов."""

import csv
from pathlib import Path
import sys
import unittest
import numpy as np
from numpy.testing import assert_allclose
import model as m

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent


class CheckStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = m.match_axes(m.fit(630, 108, True), 630)
        cls.prop = staticmethod(m.integrate(cls.s, 2 * np.pi / m.frequency(630)))
        with open(HERE / "results" / "summary.csv", encoding="utf-8-sig") as f:
            cls.rows = {(r["case"], int(r["h_km"])): r for r in csv.DictReader(f)}

    def test_elements_and_grid(self):
        r, v = self.s[:, :3], self.s[:, 3:]
        a = 1 / (2 / np.linalg.norm(r, axis=1) - np.sum(v * v, axis=1) / m.MU)
        assert_allclose(a, 7001, rtol=0, atol=2e-10)
        values, g, _ = m.project(0, r)
        assert_allclose(g, m.G, rtol=0, atol=1.0e-12)
        self.assertAlmostEqual(values[2], np.rad2deg(2 * np.arctan(54 * np.sqrt(2) / 630)), 10)
        self.assertAlmostEqual(values[4], 12.0, 10)
        self.assertEqual(len(m.PAIRS), 4950)
        self.assertLess(values[0], 1.0e-12)

    def test_all_angles(self):
        pos = self.prop(17.0)[:, :3]
        d = pos - m.observer(17.0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        angles = np.rad2deg(np.arccos((d @ d.T)[np.triu_indices(100, 1)]))
        assert_allclose([angles.min(), angles.max()], m.project(17, pos)[0][1:3], atol=1.0e-10)

    def test_energy(self):
        y = self.prop(np.linspace(0, 2 * np.pi / m.frequency(630), 300))
        r = np.linalg.norm(y[:, :, :3], axis=2)
        e = np.sum(y[:, :, 3:] ** 2, axis=2) / 2 - m.MU / r * (
            1 - 0.5 * m.J2 * (m.R / r) ** 2 * (3 * (y[:, :, 2] / r) ** 2 - 1)
        )
        self.assertLess(abs(e - e[0]).max(), 1.0e-9)

    def test_disconnected(self):
        t = np.arange(-3, 4, dtype=float)
        f = lambda x: (x * x - 1) * (4 - x * x)
        windows = m.intervals(t, f, f(t))
        assert_allclose(windows, [[-2, -1], [1, 2]])
        self.assertEqual(self.rows["A", 570]["windows"], "2")
        self.assertAlmostEqual(float(self.rows["A", 570]["T_main_s"]), 5.5751, 3)
        self.assertEqual(m.intervals(t, f, -np.ones_like(t)), [])

    def test_series(self):
        for key in ("T_main_s", "d_orbit_km", "diam0_deg", "alpha0_deg"):
            self.assertEqual(self.rows["A", 630][key], self.rows["B", 630][key])
        for h in range(500, 701, 10):
            self.assertAlmostEqual(float(self.rows["A", h]["d0_km"]), 12.0, 7)
            self.assertAlmostEqual(float(self.rows["B", h]["alpha0_deg"]), 1.081099401, 7)
            for code in ("A", "B"):
                self.assertGreater(float(self.rows[code, h]["d_orbit_km"]), 1.0)
                self.assertAlmostEqual(float(self.rows[code, h]["T_two_s"]), 0.0)
        self.assertLess(abs(float(self.rows["ref", 630]["T_method_s"]) - 45.48), 0.01)
        self.assertAlmostEqual(float(self.rows["ref", 630]["d_orbit_km"]), 0.190, 3)
        self.assertAlmostEqual(float(self.rows["A", 700]["T_main_s"]), 0.0)
        self.assertAlmostEqual(float(self.rows["B", 700]["T_main_s"]), 48.756, 3)

    def test_baseline_run(self):
        r, _, _, _ = m.calculate(630, 108)
        for key in ["T_main_s", "d_orbit_km", "T_visible_s"]:
            self.assertAlmostEqual(r[key], float(self.rows["A", 630][key]), 6)

    def test_flat_orbit_artifacts_match_calculation(self):
        result, _, distances, _ = m.calculate(630, 108, kind="flat")
        saved = self.rows["flat", 630]
        orbit = np.loadtxt(HERE / "results" / "flat_orbit.csv", delimiter=",", skiprows=1)

        self.assertAlmostEqual(float(saved["d_orbit_km"]), result["d_orbit_km"], 6)
        self.assertEqual(int(saved["i"]), result["i"])
        self.assertEqual(int(saved["j"]), result["j"])
        assert_allclose(orbit[-1], distances[-1], rtol=0, atol=1e-8)
        self.assertAlmostEqual(orbit[-1, 1], result["d_orbit_km"], 6)

    @unittest.skipUnless(
        (PARENT / "square_demo" / "orbit_j2.py").exists(),
        "Для сверки с репозиторием разместите каталог рядом с square_demo",
    )
    def test_starter(self):
        sys.path.insert(0, str(PARENT))
        from square_demo.orbit_j2 import integrate, acceleration_j2
        from square_demo.core import zenith_orbit
        from square_demo.grid import grid_indices, grid_metrics
        import json

        conf = json.loads(
            (PARENT / "scenarios/independent_j2_4sat.json").read_text(encoding="utf-8")
        )
        t = np.array([0.0, 15.0, 21.86, 60.0, 450.0, 1254.23838, 2 * np.pi / m.frequency(630)])
        _, basis, obs, n = zenith_orbit(t, 0.0, conf["orbit"], conf["observer"])
        assert_allclose(basis[0], m.B, atol=1.0e-13)
        assert_allclose(obs, np.array([m.observer(x) for x in t]), atol=1.0e-10)
        acc = acceleration_j2(self.s[:, :3], m.MU, m.R, m.J2)
        assert_allclose(acc, m.derivative(0, self.s.ravel()).reshape(100, 6)[:, 3:], atol=1.0e-15)
        other = integrate(self.s.reshape(100, 2, 3), t, m.MU, m.R, m.J2, max_step_s=1.0)
        err = abs(other[:, :, 0, :] - self.prop(t)[:, :, :3]).max()
        print(f"\nРазность координат DOP853 и RK4, максимум в контрольных точках: {err:.3g} км")
        self.assertLess(err, 1.0e-5)
        ids = grid_indices(10).ravel()
        pos = np.zeros((4, 100, 3))
        image = np.zeros((4, 100, 2))
        ref = []
        for j, time in enumerate(t[:4]):
            p = self.prop(time)[:, :3]
            val, g, _ = m.project(time, p)
            ref.append(val)
            pos[j, ids] = p
            ray = p - obs[j]
            s, e, f = m.axes(ray.mean(axis=0), m.Y)
            image[j, ids] = np.column_stack([ray @ e, ray @ f]) / (ray @ s)[:, None]
        metrics = grid_metrics(image, np.ones((4, 100), bool), pos, obs[:4], 10)
        assert_allclose(metrics["point_error_steps"], np.array(ref)[:, 0], atol=1.0e-11)
        assert_allclose(metrics["min_true_neighbor_angle_deg"], np.array(ref)[:, 1], atol=1.0e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
