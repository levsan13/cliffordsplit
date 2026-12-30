"""Testes dos campos de calibre e da matriz de transferência."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cliffordsplit as cs  # noqa: E402
from cliffordsplit import materials as mat  # noqa: E402
from cliffordsplit.transfer import transmission, Region  # noqa: E402
from cliffordsplit.gauge import magnetic_disk_A, landau_strip_A, landau_levels, minimal_coupling  # noqa: E402


def graphene_barrier_exact(E, ky, V0, D):
    """Matriz de transferência 2x2 explícita para grafeno (spinor inteiro contínuo)."""
    def chi(kx, e):
        return np.array([1.0 + 0j, (kx + 1j * ky) / e])
    q = np.sqrt(E ** 2 - ky ** 2 + 0j)
    qb = np.sqrt((E - V0) ** 2 - ky ** 2 + 0j)
    M = np.zeros((4, 4), complex)
    rhs = np.zeros(4, complex)
    M[0:2, 0] = chi(-q, E); M[0:2, 1] = -chi(qb, E - V0); M[0:2, 2] = -chi(-qb, E - V0)
    rhs[0:2] = -chi(q, E)
    M[2:4, 1] = chi(qb, E - V0) * np.exp(1j * qb * D)
    M[2:4, 2] = chi(-qb, E - V0) * np.exp(-1j * qb * D)
    M[2:4, 3] = -chi(q, E) * np.exp(1j * q * D)
    return float(abs(np.linalg.solve(M, rhs)[3]) ** 2)


class TestGauge(unittest.TestCase):
    def test_disk_field_and_zero_flux(self):
        g = cs.Grid((256, 256), 0.5)
        X, Y = g.X
        Ax, Ay, B = magnetic_disk_A(X, Y, 0.1, 20.0, 30.0)
        # rotacional por diferenças centrais reproduz B dentro do disco (A é linear ali)
        dx = g.spacing[0]
        curl = np.gradient(Ay, dx, axis=0) - np.gradient(Ax, dx, axis=1)
        r = np.hypot(X, Y)
        inside = r < 15
        self.assertLess(np.max(np.abs(curl[inside] - 0.1)), 2e-3)
        self.assertLess(abs(B.sum() * g.dV), 0.05 * 0.1 * np.pi * 20 ** 2)
        self.assertLess(np.max(np.abs(Ax[r > 31])) + np.max(np.abs(Ay[r > 31])), 1e-12)

    def test_strip_is_periodic(self):
        x = cs.Grid((4000,), 0.5).x[0]
        Ay, B = landau_strip_A(x, 0.05, 0.0, 10.0)
        self.assertAlmostEqual(Ay[0], 0.0)
        self.assertAlmostEqual(Ay[-1], 0.0, places=10)
        self.assertAlmostEqual(np.max(Ay), 0.5)

    def test_landau_levels_alpha_t3_formula(self):
        B = 0.2
        for a in [0.0, 0.4, 1.0]:
            E = landau_levels(cs.alpha_t3_matrices(a), B, nmax=240)
            phi = np.arctan(a)
            n = np.arange(0, 20)
            pred = np.sqrt(2 * B * (n + np.sin(phi) ** 2))
            pred = pred[pred > 1e-9][:12]
            pos = np.sort(E[E > 1e-9])[:12]
            self.assertTrue(np.allclose(pos, pred, atol=1e-8), f"alpha={a}")

    def test_minimal_coupling_norm_conservation(self):
        g = cs.Grid((64, 64), 0.5)
        X, Y = g.X
        Ax, Ay, _ = magnetic_disk_A(X, Y, 0.2, 8.0, 12.0)
        for kin in [mat.graphene(), mat.dice(), mat.spin_weyl(1.5)]:
            pot = minimal_coupling(kin, (Ax, Ay))
            psi = cs.wavepackets.gaussian(g, (0, 0), 2.0, (0.5, 0), np.eye(kin.dim)[0])
            so = cs.SplitOperator(g, kin, 0.1, potential=pot)
            for _ in range(30):
                psi = so.step(psi)
            self.assertAlmostEqual(cs.observables.norm(g, psi), 1.0, places=12)


class TestTransfer(unittest.TestCase):
    TOL = 1e-12                     # a precisão que o paper cita para a matriz de transferência

    def test_graphene_matches_explicit(self):
        for ang in [0, 15, 33, 50, 72]:
            for E in [0.4, 1.0, 1.7]:
                ky = E * np.sin(np.deg2rad(ang))
                T, R = transmission(cs.pauli()[:2], E, ky, Region(0, ky), [Region(2.0, ky, 7.3)], Region(0, ky))
                self.assertLess(abs(T - graphene_barrier_exact(E, ky, 2.0, 7.3)), self.TOL)
                self.assertLess(abs(T + R - 1), self.TOL)

    def test_dice_super_klein(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            ang, D = rng.uniform(0, 85), rng.uniform(1, 30)
            ky = np.sin(np.deg2rad(ang))
            T, R = transmission(cs.alpha_t3_matrices(1.0), 1.0, ky, Region(0, ky), [Region(2.0, ky, D)], Region(0, ky))
            self.assertLess(abs(T - 1), self.TOL)
            self.assertLess(abs(T + R - 1), self.TOL)

    def test_unitarity_and_layer_splitting(self):
        for mats, v in [(cs.spin_matrices(1.5)[:2], 2 / 3), (cs.alpha_t3_matrices(0.6), 1.0), (cs.spin_matrices(2)[:2], 0.5)]:
            ky = 0.4
            T1, R1 = transmission(mats, 1.0, ky, Region(0, ky), [Region(1.7, ky, 6.0)], Region(0, ky), v=v)
            T2, R2 = transmission(mats, 1.0, ky, Region(0, ky), [Region(1.7, ky, 2.5), Region(1.7, ky, 3.5)],
                                  Region(0, ky), v=v)
            self.assertLess(abs(T1 + R1 - 1), self.TOL)
            self.assertLess(abs(T1 - T2), self.TOL)


if __name__ == "__main__":
    unittest.main()
