"""Verificações físicas das afirmações do paper que não eram cobertas pelos outros testes."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cliffordsplit as cs  # noqa: E402
from cliffordsplit.gauge import landau_levels  # noqa: E402
from cliffordsplit.transfer import transmission, Region  # noqa: E402


def expm_h(H, t):
    e, V = np.linalg.eigh(H)
    return V @ np.diag(np.exp(-1j * t * e)) @ V.conj().T


class TestAlgebraClaims(unittest.TestCase):
    def test_spin1_square_is_projector(self):
        """(n.S)^2 = I - |0_n><0_n| para spin 1."""
        S = cs.spin_matrices(1)
        rng = np.random.default_rng(2)
        for _ in range(5):
            n = rng.normal(size=3); n /= np.linalg.norm(n)
            X = np.tensordot(n, S, 1)
            e, V = np.linalg.eigh(X)
            v0 = V[:, np.argmin(abs(e))]
            self.assertTrue(np.allclose(X @ X, np.eye(3) - np.outer(v0, v0.conj())))

    def test_kernel_of_Sx(self):
        """S_x é inversível para spin semi-inteiro e tem núcleo para spin inteiro, alpha-T3 e Lieb."""
        for s, rank in [(0.5, 2), (1, 2), (1.5, 4), (2, 4)]:
            self.assertEqual(np.linalg.matrix_rank(cs.spin_matrices(s)[0]), rank)
        for a in [0.3, 1.0]:
            self.assertEqual(np.linalg.matrix_rank(cs.alpha_t3_matrices(a)[0]), 2)
        self.assertEqual(np.linalg.matrix_rank(cs.lieb_matrices()[0]), 2)

    def test_euler_rodrigues(self):
        """Eq. (cúbica) = Euler-Rodrigues: X^3 = -c^2 X => e^X = I + sin(c)/c X + (1-cos c)/c^2 X^2."""
        M = cs.alpha_t3_matrices(0.7)
        n = np.array([0.6, -0.8]); th = 1.3
        X = np.tensordot(n, M, 1)
        Y = -1j * th * X                      # Y^3 = -th^2 Y
        self.assertTrue(np.allclose(Y @ Y @ Y, -th ** 2 * Y))
        ER = np.eye(3) + np.sin(th) / th * Y + (1 - np.cos(th)) / th ** 2 * Y @ Y
        cubic = np.eye(3) - 1j * np.sin(th) * X + (np.cos(th) - 1) * X @ X
        self.assertTrue(np.allclose(ER, cubic))
        self.assertTrue(np.allclose(cubic, expm_h(X, th)))

    def test_alpha_t3_is_cubic_but_not_dkp(self):
        """alpha-T3: a identidade cúbica simetrizada vale para todo alpha, mas a relação DKP não. O maior elemento
        do resíduo é 2 cos(phi) cos(2 phi): 1.07 em alpha = 0.5 e zero em alpha = 1 (dice)."""
        for a in [0.1, 0.5, 0.8, 1.0]:
            phi = np.arctan(a)
            M = cs.alpha_t3_matrices(a)
            self.assertLess(cs.polynomial_identity_residual(M, [-1, 0, 1]), 1e-12)
            self.assertAlmostEqual(cs.dkp_residual(M), 2 * np.cos(phi) * np.cos(2 * phi), places=12)
        self.assertAlmostEqual(cs.dkp_residual(cs.alpha_t3_matrices(0.5)), 1.07, places=2)

    def test_biased_bilayer_spectrum_is_symmetric(self):
        from cliffordsplit import materials as mat
        g = cs.Grid((8, 8), 0.4)
        H = mat.bilayer_graphene(t_perp=0.4, U=0.3).hamiltonian(g.K)
        for idx in np.ndindex(8, 8):
            e = np.linalg.eigvalsh(H[(slice(None), slice(None)) + idx])
            self.assertTrue(np.allclose(np.sort(e), np.sort(-e)))


class TestDynamicsClaims(unittest.TestCase):
    def test_alpha_t3_velocity_matrix_elements(self):
        """|<+|S_y|->| = |cos 2phi| e |<+|S_y|0>| = sqrt2 sin(phi) cos(phi) para k ao longo de x."""
        for a in [0.0, 0.3, 0.7, 1.0]:
            phi = np.arctan(a)
            Sx, Sy = cs.alpha_t3_matrices(a)
            e, V = np.linalg.eigh(Sx)          # H = k S_x para k ao longo de x
            m, z, p = V[:, 0], V[:, 1], V[:, 2]
            self.assertAlmostEqual(abs(p.conj() @ Sy @ m), abs(np.cos(2 * phi)), places=12)
            self.assertAlmostEqual(abs(p.conj() @ Sy @ z), np.sqrt(2) * np.sin(phi) * np.cos(phi), places=12)

    def test_zb_rim_vs_hub(self):
        """Onda plana k x: partindo do rim (1,0,0) há as frequências k e 2k (Eq. at3);
        partindo do hub (0,1,0) só 2k, com amplitude cos 2phi, que se anula em alpha = 1."""
        k = 1.0
        t = np.linspace(0, 40, 4001)
        for a in [0.0, 0.5, 1.0]:
            phi = np.arctan(a)
            Sx, Sy = cs.alpha_t3_matrices(a)
            for chi, pred in [
                (np.array([1, 0, 0], complex),
                 -np.sin(2 * phi) ** 2 * np.sin(k * t) - np.cos(phi) ** 2 * np.cos(2 * phi) * np.sin(2 * k * t)),
                (np.array([0, 1, 0], complex), np.cos(2 * phi) * np.sin(2 * k * t)),
            ]:
                vy = np.array([np.real(np.conj(expm_h(k * Sx, tt) @ chi) @ Sy @ (expm_h(k * Sx, tt) @ chi)) for tt in t])
                self.assertLess(np.max(np.abs(vy - pred)), 1e-12, f"alpha={a}, chi={chi}")

    def test_landau_levels_valley_kprime(self):
        """Vale K': geradores (-S_x, S_y) -> E = +-sqrt(2B(n + cos^2 phi)) (Raoux et al. 2014)."""
        B = 0.2
        for a in [0.3, 0.8]:
            phi = np.arctan(a)
            Sx, Sy = cs.alpha_t3_matrices(a)
            E = landau_levels(np.array([-Sx, Sy]), B, nmax=240)
            pos = np.sort(E[E > 1e-9])[:10]
            pred = np.sqrt(2 * B * (np.arange(10) + np.cos(phi) ** 2))
            self.assertTrue(np.allclose(pos, pred, atol=1e-8))


class TestTransportClaims(unittest.TestCase):
    @staticmethod
    def stripe(mats, valley, ky, pseudo, E=1.0, Bs=0.05, W=10.0, ns=100):
        mv = np.array([valley * mats[0], mats[1]])
        sgn = valley if pseudo else 1
        edges = np.linspace(0, W, ns + 1)
        mids = (edges[:-1] + edges[1:]) / 2
        layers = [Region(0.0, ky + sgn * Bs * m, edges[1] - edges[0]) for m in mids]
        try:
            return transmission(mv, E, ky, Region(0, ky), layers, Region(0, ky + sgn * Bs * W))[0]
        except ValueError:
            return 0.0

    def test_real_field_has_no_valley_contrast(self):
        for mats in [cs.pauli()[:2], cs.alpha_t3_matrices(1.0)]:
            for ang in [-50, -20, 10, 25, 45]:
                ky = np.sin(np.deg2rad(ang))
                tK = self.stripe(mats, +1, ky, pseudo=False)
                tKp = self.stripe(mats, -1, ky, pseudo=False)
                self.assertAlmostEqual(tK, tKp, places=9)

    def test_pseudo_field_valley_mirror_and_threshold(self):
        mats = cs.pauli()[:2]
        for ang in [15, 40, 60]:
            ky = np.sin(np.deg2rad(ang))
            self.assertAlmostEqual(self.stripe(mats, +1, ky, True), self.stripe(mats, -1, -ky, True), places=9)
        self.assertEqual(self.stripe(mats, +1, np.sin(np.deg2rad(40)), True), 0.0)   # K refletido acima de 30 graus
        self.assertGreater(self.stripe(mats, -1, np.sin(np.deg2rad(40)), True), 0.99)

    def test_spin32_slow_branch_fraction(self):
        """Spin 3/2 (v = 2/3, ramo rápido com velocidade 1): |k| do ramo lento = 3|k| do rápido, e
        a 30 graus quase metade do fluxo transmitido sai pelo ramo lento."""
        mats = cs.spin_matrices(1.5)[:2]
        ky = np.sin(np.deg2rad(30))
        T, R, d = transmission(mats, 1.0, ky, Region(0, ky), [Region(2.0, ky, 8.0)], Region(0, ky), v=2 / 3, detail=True)
        kt = np.abs(d["k_t"])
        order = np.argsort(kt)
        k_fast, k_slow = np.hypot(kt[order[0]], ky), np.hypot(kt[order[1]], ky)
        self.assertAlmostEqual(k_slow / k_fast, 3.0, places=9)
        frac_slow = d["T_modos"][order[1]] / T
        self.assertTrue(0.4 < frac_slow < 0.55, frac_slow)
        self.assertLess(abs(T + R - 1), 1e-12)

    def test_edge_layer_at_flat_band_energy(self):
        """Borda em "meio peso" = camada de espessura dx com V = E. A 30 graus ela bloqueia o dice, que tem a banda
        plana nessa energia, e quase não muda o grafeno (examples/03_klein_borda.py)."""
        ky, dx, D = np.sin(np.deg2rad(30)), 0.2, 8.0
        E = 1.0 + 1e-6                                  # em E = V0/2 exato a camada é singular
        out = Region(0, ky)
        edges = [Region(1.0, ky, dx), Region(2.0, ky, D - dx), Region(1.0, ky, dx)]
        T0, T1 = [[transmission(m, E, ky, out, lay, out)[0] for m in (cs.alpha_t3_matrices(1.0), cs.pauli()[:2])]
                  for lay in ([Region(2.0, ky, D)], edges)]
        self.assertGreater(T0[0], 1 - 1e-9)
        self.assertLess(T1[0], 1e-6)
        self.assertLess(abs(T1[1] - T0[1]), 0.02)


if __name__ == "__main__":
    unittest.main()
