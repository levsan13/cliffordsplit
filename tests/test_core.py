"""Testes de validação (rodar com:  python -m unittest discover -s tests -v)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cliffordsplit as cs  # noqa: E402
from cliffordsplit import materials as mat  # noqa: E402


def expm_ref(A):
    """exp(A) por série de Taylor + scaling & squaring (independente de eigh)."""
    nrm = np.linalg.norm(A, 1)
    s = max(0, int(np.ceil(np.log2(nrm))) + 2) if nrm > 0 else 0
    A = A / 2 ** s
    E = np.eye(A.shape[0], dtype=complex)
    term = np.eye(A.shape[0], dtype=complex)
    for n in range(1, 40):
        term = term @ A / n
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def random_w(n, shape=(6, 5), rng=None, scale=3.0):
    rng = np.random.default_rng(7) if rng is None else rng
    w = rng.normal(size=(n,) + shape) * scale
    w[:, 0, 0] = 0.0                 # ponto w = 0 (singularidade aparente de w/|w|)
    w[:, 1, 1] *= 1e-9               # |w| minúsculo
    w[:, 2, 2] *= 30.0               # |w| grande
    return w


def compare_to_ref(U, mats, w, tau, eps0=None):
    err = 0.0
    for idx in np.ndindex(w.shape[1:]):
        H = np.tensordot(w[(slice(None),) + idx], mats, axes=1)
        if eps0 is not None:
            H = H + eps0[idx] * np.eye(H.shape[0])
        Uref = expm_ref(-1j * tau * H)
        err = max(err, np.max(np.abs(U[(slice(None), slice(None)) + idx] - Uref)))
    return err


class TestAlgebras(unittest.TestCase):
    def test_pauli_and_gammas_are_clifford(self):
        self.assertTrue(cs.is_clifford(cs.pauli()))
        for n in range(1, 8):
            G = cs.gamma_matrices(n)
            self.assertEqual(G.shape[1], 2 ** (n // 2))
            self.assertTrue(cs.is_clifford(G), f"Cl({n})")
            for g in G:
                self.assertTrue(np.allclose(g, g.conj().T))

    def test_spin_lie_algebra_and_casimir(self):
        for s in [0.5, 1, 1.5, 2, 2.5, 3]:
            Sx, Sy, Sz = cs.spin_matrices(s)
            self.assertTrue(np.allclose(cs.commutator(Sx, Sy), 1j * Sz))
            self.assertTrue(np.allclose(cs.commutator(Sy, Sz), 1j * Sx))
            self.assertTrue(np.allclose(cs.commutator(Sz, Sx), 1j * Sy))
            d = int(2 * s + 1)
            self.assertTrue(np.allclose(Sx @ Sx + Sy @ Sy + Sz @ Sz, s * (s + 1) * np.eye(d)))

    def test_spin_is_clifford_only_for_half(self):
        self.assertTrue(cs.is_clifford(2 * cs.spin_matrices(0.5)))
        for s in [1, 1.5, 2]:
            self.assertFalse(cs.is_clifford(cs.spin_matrices(s) / s))
            Sx, Sy, _ = cs.spin_matrices(s)
            self.assertGreater(np.max(np.abs(cs.anticommutator(Sx, Sy))), 0.1)

    def test_spin1_is_dkp(self):
        self.assertLess(cs.dkp_residual(cs.spin_matrices(1)), 1e-12)
        self.assertLess(cs.dkp_residual(cs.alpha_t3_matrices(1.0)), 1e-12)

    def test_spin_polynomial_identity(self):
        for s in [0.5, 1, 1.5, 2, 2.5, 3]:
            eigs = s - np.arange(int(2 * s + 1))
            S = cs.spin_matrices(s)
            self.assertLess(cs.polynomial_identity_residual(S, eigs), 1e-9, f"s={s}")
            lam = cs.direction_spectrum(S)
            self.assertTrue(np.allclose(np.sort(lam), np.sort(eigs)))

    def test_alpha_t3_cubic_identity_all_alpha(self):
        for a in [0.0, 0.2, 0.5, 0.8, 1.0, 1.7]:
            M = cs.alpha_t3_matrices(a)
            self.assertLess(cs.polynomial_identity_residual(M, [-1, 0, 1]), 1e-12)
            if 0 < a < 1:
                # não fecha SU(2): [Sx,Sy] = i Sz' e [Sy,Sz'] != i Sx
                Sx, Sy = M
                Szp = -1j * cs.commutator(Sx, Sy)
                self.assertFalse(np.allclose(cs.commutator(Sy, Szp), 1j * Sx))

    def test_lieb_isospectral(self):
        lam = cs.direction_spectrum(cs.lieb_matrices())
        self.assertTrue(np.allclose(lam, [-1, 0, 1]))

    def test_luttinger_quadrupoles(self):
        G = cs.luttinger_gammas()
        self.assertTrue(cs.is_clifford(G))
        S = cs.spin_matrices(1.5)
        rng = np.random.default_rng(3)
        r3 = np.sqrt(3)
        for _ in range(10):
            kx, ky, kz = rng.normal(size=3)
            kS = kx * S[0] + ky * S[1] + kz * S[2]
            k2 = kx * kx + ky * ky + kz * kz
            d = np.array([r3 * ky * kz, r3 * kz * kx, r3 * kx * ky, (r3 / 2) * (kx * kx - ky * ky),
                          kz * kz - (kx * kx + ky * ky) / 2])
            self.assertTrue(np.allclose(kS @ kS, 1.25 * k2 * np.eye(4) + np.tensordot(d, G, 1)))
            self.assertAlmostEqual(np.linalg.norm(d), k2)

    def test_non_isospectral_detected(self):
        S = cs.spin_matrices(1)
        with self.assertRaises(ValueError):
            cs.direction_spectrum(np.array([S[0], S[2] @ S[2]]))


class TestPropagators(unittest.TestCase):
    tau = 0.37

    def check(self, prop, mats, n, eps0=None, tol=1e-11):
        w = random_w(n)
        U = prop(w, self.tau, eps0)
        self.assertLess(compare_to_ref(U, mats, w, self.tau, eps0), tol)
        # unitariedade
        Ud = np.conj(np.swapaxes(U, 0, 1))
        UU = cs.matmul(Ud, U)
        for i in range(U.shape[0]):
            UU[i, i] -= 1
        self.assertLess(np.max(np.abs(UU)), 1e-11)

    def test_clifford(self):
        for M in [cs.pauli(), cs.gamma_matrices(5), cs.luttinger_gammas(), cs.bhz_gammas()]:
            self.check(cs.CliffordPropagator(M), M, M.shape[0])

    def test_clifford_with_eps0(self):
        M = cs.pauli()
        eps0 = np.random.default_rng(1).normal(size=(6, 5))
        self.check(cs.CliffordPropagator(M), M, 3, eps0=eps0)

    def test_isospectral_spin(self):
        for s in [0.5, 1, 1.5, 2, 2.5]:
            M = cs.spin_matrices(s)
            self.check(cs.IsospectralPropagator(M), M, 3, tol=1e-10)

    def test_isospectral_alpha_t3_and_lieb(self):
        for M in [cs.alpha_t3_matrices(0.0), cs.alpha_t3_matrices(0.45), cs.alpha_t3_matrices(1.0),
                  cs.lieb_matrices()]:
            self.check(cs.IsospectralPropagator(M), M, 2)

    def test_spin_rotation_equals_sylvester(self):
        for s in [0.5, 1, 1.5, 2, 3]:
            M = cs.spin_matrices(s)
            w = random_w(3)
            U1 = cs.SpinRotationPropagator(s)(w, self.tau)
            U2 = cs.IsospectralPropagator(M)(w, self.tau)
            self.assertLess(np.max(np.abs(U1 - U2)), 1e-10, f"s={s}")
            self.check(cs.SpinRotationPropagator(s), M, 3)

    def test_eigh(self):
        M = cs.alpha_t3_matrices(0.3)
        self.check(cs.EighPropagator(M), M, 2)

    def test_projectors(self):
        for M in [cs.spin_matrices(1.5), cs.alpha_t3_matrices(0.6)]:
            P = cs.IsospectralPropagator(M).projectors(random_w(M.shape[0])[:, 1:, 1:])
            tot = P.sum(axis=0)
            for i in range(M.shape[1]):
                tot[i, i] -= 1
            self.assertLess(np.max(np.abs(tot)), 1e-11)
            self.assertLess(np.max(np.abs(cs.matmul(P[0], P[0]) - P[0])), 1e-10)

    def test_biquadratic_bilayer(self):
        g = cs.Grid((32, 32), 0.3)
        for U in [0.0, 0.25]:
            kin = mat.bilayer_graphene(t_perp=0.4, U=U)
            H = kin.hamiltonian(g.K)
            Ub = cs.BiquadraticPropagator()(H, 2.3)
            Ue = cs.expm_hermitian(H, 2.3)
            self.assertLess(np.max(np.abs(Ub - Ue)), 1e-11)
        # caso degenerado (t_perp = 0 -> duas camadas de grafeno): cai no fallback
        H = mat.bilayer_graphene(t_perp=0.0, U=0.0).hamiltonian(g.K)
        self.assertLess(np.max(np.abs(cs.BiquadraticPropagator()(H, 1.1) - cs.expm_hermitian(H, 1.1))), 1e-10)


class TestSplitOperator(unittest.TestCase):
    def test_free_evolution_is_exact(self):
        g = cs.Grid((64, 64), 0.5)
        for kin in [mat.graphene(), mat.dice(), mat.spin_weyl(1.5), mat.bhz(M=0.3, B=0.2)]:
            psi0 = cs.wavepackets.gaussian(g, (0, 0), 3.0, (1.0, 0.3), np.eye(kin.dim)[0])
            many = cs.SplitOperator(g, kin, 0.05)
            psi = psi0
            for _ in range(40):
                psi = many.step(psi)
            one = cs.SplitOperator(g, kin, 2.0).step(psi0)
            self.assertLess(np.max(np.abs(psi - one)), 1e-11, kin.name)

    def test_norm_conservation_with_potentials(self):
        g = cs.Grid((64, 64), 0.5)
        X, Y = g.X
        V = 0.8 * np.exp(-(X ** 2 + Y ** 2) / 4)
        for kin in [mat.graphene(), mat.dice(), mat.spin_weyl(1.5)]:
            psi0 = cs.wavepackets.gaussian(g, (-5, 0), 3.0, (1.0, 0.0), np.eye(kin.dim)[0])
            so = cs.SplitOperator(g, kin, 0.1, potential=V)
            psi = psi0
            for _ in range(50):
                psi = so.step(psi)
            self.assertAlmostEqual(cs.observables.norm(g, psi), 1.0, places=12)
        # potencial matricial de massa Delta(r) sigma_z exponenciado com Clifford
        mass = cs.AlgebraicPotential(cs.CliffordPropagator(cs.pauli()[2:3]), 0.5 * np.tanh(X)[None])
        so = cs.SplitOperator(g, mat.graphene(), 0.1, potential=mass)
        psi = cs.wavepackets.gaussian(g, (-5, 0), 3.0, (1.0, 0.0), [1, 1])
        for _ in range(50):
            psi = so.step(psi)
        self.assertAlmostEqual(cs.observables.norm(g, psi), 1.0, places=12)

    def test_second_order_convergence(self):
        g = cs.Grid((64, 64), 0.5)
        X, Y = g.X
        V = 1.0 * np.exp(-((X - 2) ** 2 + Y ** 2) / 6)
        T = 4.0
        for kin in [mat.graphene(), mat.dice(), mat.spin_weyl(1.5)]:
            psi0 = cs.wavepackets.gaussian(g, (-3, 0), 2.5, (1.0, 0.0), np.eye(kin.dim)[0])

            def run(dt):
                so = cs.SplitOperator(g, kin, dt, potential=V)
                psi = psi0
                for _ in range(int(round(T / dt))):
                    psi = so.step(psi)
                return psi

            ref = run(T / 1024)
            e1 = np.sqrt(cs.observables.norm(g, run(T / 32) - ref))
            e2 = np.sqrt(cs.observables.norm(g, run(T / 64) - ref))
            self.assertAlmostEqual(np.log2(e1 / e2), 2.0, delta=0.15, msg=kin.name)

    def test_time_dependent_vector_potential(self):
        """Campo uniforme A(t) (k -> k + A(t)): cada k evolui independentemente; compara
        o produto de propagadores de ponto médio com Runge–Kutta fino em um k."""
        M = cs.alpha_t3_matrices(0.6)
        prop = cs.IsospectralPropagator(M)
        A0, Om = 0.7, 1.3
        Ax = lambda t: A0 * np.cos(Om * t)
        Ay = lambda t: A0 * np.sin(Om * t)
        kin = cs.AlgebraicKinetic(prop, lambda K, t=0.0: np.array([K[0] + Ax(t), K[1] + Ay(t)]),
                                  time_dependent=True)
        k = [np.array([[0.4]]), np.array([[-0.2]])]
        T, dt = 5.0, 0.005
        psi = np.array([1, 0, 0], complex)
        for n in range(int(T / dt)):
            U = kin.propagator(k, dt, n * dt + dt / 2)[:, :, 0, 0]
            psi = U @ psi
        # RK4
        H = lambda t: np.tensordot(np.array([0.4 + Ax(t), -0.2 + Ay(t)]), M, 1)
        f = lambda t, y: -1j * H(t) @ y
        y = np.array([1, 0, 0], complex)
        h = 1e-4
        for n in range(int(T / h)):
            t = n * h
            k1 = f(t, y); k2 = f(t + h / 2, y + h / 2 * k1)
            k3 = f(t + h / 2, y + h / 2 * k2); k4 = f(t + h, y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.assertLess(np.max(np.abs(psi - y)), 1e-4)


if __name__ == "__main__":
    unittest.main()
