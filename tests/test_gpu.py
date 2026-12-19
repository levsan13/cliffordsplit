"""Backend CuPy: GPU contra CPU, com tolerância de 1e-12 em complex128.

Os testes de GPU são pulados quando o CuPy não está instalado ou não há GPU (como no CI).
Os de `TestBackendCPU` rodam sempre.

Rodar com:  python -m unittest tests.test_gpu -v
"""
import importlib.util
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cliffordsplit as cs  # noqa: E402
from cliffordsplit import materials as mat  # noqa: E402
from cliffordsplit.backend import cupy_available, get_xp, to_device, to_host  # noqa: E402

HAVE_GPU = cupy_available()
if HAVE_GPU:
    import cupy as cp

TOL = 1e-12


def random_w(n, shape=(16, 12), seed=7, scale=3.0):
    """w aleatório com os pontos difíceis: w = 0, |w| minúsculo e |w| grande."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n,) + shape) * scale
    w[:, 0, 0] = 0.0
    w[:, 1, 1] *= 1e-9
    w[:, 2, 2] *= 30.0
    return w


def random_hermitian_field(N, shape=(16, 12), seed=3):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(N, N) + shape) + 1j * rng.normal(size=(N, N) + shape)
    return (A + np.conj(np.swapaxes(A, 0, 1))) / 2


class TestBackendCPU(unittest.TestCase):
    """Partes do backend que não dependem da GPU."""

    def test_get_xp_numpy(self):
        self.assertIs(get_xp(np.ones(3)), np)
        self.assertIs(get_xp(1.0, None, [np.ones(2), np.ones(2)]), np)
        self.assertIs(get_xp(), np)

    def test_to_host_passthrough(self):
        a = np.ones(3)
        self.assertIs(to_host(a), a)
        self.assertEqual(to_host(2.5), 2.5)
        self.assertIs(to_device(a, "numpy"), a)

    def test_grid_default_backend(self):
        g = cs.Grid((8, 6), 0.5)
        self.assertIs(g.xp, np)
        self.assertEqual(g.backend, "numpy")
        self.assertIsInstance(g.K[0], np.ndarray)
        self.assertNotIn("backend", repr(g))

    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            cs.Grid((8, 8), 0.5, backend="torch")

    @unittest.skipIf(importlib.util.find_spec("cupy") is not None, "CuPy instalado")
    def test_cupy_backend_without_cupy(self):
        with self.assertRaises(ImportError):
            cs.Grid((8, 8), 0.5, backend="cupy")


@unittest.skipUnless(HAVE_GPU, "CuPy ou GPU indisponível")
class TestGPUvsCPU(unittest.TestCase):
    """Cada operação na GPU contra a mesma operação na CPU."""

    def assertClose(self, a_gpu, b_cpu, tol=TOL, rel=False, msg=None):
        """max|a - b| < tol (rel=True: dividido por max(1, max|b|), para saídas de FFT)."""
        self.assertIsInstance(a_gpu, cp.ndarray, msg)
        a = cp.asnumpy(a_gpu)
        b = np.asarray(b_cpu)
        self.assertEqual(a.shape, b.shape, msg)
        scale = max(1.0, float(np.max(np.abs(b)))) if rel else 1.0
        err = float(np.max(np.abs(a - b))) / scale
        self.assertLess(err, tol, f"{msg}: erro {err:.2e}")

    @staticmethod
    def grids(shape=(64, 64), dx=0.5):
        return cs.Grid(shape, dx), cs.Grid(shape, dx, backend="cupy")

    # -- backend e grade ---------------------------------------------------------------
    def test_backend_helpers(self):
        a = np.arange(6.0).reshape(2, 3)
        d = to_device(a)
        self.assertIsInstance(d, cp.ndarray)
        self.assertIs(get_xp(d), cp)
        self.assertIs(get_xp(a, [a, d]), cp)
        self.assertIsInstance(to_host(d), np.ndarray)
        np.testing.assert_array_equal(to_host(d), a)
        h = to_host({"x": d, "y": [d, 1.0]})
        self.assertIsInstance(h["x"], np.ndarray)
        self.assertIsInstance(h["y"][0], np.ndarray)

    def test_grid(self):
        gc, gg = self.grids((48, 40), (0.5, 0.3))
        self.assertEqual(gg.backend, "cupy")
        for A, B in zip(gg.X + gg.K, gc.X + gc.K):
            np.testing.assert_array_equal(cp.asnumpy(A), B)   # mesmos valores, bit a bit
        self.assertEqual(gg.extent, gc.extent)
        rng = np.random.default_rng(1)
        psi = rng.normal(size=(3, 48, 40)) + 1j * rng.normal(size=(3, 48, 40))
        self.assertClose(gg.fft(cp.asarray(psi)), gc.fft(psi), rel=True, msg="fft")
        self.assertClose(gg.ifft(cp.asarray(psi)), gc.ifft(psi), msg="ifft")

    # -- álgebra de arrays (N, N, *grade) ----------------------------------------------
    def test_matmul_apply_expm(self):
        A = random_hermitian_field(4, seed=1)
        B = random_hermitian_field(4, seed=2)
        rng = np.random.default_rng(5)
        psi = rng.normal(size=(4, 16, 12)) + 1j * rng.normal(size=(4, 16, 12))
        Ad, Bd, psid = cp.asarray(A), cp.asarray(B), cp.asarray(psi)
        self.assertClose(cs.matmul(Ad, Bd), cs.matmul(A, B), msg="matmul")
        self.assertClose(cs.apply(Ad, psid), cs.apply(A, psi), msg="apply")
        self.assertClose(cs.expm_hermitian(Ad, 0.7), cs.expm_hermitian(A, 0.7), msg="expm_hermitian")
        self.assertClose(cs.dot(cp.asarray(random_w(3)), cs.pauli()),
                         cs.dot(random_w(3), cs.pauli()), msg="dot")

    # -- propagadores --------------------------------------------------------------------
    def check_propagator(self, prop, n, name, tau=0.37):
        w = random_w(n)
        wd = cp.asarray(w)
        eps0 = 0.3 * np.cos(w[0])
        self.assertClose(prop(wd, tau), prop(w, tau), msg=name)
        self.assertClose(prop(wd, tau, cp.asarray(eps0)), prop(w, tau, eps0), msg=name + " + eps0")
        self.assertClose(prop.hamiltonian(wd), prop.hamiltonian(w), msg=name + " H")

    def test_clifford(self):
        for name, mats in [("Pauli", cs.pauli()), ("Gamma Cl(5)", cs.gamma_matrices(5)),
                           ("BHZ", cs.bhz_gammas()), ("Luttinger", cs.luttinger_gammas()[2:5])]:
            prop = cs.CliffordPropagator(mats)
            self.check_propagator(prop, mats.shape[0], name)
            w = random_w(mats.shape[0])
            self.assertClose(prop.projectors(cp.asarray(w)), prop.projectors(w), msg=name + " projetores")

    def test_isospectral(self):
        for name, mats in [("spin-1", cs.spin_matrices(1)), ("spin-3/2", cs.spin_matrices(1.5)),
                           ("spin-2", cs.spin_matrices(2)), ("alpha-T3", cs.alpha_t3_matrices(0.5)),
                           ("Lieb", cs.lieb_matrices())]:
            prop = cs.IsospectralPropagator(mats)
            self.check_propagator(prop, mats.shape[0], name)
            w = random_w(mats.shape[0])
            self.assertClose(prop.projectors(cp.asarray(w)), prop.projectors(w), msg=name + " projetores")
            theta = np.linspace(0, 5, 7)
            self.assertClose(prop.polynomial_coefficients(cp.asarray(theta)),
                             prop.polynomial_coefficients(theta), msg=name + " c_p")

    def test_spin_rotation(self):
        for s in [0.5, 1, 1.5, 2]:
            prop = cs.SpinRotationPropagator(s)
            self.check_propagator(prop, 3, f"Sym^{int(2 * s)}")
            w2 = random_w(2)            # material 2D: w_z = 0 completado internamente
            self.assertClose(prop(cp.asarray(w2), 0.5), prop(w2, 0.5), msg=f"Sym^{int(2 * s)} 2D")

    def test_eigh(self):
        for name, mats in [("spin-3/2", cs.spin_matrices(1.5)), ("Pauli", cs.pauli())]:
            self.check_propagator(cs.EighPropagator(mats), mats.shape[0], name + " (eigh)")

    def test_biquadratic(self):
        gc, gg = self.grids((32, 32), 0.3)
        bq = cs.BiquadraticPropagator()
        for U in [0.0, 0.25]:
            kin = mat.bilayer_graphene(t_perp=0.4, U=U)
            Hc, Hg = kin.hamiltonian(gc.K), kin.hamiltonian(gg.K)
            self.assertClose(Hg, Hc, msg="H bicamada")
            self.assertClose(bq(Hg, 2.3), bq(Hc, 2.3), msg=f"biquadrática U={U}")
        # caso degenerado (t_perp = 0): cai no fallback por diagonalização na GPU também
        kin = mat.bilayer_graphene(t_perp=0.0, U=0.0)
        Hc, Hg = kin.hamiltonian(gc.K), kin.hamiltonian(gg.K)
        self.assertClose(bq(Hg, 1.1), bq(Hc, 1.1), msg="biquadrática degenerada")

    def test_materials_kinetic(self):
        gc, gg = self.grids((32, 24), 0.4)
        kins = [mat.graphene(mass=0.2), mat.graphene(method="spin-rotation"), mat.alpha_t3(0.5),
                mat.dice(), mat.lieb(), mat.spin_weyl(1.5, mass=0.1),
                mat.spin_weyl(1.5, method="spin-rotation"), mat.bhz(B=0.3, D=0.1, M=0.2),
                mat.luttinger_2d(), mat.dirac_4x4(masses=(0.1, 0.2, 0.0)),
                mat.bilayer_graphene(U=0.2), mat.bilayer_graphene(U=0.2, method="eigh")]
        for kin in kins:
            self.assertClose(kin.propagator(gg.K, 0.3), kin.propagator(gc.K, 0.3), msg=kin.name)

    # -- potenciais, calibre e pacotes de onda ---------------------------------------------
    def test_potentials(self):
        gc, gg = self.grids((32, 32), 0.5)
        Xc, Yc = gc.X
        V = 0.8 * np.exp(-(Xc ** 2 + Yc ** 2) / 4)
        # escalar: array da CPU (vai para a GPU) e função da grade
        for pot in [cs.ScalarPotential(V),
                    cs.ScalarPotential(lambda g, t: 0.8 * g.xp.exp(-(g.X[0] ** 2 + g.X[1] ** 2) / 4) * np.cos(t))]:
            self.assertClose(pot.half_step(gg, 0.1, 0.3), pot.half_step(gc, 0.1, 0.3), msg="escalar")
        # algébrico: massa Delta(r) sigma_z + v0(r), com a forma fechada de Clifford
        alg = cs.AlgebraicPotential(cs.CliffordPropagator(cs.pauli()[2:3]), 0.5 * np.tanh(Xc)[None], v0=V)
        self.assertClose(alg.half_step(gg, 0.1), alg.half_step(gc, 0.1), msg="algébrico")
        # matricial: Hermitiano arbitrário, diagonalização em lote
        Vm = random_hermitian_field(3, shape=(32, 32))
        mp = cs.MatrixPotential(Vm)
        self.assertClose(mp.half_step(gg, 0.1), mp.half_step(gc, 0.1), msg="matricial")

    def test_gauge(self):
        gc, gg = self.grids((48, 48), 0.5)
        outc = cs.gauge.magnetic_disk_A(*gc.X, B0=0.2, R1=5.0)
        outg = cs.gauge.magnetic_disk_A(*gg.X, B0=0.2, R1=5.0)
        for a, b in zip(outg, outc):
            self.assertClose(a, b, msg="magnetic_disk_A")
        for a, b in zip(cs.gauge.landau_strip_A(gg.x[0], 0.3, -4.0, 4.0),
                        cs.gauge.landau_strip_A(gc.x[0], 0.3, -4.0, 4.0)):
            self.assertClose(a, b, msg="landau_strip_A")
        kin = mat.graphene()
        potc = cs.gauge.minimal_coupling(kin, outc[:2], scalar=0.1 * gc.X[0])
        potg = cs.gauge.minimal_coupling(kin, outg[:2], scalar=0.1 * gg.X[0])
        self.assertClose(potg.half_step(gg, 0.1), potc.half_step(gc, 0.1), msg="minimal_coupling")

    def test_wavepackets(self):
        gc, gg = self.grids((64, 48), 0.5)
        args = ((-3.0, 1.0), (3.0, 2.0), (1.0, 0.3))
        self.assertClose(cs.wavepackets.gaussian(gg, *args, [1, 1j, 0.5]),
                         cs.wavepackets.gaussian(gc, *args, [1, 1j, 0.5]), msg="gaussian")
        # bandas sem degenerescência (massa): o projetor P_b(k) é o mesmo nos dois eigh
        for kin, bands in [(mat.graphene(mass=0.3), 1), (mat.spin_weyl(1, mass=0.3), [0, 2])]:
            self.assertClose(cs.wavepackets.band_packet(gg, kin, *args, bands),
                             cs.wavepackets.band_packet(gc, kin, *args, bands), msg=f"band_packet {kin.name}")

    def test_observables(self):
        gc, gg = self.grids((64, 48), 0.5)
        kin = mat.graphene(mass=0.3)
        psic = cs.wavepackets.gaussian(gc, (-3.0, 1.0), 3.0, (1.0, 0.3), [1, 1j])
        psig = cp.asarray(psic)
        obs = cs.observables
        self.assertIsInstance(obs.norm(gg, psig), float)
        self.assertAlmostEqual(obs.norm(gg, psig), obs.norm(gc, psic), delta=TOL)
        self.assertClose(obs.density(psig), obs.density(psic), msg="density")
        pg = obs.position(gg, psig)
        self.assertIsInstance(pg, np.ndarray)
        np.testing.assert_allclose(pg, obs.position(gc, psic), rtol=0, atol=TOL)
        vel = cs.pauli()[:2]
        np.testing.assert_allclose(obs.spin_expectation(gg, psig, vel),
                                   obs.spin_expectation(gc, psic, vel), rtol=0, atol=TOL)
        self.assertAlmostEqual(obs.probability_in(gg, psig, gg.X[0] > 0),
                               obs.probability_in(gc, psic, gc.X[0] > 0), delta=TOL)
        popg = obs.band_populations(gg, psig, kin)
        self.assertIsInstance(popg, np.ndarray)
        np.testing.assert_allclose(popg, obs.band_populations(gc, psic, kin), rtol=0, atol=TOL)

    # -- split-operator: 100 passos com potencial ------------------------------------------
    def compare_evolution(self, kin, potential_cpu, potential_gpu, name, n_steps=100, dt=0.05):
        gc, gg = self.grids((64, 64), 0.5)
        psi0 = cs.wavepackets.gaussian(gc, (-5.0, 0.0), 3.0, (1.0, 0.3), np.ones(kin.dim))
        soc = cs.SplitOperator(gc, kin, dt, potential=potential_cpu(gc))
        sog = cs.SplitOperator(gg, kin, dt, potential=potential_gpu(gg))
        psic, psig = psi0, cp.asarray(psi0)
        for n in range(n_steps):
            psic = soc.step(psic, n * dt)
            psig = sog.step(psig, n * dt)
        self.assertClose(psig, psic, msg=name)
        self.assertAlmostEqual(cs.observables.norm(gg, psig), 1.0, delta=TOL, msg=name + " norma")

    def test_evolution_scalar_potential(self):
        def V(g):
            X, Y = g.X
            return 0.8 * g.xp.exp(-((X - 2) ** 2 + Y ** 2) / 6)

        for kin in [mat.graphene(), mat.graphene(method="eigh"), mat.dice(),
                    mat.bhz(A=1, B=0.3, D=0.1, M=0.2), mat.spin_weyl(1.5, mass=0.1, method="spin-rotation"),
                    mat.spin_weyl(1.5, mass=0.1), mat.luttinger_2d(), mat.bilayer_graphene(U=0.2)]:
            self.compare_evolution(kin, V, V, f"{kin.name} ({getattr(kin, 'prop', kin).__class__.__name__})")

    def test_evolution_matrix_potentials(self):
        # massa Delta(r) sigma_z (Clifford no espaço real) + barreira escalar
        def mass(g):
            return cs.AlgebraicPotential(cs.CliffordPropagator(cs.pauli()[2:3]),
                                         (0.5 * g.xp.tanh(g.X[0]))[None], v0=0.3 * g.xp.cos(g.X[1] / 4))
        self.compare_evolution(mat.graphene(), mass, mass, "grafeno + massa")

        # campo magnético num disco (acoplamento mínimo, forma fechada de Sylvester)
        def disk(g):
            Ax, Ay, _ = cs.gauge.magnetic_disk_A(*g.X, B0=0.3, R1=6.0)
            return cs.gauge.minimal_coupling(kin, (Ax, Ay))
        kin = mat.dice()
        self.compare_evolution(kin, disk, disk, "dice + campo magnético")

        # potencial matricial genérico (diagonalização em lote na GPU)
        Vm = 0.2 * random_hermitian_field(2, shape=(64, 64), seed=11)
        self.compare_evolution(mat.graphene(), lambda g: cs.MatrixPotential(Vm),
                               lambda g: cs.MatrixPotential(Vm), "grafeno + potencial matricial")

    def test_time_dependent(self):
        """H_0 e V dependentes do tempo (sem cache): campo uniforme A(t) e barreira oscilante."""
        prop = cs.IsospectralPropagator(cs.alpha_t3_matrices(0.6))

        def w(K, t=0.0):
            xp = get_xp(K)
            return xp.stack([K[0] + 0.7 * np.cos(1.3 * t), K[1] + 0.7 * np.sin(1.3 * t)])

        kin = cs.AlgebraicKinetic(prop, w, time_dependent=True)

        def V(g):
            return cs.ScalarPotential(lambda gr, t: 0.5 * gr.xp.exp(-(gr.X[0] ** 2 + gr.X[1] ** 2) / 8)
                                      * np.cos(2 * t))
        self.compare_evolution(kin, V, V, "alpha-T3 com A(t) e V(t)", n_steps=50)

    def test_run_returns_host_observables(self):
        gc, gg = self.grids((64, 64), 0.5)
        kin = mat.graphene()
        psi0 = cs.wavepackets.gaussian(gc, (-5.0, 0.0), 3.0, (1.0, 0.0), [1, 1])
        obs = {"norma": lambda p, t: cs.observables.norm(gg, p),
               "x": lambda p, t: cs.observables.position(gg, p)[0]}
        out = cs.SplitOperator(gg, kin, 0.1).run(psi0, 20, observables=obs, every=5, keep=[2])
        self.assertIsInstance(out["norma"], np.ndarray)
        self.assertIsInstance(out["psi_final"], cp.ndarray)
        self.assertIsInstance(out["saved"][2], cp.ndarray)
        ref = cs.SplitOperator(gc, kin, 0.1).run(psi0, 20, observables={
            "x": lambda p, t: cs.observables.position(gc, p)[0]}, every=5)
        np.testing.assert_allclose(out["x"], ref["x"], rtol=0, atol=TOL)
        self.assertClose(out["psi_final"], ref["psi_final"], msg="run")


if __name__ == "__main__":
    unittest.main()
