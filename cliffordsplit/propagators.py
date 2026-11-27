r"""
Propagadores de um passo  U(k) = exp(-i tau H(k)),  tau = dt/hbar,  para

    H(k) = eps0(k) I + w(k).S ,

calculados em forma fechada a partir da identidade polinomial satisfeita por S.

Todos os propagadores recebem w com forma (n_geradores, *grade) (componentes reais)
e devolvem U com forma (N, N, *grade).

Classes
-------
CliffordPropagator      (n.S)^2 = I            U = cos(|w|t) - i t sinc(|w|t) w.S
IsospectralPropagator   P(n.S) = 0, grau d      U = sum_p c_p(|w|t) (n.S)^p   (Sylvester)
SpinRotationPropagator  S = spin-s SU(2)        U = Sym^{2s}[ rotor de Clifford 2x2 ]
EighPropagator          qualquer w.S            diagonalização em lote (referência)
BiquadraticPropagator   H 4x4 com espectro {+-E1, +-E2} (p.ex. bicamada de grafeno)
"""
from __future__ import annotations

import numpy as np
from math import comb, factorial, sqrt

from .algebras import (dot, is_clifford, direction_spectrum, lagrange_coefficients,
                       spin_matrices)

__all__ = ["CliffordPropagator", "IsospectralPropagator", "SpinRotationPropagator",
           "EighPropagator", "BiquadraticPropagator", "expm_hermitian", "matmul",
           "apply", "make_propagator"]


# ----------------------------------------------------------------------------------
# álgebra de arrays (N, N, *grade)
# ----------------------------------------------------------------------------------
def matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Produto matricial ponto a ponto na grade: (N,N,*g) x (N,N,*g)."""
    return np.einsum("ij...,jk...->ik...", A, B)


def apply(U: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """(U psi)_i = sum_j U_ij psi_j ponto a ponto na grade."""
    out = np.empty(psi.shape, dtype=complex)
    for i in range(U.shape[0]):
        acc = U[i, 0] * psi[0]
        for j in range(1, U.shape[1]):
            acc = acc + U[i, j] * psi[j]
        out[i] = acc
    return out


def _eye_field(N, grid_shape):
    E = np.zeros((N, N) + tuple(grid_shape), dtype=complex)
    for i in range(N):
        E[i, i] = 1.0
    return E


def expm_hermitian(H: np.ndarray, tau: float) -> np.ndarray:
    """exp(-i tau H) por diagonalização em lote. H: (N, N, *grade)."""
    nd = H.ndim - 2
    Hm = np.moveaxis(H, (0, 1), (nd, nd + 1))  # (*g, N, N)
    e, V = np.linalg.eigh(Hm)
    ph = np.exp(-1j * tau * e)
    Um = (V * ph[..., None, :]) @ np.conj(np.swapaxes(V, -1, -2))
    return np.moveaxis(Um, (nd, nd + 1), (0, 1))


def _norm(w):
    return np.sqrt(np.sum(np.real(w) ** 2, axis=0))


class BasePropagator:
    """Interface comum."""

    name = "base"

    def __init__(self, mats: np.ndarray):
        self.mats = np.asarray(mats, dtype=complex)
        self.n_gen, self.dim = self.mats.shape[0], self.mats.shape[1]

    def hamiltonian(self, w, eps0=None):
        H = dot(w, self.mats)
        if eps0 is not None:
            for i in range(self.dim):
                H[i, i] = H[i, i] + eps0
        return H

    def __call__(self, w, tau: float, eps0=None) -> np.ndarray:
        w = np.asarray(w, dtype=float)
        if w.shape[0] != self.n_gen:
            raise ValueError(f"w deve ter {self.n_gen} componentes, recebeu {w.shape[0]}")
        U = self._u(w, tau)
        if eps0 is not None:
            U = U * np.exp(-1j * tau * np.asarray(eps0))
        return U

    def _u(self, w, tau):  # pragma: no cover
        raise NotImplementedError


# ----------------------------------------------------------------------------------
# 1) Clifford
# ----------------------------------------------------------------------------------
class CliffordPropagator(BasePropagator):
    r"""{S_a,S_b} = 2 delta_ab  =>  (w.S)^2 = |w|^2 I  =>

        U = cos(|w| tau) I - i tau sinc(|w| tau) (w.S),   sinc(x) = sin(x)/x .

    Vale para Pauli (grafeno), Gamma 4x4 de SU(4) (BHZ, Kane–Mele no ponto de Dirac,
    Luttinger em termos de quadrupolos), e qualquer Cl(n).
    """

    name = "clifford"

    def __init__(self, mats, check: bool = True):
        super().__init__(mats)
        if check and not is_clifford(self.mats):
            raise ValueError("As matrizes não satisfazem {S_a,S_b} = 2 delta_ab.")

    def _u(self, w, tau):
        nw = _norm(w)
        c = np.cos(nw * tau)
        sc = tau * np.sinc(nw * tau / np.pi)  # sin(|w| tau)/|w|, finito em w = 0
        U = -1j * sc * dot(w, self.mats)
        for i in range(self.dim):
            U[i, i] += c
        return U

    def projectors(self, w):
        """Projetores nas bandas -|w| e +|w|: (1 -+ w.S/|w|)/2."""
        nw = _norm(w)
        X = dot(np.where(nw > 0, w / np.where(nw > 0, nw, 1), 0.0), self.mats)
        E = _eye_field(self.dim, nw.shape)
        return np.array([(E - X) / 2, (E + X) / 2])

    @property
    def eigenvalues(self):
        return np.array([-1.0, 1.0])


# ----------------------------------------------------------------------------------
# 2) Isoespectral (Sylvester / Lagrange)
# ----------------------------------------------------------------------------------
class IsospectralPropagator(BasePropagator):
    r"""Geradores cujo n.S tem o MESMO espectro {lambda_1..lambda_d} para todo versor n.
    Então P(X) = prod_j (X - lambda_j) = 0 com X = w.S/|w| (identidade polinomial que
    generaliza a relação de Clifford) e, pela fórmula de Sylvester,

        U = sum_j e^{-i lambda_j |w| tau} Pi_j(X) = sum_{p=0}^{d-1} c_p(|w| tau) X^p .

    Exemplos: spin-s (lambda = -s..s), alpha-T3 e Lieb (0, +-1), Clifford (+-1).
    """

    name = "isospectral"

    def __init__(self, mats, eigenvalues=None):
        super().__init__(mats)
        lam = direction_spectrum(self.mats) if eigenvalues is None else np.asarray(eigenvalues, float)
        self.eigenvalues = np.sort(lam)
        self.C = lagrange_coefficients(self.eigenvalues)   # (d, d)
        self.degree = len(self.eigenvalues)

    def _powers(self, w):
        nw = _norm(w)
        safe = np.where(nw > 0, nw, 1.0)
        X = dot(np.where(nw > 0, w / safe, 0.0), self.mats)
        pw = [_eye_field(self.dim, nw.shape), X]
        for _ in range(2, self.degree):
            pw.append(matmul(pw[-1], X))
        return nw, pw[: self.degree]

    def _u(self, w, tau):
        nw, pw = self._powers(w)
        theta = nw * tau
        phases = np.exp(-1j * np.multiply.outer(self.eigenvalues, theta))  # (d, *g)
        U = np.zeros_like(pw[0])
        for p in range(self.degree):
            cp = np.tensordot(self.C[:, p], phases, axes=1)
            U += cp * pw[p]
        return U

    def projectors(self, w):
        """Projetores espectrais Pi_j(w), j na ordem crescente de lambda_j."""
        _, pw = self._powers(w)
        return np.array([sum(self.C[j, p] * pw[p] for p in range(self.degree))
                         for j in range(self.degree)])

    def polynomial_coefficients(self, theta):
        """c_p(theta) para inspeção analítica (theta escalar ou array)."""
        phases = np.exp(-1j * np.multiply.outer(self.eigenvalues, np.asarray(theta)))
        return np.tensordot(self.C.T, phases, axes=1)


# ----------------------------------------------------------------------------------
# 3) Spin-s via potência simétrica do rotor de Clifford (Cayley–Klein / bósons de Schwinger)
# ----------------------------------------------------------------------------------
class SpinRotationPropagator(BasePropagator):
    r"""H = w.S com S = matrizes de spin-s. U = exp(-i theta n.S) é a rotação de SU(2) de
    ângulo theta = |w| tau em torno de n, na irrep de spin s. Ela é obtida do rotor de
    Clifford 2x2

        u = cos(theta/2) I - i sin(theta/2) n.sigma = [[a, b], [c, d]]

    pela potência simétrica Sym^{2s}(u) (bósons de Schwinger):

        D_{n1', n1} = sum_{p+q=n1'} C(n1,p) C(n2,q) a^p c^{n1-p} b^q d^{n2-q}
                      * sqrt(n1'! n2'! / (n1! n2!)),   n1 = s+m, n2 = s-m.

    Ou seja: o propagador de qualquer material pseudospin-s é construído a partir do
    propagador "tipo grafeno" com metade do ângulo.
    """

    name = "spin-rotation"

    def __init__(self, s: float):
        self.s = float(s)
        super().__init__(spin_matrices(s))
        two_s = int(round(2 * s))
        self.two_s = two_s
        terms = []  # (linha, coluna, coef, p, n1-p, q, n2-q)
        for n1 in range(two_s + 1):
            n2 = two_s - n1
            col = two_s - n1  # base ordenada m = s, ..., -s  <->  n1 = 2s, ..., 0
            for p in range(n1 + 1):
                for q in range(n2 + 1):
                    n1p = p + q
                    n2p = two_s - n1p
                    row = two_s - n1p
                    coef = comb(n1, p) * comb(n2, q) * sqrt(
                        factorial(n1p) * factorial(n2p) / (factorial(n1) * factorial(n2)))
                    terms.append((row, col, coef, p, n1 - p, q, n2 - q))
        self._terms = terms

    def __call__(self, w, tau, eps0=None):
        w = np.asarray(w, dtype=float)
        if w.shape[0] == 2:  # material 2D: completa com w_z = 0
            w = np.concatenate([w, np.zeros((1,) + w.shape[1:])], axis=0)
        return BasePropagator.__call__(self, w, tau, eps0)

    def hamiltonian(self, w, eps0=None):
        w = np.asarray(w, dtype=float)
        if w.shape[0] == 2:
            w = np.concatenate([w, np.zeros((1,) + w.shape[1:])], axis=0)
        return BasePropagator.hamiltonian(self, w, eps0)

    def spin_half_rotor(self, w, tau):
        """Rotor de Clifford u = exp(-i tau w.sigma/2) (as 4 entradas)."""
        nw = _norm(w)
        half = nw * tau / 2
        c = np.cos(half)
        sn = (tau / 2) * np.sinc(half / np.pi)  # sin(|w| tau / 2)/|w|
        wx, wy, wz = w
        a = c - 1j * sn * wz
        b = -1j * sn * (wx - 1j * wy)
        cc = -1j * sn * (wx + 1j * wy)
        d = c + 1j * sn * wz
        return a, b, cc, d

    def _u(self, w, tau):
        a, b, c, d = self.spin_half_rotor(w, tau)
        n = self.two_s
        pa = [np.ones_like(a)]
        pb, pc, pd = [np.ones_like(a)], [np.ones_like(a)], [np.ones_like(a)]
        for _ in range(n):
            pa.append(pa[-1] * a)
            pb.append(pb[-1] * b)
            pc.append(pc[-1] * c)
            pd.append(pd[-1] * d)
        D = np.zeros((n + 1, n + 1) + a.shape, dtype=complex)
        for row, col, coef, ea, ec, eb, ed in self._terms:
            D[row, col] += coef * pa[ea] * pc[ec] * pb[eb] * pd[ed]
        return D


# ----------------------------------------------------------------------------------
# 4) Genérico (diagonalização)
# ----------------------------------------------------------------------------------
class EighPropagator(BasePropagator):
    """Referência exata para qualquer conjunto de geradores (custo O(N^3) por ponto k)."""

    name = "eigh"

    def _u(self, w, tau):
        return expm_hermitian(dot(w, self.mats), tau)


# ----------------------------------------------------------------------------------
# 5) Bicamada / SU(4) não-Clifford com espectro simétrico {+-E1, +-E2}
# ----------------------------------------------------------------------------------
class BiquadraticPropagator:
    r"""Para H 4x4 (ou 2n x 2n com só dois níveis |E|) com espectro {+-E1, +-E2}:

        H^4 - (E1^2+E2^2) H^2 + E1^2 E2^2 = 0 ,

    e com A(x) = cos(tau sqrt x), B(x) = sin(tau sqrt x)/sqrt x (funções inteiras de x = E^2):

        U = A(x2) - i B(x2) H + (H^2 - x2)[A[x1,x2] - i B[x1,x2] H],

    onde A[x1,x2] é a diferença dividida. E1^2, E2^2 saem de tr H^2 e tr H^4 — nenhuma
    diagonalização. Exemplo: bicamada de grafeno (Bernal) com viés.
    Pontos quase degenerados (E1 ~ E2) são tratados por diagonalização.
    """

    name = "biquadratic"

    def __call__(self, H: np.ndarray, tau: float, check: bool = True, degeneracy_tol: float = 1e-6):
        N = H.shape[0]
        if N != 4:
            raise ValueError("BiquadraticPropagator espera H 4x4 com espectro {+-E1, +-E2}.")
        H2 = matmul(H, H)
        H3 = matmul(H2, H)
        tr = lambda M: sum(M[i, i] for i in range(N))
        tr_prod = lambda A, B: sum(A[i, j] * B[j, i] for i in range(N) for j in range(N))  # tr(AB)
        if check:
            t1, t3 = tr(H), tr(H3)
            scale = np.max(np.abs(tr(H2))) + 1e-300
            if np.max(np.abs(t1)) > 1e-9 * np.sqrt(scale) or np.max(np.abs(t3)) > 1e-9 * scale ** 1.5:
                raise ValueError("Espectro não simétrico (tr H ou tr H^3 != 0).")
        s = np.real(tr(H2)) / 2              # x1 + x2   (tr H^2 = 2(E1^2 + E2^2))
        q = np.real(tr_prod(H2, H2)) / 2     # x1^2 + x2^2
        disc = np.sqrt(np.maximum(2 * q - s * s, 0.0))
        x1 = (s + disc) / 2
        x2 = np.maximum((s - disc) / 2, 0.0)
        E1, E2 = np.sqrt(x1), np.sqrt(x2)
        A1, A2 = np.cos(tau * E1), np.cos(tau * E2)
        B1, B2 = tau * np.sinc(tau * E1 / np.pi), tau * np.sinc(tau * E2 / np.pi)
        # diferença dividida estável de A: -(tau^2/2) sinc(tau(E1+E2)/2) sinc(tau(E1-E2)/2)
        dA = -(tau ** 2 / 2) * np.sinc(tau * (E1 + E2) / (2 * np.pi)) * np.sinc(tau * (E1 - E2) / (2 * np.pi))
        gap = x1 - x2
        near = gap <= degeneracy_tol * (x1 + 1.0 / tau ** 2)
        dB = (B1 - B2) / np.where(near, 1.0, gap)
        # U = A2 - i B2 H + (H^2 - x2)(dA - i dB H)
        #   = (A2 - dA x2) + (-i B2 + i dB x2) H + dA H^2 - i dB H^3
        U = (-1j * (B2 - dB * x2)) * H + dA * H2 - 1j * dB * H3
        for i in range(N):
            U[i, i] += A2 - dA * x2
        if np.any(near):
            Ue = expm_hermitian(H, tau)
            U = np.where(near, Ue, U)
        return U


def make_propagator(mats, kind: str = "auto"):
    """Escolhe automaticamente: Clifford se possível, senão isoespectral, senão eigh."""
    mats = np.asarray(mats, dtype=complex)
    if kind == "clifford" or (kind == "auto" and is_clifford(mats)):
        return CliffordPropagator(mats)
    if kind in ("isospectral", "auto"):
        try:
            return IsospectralPropagator(mats)
        except ValueError:
            if kind == "isospectral":
                raise
    return EighPropagator(mats)
