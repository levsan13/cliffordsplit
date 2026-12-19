r"""
Conjuntos de matrizes geradoras S = (S_1, ..., S_n) e verificação das identidades
algébricas que permitem escrever exp(-i tau w.S) em forma fechada.

Hierarquia usada no projeto
---------------------------
* Clifford:      {S_a, S_b} = 2 delta_ab I          <=>  (n.S)^2 = I
* DKP / spin-1:  S_a S_b S_c + S_c S_b S_a = delta_ab S_c + delta_bc S_a
                                                    ==>  (n.S)^3 = n.S
* spin-s:        prod_{m=-s}^{s} (n.S - m) = 0       (identidade polinomial de grau 2s+1)
* isoespectral:  o espectro de n.S é o mesmo para todo versor n do span
                 (inclui as três acima e o modelo alpha-T3, que NÃO é SU(2)).

Todas as matrizes são numpy arrays complexos com forma (n_geradores, N, N).
"""
from __future__ import annotations

import numpy as np
from math import sqrt

from .backend import get_xp

__all__ = [
    "pauli", "spin_matrices", "gamma_matrices", "alpha_t3_matrices", "lieb_matrices",
    "luttinger_gammas", "bhz_gammas", "dot", "anticommutator", "commutator",
    "is_clifford", "dkp_residual", "direction_spectrum", "minimal_polynomial",
    "polynomial_identity_residual", "lagrange_coefficients",
]


# ----------------------------------------------------------------------------------
# Construtores de geradores
# ----------------------------------------------------------------------------------
def pauli() -> np.ndarray:
    """(sigma_x, sigma_y, sigma_z)."""
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return np.array([sx, sy, sz])


def spin_matrices(s: float) -> np.ndarray:
    """Matrizes de spin-s (convenção de Condon–Shortley), base |s,m>, m = s, s-1, ..., -s.

    Retorna array (3, 2s+1, 2s+1) com (S_x, S_y, S_z). Satisfazem a álgebra de Lie
    [S_i, S_j] = i eps_ijk S_k, mas só formam uma álgebra de Clifford para s = 1/2
    (e mesmo assim com normalização (2S_i)^2 = I).
    """
    d = int(round(2 * s)) + 1
    if abs((d - 1) / 2 - s) > 1e-12:
        raise ValueError("s deve ser inteiro ou semi-inteiro")
    m = s - np.arange(d)
    sp = np.zeros((d, d), dtype=complex)
    for i in range(1, d):  # S+ |m_i> = sqrt(s(s+1) - m_i(m_i+1)) |m_i + 1> ; |m_i+1> = índice i-1
        sp[i - 1, i] = sqrt(s * (s + 1) - m[i] * (m[i] + 1))
    sx = (sp + sp.conj().T) / 2
    sy = (sp - sp.conj().T) / (2j)
    sz = np.diag(m).astype(complex)
    return np.array([sx, sy, sz])


def gamma_matrices(n: int) -> np.ndarray:
    """n geradores Hermitianos da álgebra de Clifford Cl(n) (construção de Brauer–Weyl /
    Jordan–Wigner), dimensão 2^floor(n/2):

        Gamma_{2j-1} = Z x ... x Z x X x I x ... x I
        Gamma_{2j}   = Z x ... x Z x Y x I x ... x I
        Gamma_{2m+1} = Z x ... x Z      (se n for ímpar)

    n=3 -> matrizes de Pauli; n=5 -> as cinco matrizes Gamma 4x4 de SO(5) contidas em SU(4).
    """
    X, Y, Z = pauli()
    I2 = np.eye(2, dtype=complex)
    m = n // 2
    if m == 0:
        return np.ones((n, 1, 1), dtype=complex)

    def kron_list(ops):
        out = np.ones((1, 1), dtype=complex)
        for op in ops:
            out = np.kron(out, op)
        return out

    gams = []
    for j in range(m):
        pre = [Z] * j
        post = [I2] * (m - j - 1)
        gams.append(kron_list(pre + [X] + post))
        gams.append(kron_list(pre + [Y] + post))
    if n % 2 == 1:
        gams.append(kron_list([Z] * m))
    return np.array(gams[:n])


def alpha_t3_matrices(alpha: float) -> np.ndarray:
    r"""Geradores (S_x(alpha), S_y(alpha)) do modelo alpha-T3 (Raoux et al., PRL 112, 026402):

        H = v (k_x S_x + k_y S_y) = [[0, f cos(phi), 0], [f* cos(phi), 0, f sin(phi)], [0, f* sin(phi), 0]]

    com f = v(k_x - i k_y) e tan(phi) = alpha. alpha = 0: grafeno + sítio desacoplado;
    alpha = 1: rede dice (spin-1). Para todo alpha vale (n.S)^3 = n.S (espectro 0, +-1),
    mas S_x, S_y só fecham SU(2) em alpha = 1.
    """
    phi = np.arctan(alpha)
    c, s = np.cos(phi), np.sin(phi)
    sx = np.array([[0, c, 0], [c, 0, s], [0, s, 0]], dtype=complex)
    sy = np.array([[0, -1j * c, 0], [1j * c, 0, -1j * s], [0, 1j * s, 0]], dtype=complex)
    return np.array([sx, sy])


def lieb_matrices() -> np.ndarray:
    """Hamiltoniano linearizado da rede de Lieb no ponto M: H = q_x L_x + q_y L_y,
    L_x = |1><2| + |2><1|, L_y = |1><3| + |3><1| (sítio 1 = canto, 2 e 3 = arestas).
    Espectro 0, +-|q| (classe cúbica, unitariamente equivalente ao spin-1)."""
    lx = np.zeros((3, 3), dtype=complex)
    ly = np.zeros((3, 3), dtype=complex)
    lx[0, 1] = lx[1, 0] = 1
    ly[0, 2] = ly[2, 0] = 1
    return np.array([lx, ly])


def luttinger_gammas() -> np.ndarray:
    r"""As cinco matrizes Gamma 4x4 construídas com bilineares de spin-3/2
    (Murakami, Nagaosa, Zhang, PRB 69, 235206 (2004)):

        G1 = {S_y,S_z}/sqrt3, G2 = {S_z,S_x}/sqrt3, G3 = {S_x,S_y}/sqrt3,
        G4 = (S_x^2 - S_y^2)/sqrt3, G5 = S_z^2 - 5/4.

    Elas anticomutam: {G_a, G_b} = 2 delta_ab. Assim, um Hamiltoniano QUADRÁTICO em S
    (Luttinger) é de Clifford, enquanto o LINEAR (Rarita–Schwinger–Weyl, H = k.S) não é.
    """
    sx, sy, sz = spin_matrices(1.5)
    r3 = sqrt(3.0)
    g1 = (sy @ sz + sz @ sy) / r3
    g2 = (sz @ sx + sx @ sz) / r3
    g3 = (sx @ sy + sy @ sx) / r3
    g4 = (sx @ sx - sy @ sy) / r3
    g5 = sz @ sz - 1.25 * np.eye(4)
    return np.array([g1, g2, g3, g4, g5])


def bhz_gammas() -> np.ndarray:
    """Matrizes do modelo BHZ (Bernevig–Hughes–Zhang) na forma de Clifford 4x4:
    H = eps(k) + A k_x G1 + A k_y G2 + M(k) G3, com G1 = sigma_x (x) s_z,
    G2 = -sigma_y (x) s_0, G3 = sigma_z (x) s_0 (sigma: orbital, s: spin)."""
    sx, sy, sz = pauli()
    s0 = np.eye(2, dtype=complex)
    return np.array([np.kron(sx, sz), -np.kron(sy, s0), np.kron(sz, s0)])


# ----------------------------------------------------------------------------------
# Utilitários
# ----------------------------------------------------------------------------------
def dot(w: np.ndarray, mats: np.ndarray) -> np.ndarray:
    """w.S para w com forma (n, *grade) -> array (N, N, *grade). Roda no backend de w
    (NumPy ou CuPy); as matrizes são copiadas para lá se preciso."""
    xp = get_xp(w, mats)
    w = xp.asarray(w)
    return xp.tensordot(xp.asarray(mats), w, axes=([0], [0]))


def anticommutator(a, b):
    return a @ b + b @ a


def commutator(a, b):
    return a @ b - b @ a


def is_clifford(mats: np.ndarray, tol: float = 1e-12) -> bool:
    """Testa {S_a, S_b} = 2 delta_ab I."""
    n, d, _ = mats.shape
    eye = np.eye(d)
    for a in range(n):
        for b in range(n):
            target = 2 * eye if a == b else 0 * eye
            if np.max(np.abs(anticommutator(mats[a], mats[b]) - target)) > tol:
                return False
    return True


def dkp_residual(mats: np.ndarray) -> float:
    """max | b_a b_b b_c + b_c b_b b_a - delta_ab b_c - delta_bc b_a | (álgebra de
    Duffin–Kemmer–Petiau euclidiana)."""
    n = mats.shape[0]
    res = 0.0
    for a in range(n):
        for b in range(n):
            for c in range(n):
                lhs = mats[a] @ mats[b] @ mats[c] + mats[c] @ mats[b] @ mats[a]
                rhs = (a == b) * mats[c] + (b == c) * mats[a]
                res = max(res, float(np.max(np.abs(lhs - rhs))))
    return res


def direction_spectrum(mats: np.ndarray, n_samples: int = 64, tol: float = 1e-9,
                       rng: np.random.Generator | None = None) -> np.ndarray:
    """Autovalores DISTINTOS de n.S, verificando que não dependem do versor n.

    Lança ValueError se o conjunto não for isoespectral (então não existe forma
    fechada polinomial com coeficientes que dependam só de |w|)."""
    rng = np.random.default_rng(1234) if rng is None else rng
    n = mats.shape[0]
    ref = None
    for _ in range(n_samples):
        v = rng.normal(size=n)
        v /= np.linalg.norm(v)
        ev = np.linalg.eigvalsh(np.tensordot(v, mats, axes=1))
        if ref is None:
            ref = ev
        elif np.max(np.abs(ev - ref)) > tol:
            raise ValueError("Geradores não isoespectrais: o espectro de n.S depende de n. "
                             "Use EighPropagator (diagonalização) ou um propagador matricial.")
    # agrupa autovalores degenerados
    distinct = [ref[0]]
    for e in ref[1:]:
        if abs(e - distinct[-1]) > 1e-7:
            distinct.append(e)
    distinct = np.array(distinct)
    # limpa ruído de arredondamento em autovalores inteiros/semi-inteiros (0, +-1/2, +-1, ...)
    snap = np.abs(2 * distinct - np.round(2 * distinct)) < 1e-9
    return np.where(snap, np.round(2 * distinct) / 2, distinct)


def minimal_polynomial(eigs) -> np.ndarray:
    """Coeficientes (ordem crescente) de P(X) = prod_j (X - lambda_j)."""
    return np.poly(np.asarray(eigs, dtype=float))[::-1].real


def polynomial_identity_residual(mats: np.ndarray, eigs, n_samples: int = 32,
                                 rng: np.random.Generator | None = None) -> float:
    """max || prod_j (w.S - lambda_j |w|) || para vetores w aleatórios (não unitários).
    Zero <=> a identidade polinomial homogênea vale (forma polarizada da álgebra)."""
    rng = np.random.default_rng(99) if rng is None else rng
    n, d, _ = mats.shape
    res = 0.0
    for _ in range(n_samples):
        w = rng.normal(size=n) * rng.uniform(0.1, 3)
        H = np.tensordot(w, mats, axes=1)
        nw = np.linalg.norm(w)
        P = np.eye(d, dtype=complex)
        for lam in eigs:
            P = P @ (H - lam * nw * np.eye(d))
        res = max(res, float(np.max(np.abs(P))) / max(nw, 1.0) ** len(eigs))
    return res


def lagrange_coefficients(eigs) -> np.ndarray:
    r"""Matriz C (d x d) tal que o projetor espectral de Sylvester

        Pi_j(X) = prod_{l != j} (X - lambda_l)/(lambda_j - lambda_l) = sum_p C[j, p] X^p .

    Com ela: exp(-i theta X) = sum_p [ sum_j e^{-i lambda_j theta} C[j,p] ] X^p.
    """
    eigs = np.asarray(eigs, dtype=float)
    d = len(eigs)
    C = np.zeros((d, d))
    for j in range(d):
        others = np.delete(eigs, j)
        num = np.poly(others)[::-1].real if d > 1 else np.array([1.0])
        den = np.prod(eigs[j] - others) if d > 1 else 1.0
        C[j, :] = num / den
    return C
