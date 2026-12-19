r"""Catálogo de Hamiltonianos tipo Dirac–Weyl (unidades livres: hbar = 1 por padrão;
v em unidades de energia x comprimento, k em 1/comprimento).

Pseudospin 1/2 (Clifford 2x2) ... graphene
Pseudospin 1 (cúbico / DKP)  .... dice, alpha_t3, lieb, spin_weyl(1)
Pseudospin 3/2 (quártico) ....... spin_weyl(1.5)   (Rarita–Schwinger–Weyl)
SU(4) Clifford 4x4 .............. bhz, luttinger_2d, dirac_4x4
SU(4) não-Clifford .............. bilayer_graphene  (espectro +-E1, +-E2)
"""
from __future__ import annotations

import numpy as np

from .algebras import (pauli, spin_matrices, alpha_t3_matrices, lieb_matrices,
                       luttinger_gammas, bhz_gammas, gamma_matrices)
from .propagators import (CliffordPropagator, IsospectralPropagator, SpinRotationPropagator,
                          EighPropagator)
from .kinetic import AlgebraicKinetic, MatrixKinetic
from .backend import get_xp

__all__ = ["graphene", "alpha_t3", "dice", "lieb", "spin_weyl", "bhz", "luttinger_2d",
           "dirac_4x4", "bilayer_graphene", "choose_propagator"]


def choose_propagator(mats, method):
    if method == "clifford":
        return CliffordPropagator(mats)
    if method == "isospectral":
        return IsospectralPropagator(mats)
    if method == "eigh":
        return EighPropagator(mats)
    raise ValueError(f"método desconhecido: {method}")


def _ones(K):
    return get_xp(K).ones_like(K[0])


def _stack(K, comps):
    """Empilha as componentes de w(k) no backend de K (NumPy ou CuPy)."""
    return get_xp(K).stack(comps)


def graphene(v=1.0, valley=+1, mass=0.0, method="clifford"):
    r"""H = v(xi k_x sigma_x + k_y sigma_y) + Delta sigma_z.

    method: 'clifford' (fórmula de Euler), 'isospectral', 'eigh' ou 'spin-rotation'
    (este último usa S = sigma/2, logo w -> 2w; serve para mostrar a equivalência)."""
    mats = pauli()
    if method == "spin-rotation":
        prop = SpinRotationPropagator(0.5)
        w = lambda K, t=0.0: _stack(K, [2 * valley * v * K[0], 2 * v * K[1], 2 * mass * _ones(K)])
        return AlgebraicKinetic(prop, w, name="grafeno")
    prop = choose_propagator(mats, method)
    w = lambda K, t=0.0: _stack(K, [valley * v * K[0], v * K[1], mass * _ones(K)])
    return AlgebraicKinetic(prop, w, name="grafeno")


def alpha_t3(alpha, v=1.0, valley=+1, method="isospectral"):
    r"""Modelo alpha-T3: H = v(xi k_x S_x(alpha) + k_y S_y(alpha)), espectro 0, +-v|k|."""
    mats = alpha_t3_matrices(alpha)
    prop = choose_propagator(mats, method)
    w = lambda K, t=0.0: _stack(K, [valley * v * K[0], v * K[1]])
    return AlgebraicKinetic(prop, w, name=f"alpha-T3 (alpha={alpha:g})")


def dice(v=1.0, valley=+1, method="isospectral"):
    """Rede dice = alpha-T3 com alpha = 1 = Weyl de spin-1."""
    k = alpha_t3(1.0, v, valley, method)
    k.name = "dice (spin-1)"
    return k


def lieb(v=1.0, method="isospectral"):
    mats = lieb_matrices()
    prop = choose_propagator(mats, method)
    w = lambda K, t=0.0: _stack(K, [v * K[0], v * K[1]])
    return AlgebraicKinetic(prop, w, name="Lieb")


def spin_weyl(s, v=1.0, mass=0.0, method="isospectral"):
    r"""Weyl de pseudospin-s em 2D: H = v (k_x S_x + k_y S_y) + m S_z, S = spin-s.
    Bandas E_m = m sqrt(v^2 k^2 + m_z^2), m = -s..s (2s+1 bandas; banda plana se s inteiro).

    method: 'isospectral' (Sylvester), 'spin-rotation' (potência simétrica de Clifford) ou 'eigh'."""
    mats = spin_matrices(s)
    if method == "spin-rotation":
        prop = SpinRotationPropagator(s)
    else:
        prop = choose_propagator(mats, method)
    w = lambda K, t=0.0: _stack(K, [v * K[0], v * K[1], mass * _ones(K)])
    return AlgebraicKinetic(prop, w, name=f"Weyl spin-{s:g}")


def bhz(A=1.0, B=0.0, C=0.0, D=0.0, M=0.5, method="clifford"):
    r"""BHZ (poço de HgTe) na forma de Clifford 4x4 (SU(4)):
    H = C - D k^2 + A k_x G1 + A k_y G2 + (M - B k^2) G3."""
    mats = bhz_gammas()
    prop = choose_propagator(mats, method)
    w = lambda K, t=0.0: _stack(K, [A * K[0], A * K[1], M - B * (K[0] ** 2 + K[1] ** 2)])
    eps0 = lambda K, t=0.0: C - D * (K[0] ** 2 + K[1] ** 2)
    return AlgebraicKinetic(prop, w, eps0=eps0, name="BHZ")


def luttinger_2d(gamma1=1.0, gamma2=0.3, method="clifford"):
    r"""Luttinger (aprox. esférica, k_z = 0): H = (g1 + 5 g2/2) k^2 - 2 g2 (k.S)^2, S spin-3/2.
    Usando (k.S)^2 = 5k^2/4 + d.Gamma (quadrupolos), vira Clifford em (G3, G4, G5):
    H = g1 k^2 - 2 g2 [sqrt3 kx ky G3 + (sqrt3/2)(kx^2-ky^2) G4 - (k^2/2) G5]."""
    G = luttinger_gammas()
    mats = G[2:5]
    prop = choose_propagator(mats, method)
    r3 = np.sqrt(3.0)

    def w(K, t=0.0):
        kx, ky = K[0], K[1]
        return -2 * gamma2 * _stack(K, [r3 * kx * ky, (r3 / 2) * (kx ** 2 - ky ** 2), -(kx ** 2 + ky ** 2) / 2])

    eps0 = lambda K, t=0.0: gamma1 * (K[0] ** 2 + K[1] ** 2)
    return AlgebraicKinetic(prop, w, eps0=eps0, name="Luttinger 2D")


def dirac_4x4(v=1.0, masses=(0.0, 0.0, 0.0), method="clifford"):
    r"""Dirac 4x4 genérico com as cinco Gamma de Cl(5): H = v(kx G1 + ky G2) + m3 G3 + m4 G4 + m5 G5."""
    mats = gamma_matrices(5)
    prop = choose_propagator(mats, method)
    m3, m4, m5 = masses
    w = lambda K, t=0.0: _stack(K, [v * K[0], v * K[1], m3 * _ones(K), m4 * _ones(K), m5 * _ones(K)])
    return AlgebraicKinetic(prop, w, name="Dirac 4x4")


def bilayer_graphene(v=1.0, t_perp=0.4, U=0.0, valley=+1, method="biquadratic"):
    r"""Bicamada de grafeno (empilhamento Bernal), base (A1, B1, A2, B2), dímero B1–A2:

        H = [[ U/2, v pi*,  0,    0   ],
             [ v pi, U/2,  t_perp, 0   ],
             [ 0,   t_perp, -U/2, v pi*],
             [ 0,    0,    v pi, -U/2 ]],   pi = xi k_x + i k_y.

    Espectro {+-E1, +-E2} (não-Clifford): usa a fórmula biquadrática."""

    def h(K, t=0.0):
        xp = get_xp(K)
        pi = v * (valley * K[0] + 1j * K[1])
        z = xp.zeros_like(pi)
        o = xp.ones_like(K[0])
        rows = [
            [U / 2 * o, xp.conj(pi), z, z],
            [pi, U / 2 * o, t_perp * o, z],
            [z, t_perp * o, -U / 2 * o, xp.conj(pi)],
            [z, z, pi, -U / 2 * o],
        ]
        H = xp.stack([xp.stack(r) for r in rows]).astype(complex, copy=False)
        return H

    return MatrixKinetic(h, 4, method=method, name="bicamada")
