r"""
Campos de calibre para Hamiltonianos de Dirac–Weyl LINEARES em k:

    H = v S.(k + e A(r)) + V(r)    ->    v S.k  (espaço k)   +   v e S.A(r) + V(r)  (espaço real)

O termo de calibre é LOCAL e da forma m(r).S, então o passo de espaço real usa a MESMA
forma fechada (Clifford / Sylvester / Sym^{2s}) do passo cinético. Isso vale para:

* campo magnético real: A igual nos dois vales;
* campo pseudo-magnético de strain: A -> xi A_s (sinal oposto nos vales K e K').

Em grade periódica o fluxo total precisa ser nulo (A periódico). Os construtores abaixo
colocam a compensação longe da região de interesse.

Convenção (hbar = e = 1): B = dA_y/dx - dA_x/dy e [pi_x, pi_y] = -i B, com pi = k + A.
"""
from __future__ import annotations

import numpy as np

from .potentials import AlgebraicPotential
from .backend import get_xp

__all__ = ["magnetic_disk_A", "landau_strip_A", "minimal_coupling", "landau_levels"]


def magnetic_disk_A(X, Y, B0, R1, R2=None, center=(0.0, 0.0)):
    r"""Campo B = B0 uniforme para r < R1 e anel compensador R1 < r < R2 com fluxo oposto
    (fluxo total nulo => A = 0 fora de R2, compatível com a grade periódica).

    A = Phi(r)/(2 pi r^2) (-y, x): dentro do disco é o calibre simétrico B0/2 (-y, x).
    Devolve (A_x, A_y, B)."""
    xp = get_xp(X, Y)
    R2 = 1.5 * R1 if R2 is None else R2
    x, y = X - center[0], Y - center[1]
    r2 = x * x + y * y
    phi = xp.where(r2 < R1 ** 2, np.pi * B0 * r2,
                   xp.where(r2 < R2 ** 2, np.pi * B0 * R1 ** 2 * (R2 ** 2 - r2) / (R2 ** 2 - R1 ** 2), 0.0))
    fac = xp.where(r2 > 0, phi / (2 * np.pi * xp.where(r2 > 0, r2, 1.0)), B0 / 2)
    B = xp.where(r2 < R1 ** 2, B0, xp.where(r2 < R2 ** 2, -B0 * R1 ** 2 / (R2 ** 2 - R1 ** 2), 0.0))
    return -fac * y, fac * x, B


def landau_strip_A(x, B0, x1, x2, comp_width=None):
    r"""Faixa magnética B_z = B0 para x1 < x < x2 no calibre de Landau (A_x = 0):

        A_y(x) = B0 clip(x - x1, 0, W)  -  Phi clip((x - c1)/(c2 - c1), 0, 1),

    com Phi = B0 W. A segunda parte é uma faixa compensadora na borda direita da caixa
    (fluxo -Phi), para que A_y seja periódico. Devolve (A_y, B)."""
    xp = get_xp(x)
    x = xp.asarray(x)
    W = x2 - x1
    cw = W if comp_width is None else comp_width
    c2 = x.max()
    c1 = c2 - cw
    Phi = B0 * W
    Ay = B0 * xp.clip(x - x1, 0, W) - Phi * xp.clip((x - c1) / (c2 - c1), 0, 1)
    B = xp.where((x > x1) & (x < x2), B0, 0.0) - xp.where((x > c1) & (x < c2), Phi / cw, 0.0)
    return Ay, B


def minimal_coupling(kinetic, A, v=1.0, valley=+1, pseudo=False, scalar=None, charge=1.0):
    r"""Potencial de espaço real para H = v S.(k + q A): devolve um AlgebraicPotential com

        m = (xi v q s A_x, v q s A_y, 0, ...),   s = xi se pseudo (strain) senão 1,

    compatível com os materiais do catálogo, em que w(k) = (xi v k_x, v k_y, massa...).
    `scalar` (opcional) é um potencial escalar V(r) somado no mesmo passo.
    Só vale para w(k) linear em k (Dirac–Weyl); para termos k^2 o acoplamento não é local."""
    Ax, Ay = A
    xp = get_xp(Ax, Ay)
    s = valley if pseudo else 1
    n_gen = kinetic.prop.n_gen if hasattr(kinetic, "prop") else 2
    comps = [valley * v * charge * s * xp.asarray(Ax), v * charge * s * xp.asarray(Ay)]
    shape = np.broadcast_shapes(comps[0].shape, comps[1].shape)
    comps = [xp.broadcast_to(c, shape) for c in comps]
    comps += [xp.zeros(shape)] * max(n_gen - 2, 0)   # massa / S_z etc. não acoplam a A
    return AlgebraicPotential(kinetic.prop, xp.stack(comps), v0=scalar)


def landau_levels(mats, B, v=1.0, nmax=200, keep=None):
    r"""Níveis de Landau EXATOS de H = v (S_x pi_x + S_y pi_y) com [pi_x, pi_y] = -iB (B > 0):
    pi_- = sqrt(2B) a, pi_+ = sqrt(2B) a^dagger. Diagonaliza no espaço (pseudospin) x (Fock truncado).
    Serve para qualquer par de geradores (spin-s, alpha-T3, Lieb, ...). Devolve os autovalores
    distintos com |E| <= o maior nível convergido (metade inferior do espectro truncado)."""
    Sx, Sy = np.asarray(mats)[:2]
    N = Sx.shape[0]
    a = np.diag(np.sqrt(np.arange(1, nmax)), 1)
    ad = a.T
    pix = np.sqrt(2 * B) * (a + ad) / 2
    piy = np.sqrt(2 * B) * (ad - a) / (2j)
    H = v * (np.kron(Sx, pix) + np.kron(Sy, piy))
    E = np.linalg.eigvalsh(H)
    Emax = v * np.sqrt(2 * B * nmax / 2) * np.max(np.abs(np.linalg.eigvalsh(Sx)))
    E = E[np.abs(E) < (keep if keep is not None else 0.5 * Emax)]
    out = [E[0]]
    for e in E[1:]:
        if abs(e - out[-1]) > 1e-8:
            out.append(e)
    return np.array(out)
