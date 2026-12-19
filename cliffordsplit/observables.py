"""Observáveis para spinores psi com forma (N, *grade).

Rodam no backend de psi (NumPy ou CuPy) e devolvem números da CPU (float ou numpy.ndarray
pequeno): com psi na GPU, só os resultados atravessam o barramento, nunca a grade inteira.
"""
from __future__ import annotations

import numpy as np

from .backend import get_xp, to_host

__all__ = ["norm", "density", "position", "spin_expectation", "probability_in",
           "band_eig", "band_populations"]


def density(psi):
    """Densidade total (grade inteira, no backend de psi)."""
    xp = get_xp(psi)
    return xp.sum(xp.abs(psi) ** 2, axis=0)


def norm(grid, psi):
    xp = get_xp(psi)
    return float(xp.sum(xp.abs(psi) ** 2) * grid.dV)


def position(grid, psi):
    xp = get_xp(psi)
    rho = density(psi)
    n = rho.sum()
    return np.array([float(xp.sum(X * rho) / n) for X in grid.X])


def spin_expectation(grid, psi, mats):
    """<psi| M_a |psi> para cada matriz M_a (por exemplo, operadores de velocidade)."""
    xp = get_xp(psi)
    out = []
    for M in mats:
        Mpsi = xp.tensordot(xp.asarray(M), psi, axes=([1], [0]))
        out.append(float(xp.real(xp.sum(xp.conj(psi) * Mpsi)) * grid.dV))
    return np.array(out)


def probability_in(grid, psi, mask):
    """Probabilidade na região `mask`. Com psi na GPU, guarde a máscara na GPU também
    (p.ex. construída a partir de grid.X), para não copiá-la a cada chamada."""
    xp = get_xp(psi)
    return float(xp.sum(density(psi) * xp.asarray(mask)) * grid.dV)


def band_eig(H):
    """Autovalores/autovetores em lote de H (N, N, *grade) -> e (*g, N), V (*g, N, N)."""
    xp = get_xp(H)
    nd = H.ndim - 2
    return xp.linalg.eigh(xp.moveaxis(H, (0, 1), (nd, nd + 1)))


def band_populations(grid, psi, kinetic, t=0.0, eig=None):
    """Peso de psi em cada banda (ordem crescente de energia)."""
    xp = get_xp(psi)
    e, V = band_eig(kinetic.hamiltonian(grid.K, t)) if eig is None else eig
    phi = xp.moveaxis(grid.fft(psi), 0, -1)                       # (*g, N)
    amp = xp.einsum("...ib,...i->...b", xp.conj(V), phi)           # (*g, N)
    pop = xp.sum(xp.abs(amp) ** 2, axis=tuple(range(amp.ndim - 1)))
    return to_host(pop / pop.sum())
