"""Observáveis para spinores psi com forma (N, *grade)."""
from __future__ import annotations

import numpy as np

__all__ = ["norm", "density", "position", "spin_expectation", "probability_in",
           "band_eig", "band_populations"]


def density(psi):
    return np.sum(np.abs(psi) ** 2, axis=0)


def norm(grid, psi):
    return float(np.sum(np.abs(psi) ** 2) * grid.dV)


def position(grid, psi):
    rho = density(psi)
    n = rho.sum()
    return np.array([float(np.sum(X * rho) / n) for X in grid.X])


def spin_expectation(grid, psi, mats):
    """<psi| M_a |psi> para cada matriz M_a (por exemplo, operadores de velocidade)."""
    out = []
    for M in mats:
        Mpsi = np.tensordot(M, psi, axes=([1], [0]))
        out.append(float(np.real(np.sum(np.conj(psi) * Mpsi)) * grid.dV))
    return np.array(out)


def probability_in(grid, psi, mask):
    return float(np.sum(density(psi) * mask) * grid.dV)


def band_eig(H):
    """Autovalores/autovetores em lote de H (N, N, *grade) -> e (*g, N), V (*g, N, N)."""
    nd = H.ndim - 2
    return np.linalg.eigh(np.moveaxis(H, (0, 1), (nd, nd + 1)))


def band_populations(grid, psi, kinetic, t=0.0, eig=None):
    """Peso de psi em cada banda (ordem crescente de energia)."""
    e, V = band_eig(kinetic.hamiltonian(grid.K, t)) if eig is None else eig
    phi = np.moveaxis(grid.fft(psi), 0, -1)                       # (*g, N)
    amp = np.einsum("...ib,...i->...b", np.conj(V), phi)           # (*g, N)
    pop = np.sum(np.abs(amp) ** 2, axis=tuple(range(amp.ndim - 1)))
    return pop / pop.sum()
