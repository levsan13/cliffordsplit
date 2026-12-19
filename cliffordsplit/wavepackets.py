"""Pacotes de onda iniciais."""
from __future__ import annotations

import numpy as np

from .observables import norm, band_eig

__all__ = ["gaussian", "band_packet", "gaussian_envelope"]


def gaussian_envelope(grid, center, width, k0):
    center = np.broadcast_to(np.atleast_1d(center), (grid.ndim,))
    width = np.broadcast_to(np.atleast_1d(width), (grid.ndim,))
    k0 = np.broadcast_to(np.atleast_1d(k0), (grid.ndim,))
    xp = getattr(grid, "xp", np)
    arg = xp.zeros(grid.shape, dtype=complex)
    for X, c, w, k in zip(grid.X, center, width, k0):
        arg += -((X - c) ** 2) / (2 * w ** 2) + 1j * k * X
    return xp.exp(arg)


def gaussian(grid, center, width, k0, spinor):
    """psi_j(r) = chi_j exp(-(r-r0)^2/2 sigma^2 + i k0.r), normalizado."""
    chi = np.asarray(spinor, dtype=complex)
    chi = chi / np.linalg.norm(chi)
    env = gaussian_envelope(grid, center, width, k0)
    psi = getattr(grid, "xp", np).asarray(chi).reshape((-1,) + (1,) * grid.ndim) * env
    return psi / np.sqrt(norm(grid, psi))


def band_packet(grid, kinetic, center, width, k0, bands, t=0.0):
    """Pacote gaussiano projetado na(s) banda(s) `bands` (índices em ordem crescente de
    energia) em cada k: phi(k) = A(k) P_b(k) chi_0, com chi_0 autovetor em k0 (gauge suave)."""
    xp = getattr(grid, "xp", np)
    bands = np.atleast_1d(bands)
    env = gaussian_envelope(grid, center, width, k0)
    A = grid.fft(env)
    e, V = band_eig(kinetic.hamiltonian(grid.K, t))          # V: (*g, N, N)
    # autovetor em k0
    k0v = np.broadcast_to(np.atleast_1d(k0), (grid.ndim,))
    K0 = [np.array([[kk]]) if grid.ndim == 2 else np.array([kk]) for kk in k0v]
    _, V0 = band_eig(kinetic.hamiltonian(K0, t))             # em k0: sempre na CPU
    chi0 = xp.asarray(V0.reshape(-1, V0.shape[-2], V0.shape[-1])[0][:, bands[0]])
    # projetor P_b(k) chi0
    Vb = V[..., :, xp.asarray(bands)]                        # (*g, N, nb)
    coef = xp.einsum("...ib,i->...b", xp.conj(Vb), chi0)      # (*g, nb)
    phi = xp.einsum("...ib,...b->...i", Vb, coef)             # (*g, N)
    phi = xp.moveaxis(phi, -1, 0) * A
    psi = grid.ifft(phi)
    return psi / np.sqrt(norm(grid, psi))
