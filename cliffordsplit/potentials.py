r"""Potenciais no espaço real para o passo e^{-i V dt / 2hbar} do split-operator.

ScalarPotential     V(r) I  (barreiras, poços, desordem)
AlgebraicPotential  V(r) = v0(r) + m(r).M  (massa, campo de troca, strain...) exponenciado
                    com a MESMA forma fechada de Clifford / Sylvester usada no espaço k
MatrixPotential     V(r) Hermitiano arbitrário (N, N, *grade) -> diagonalização
"""
from __future__ import annotations

import numpy as np

from .propagators import expm_hermitian

__all__ = ["ScalarPotential", "AlgebraicPotential", "MatrixPotential"]


class ScalarPotential:
    def __init__(self, V, time_dependent=False):
        self.V = V
        self.time_dependent = time_dependent or callable(V)
        self.is_matrix = False

    def values(self, grid, t=0.0):
        return self.V(grid, t) if callable(self.V) else np.asarray(self.V)

    def half_step(self, grid, dt, t=0.0, hbar=1.0):
        return np.exp(-1j * self.values(grid, t) * dt / (2 * hbar))


class AlgebraicPotential:
    def __init__(self, propagator, m, v0=None, time_dependent=False):
        self.prop = propagator
        self.m = m
        self.v0 = v0
        self.time_dependent = time_dependent or callable(m) or callable(v0)
        self.is_matrix = True

    def _fields(self, grid, t):
        m = self.m(grid, t) if callable(self.m) else np.asarray(self.m)
        v0 = None
        if self.v0 is not None:
            v0 = self.v0(grid, t) if callable(self.v0) else np.asarray(self.v0)
        return m, v0

    def half_step(self, grid, dt, t=0.0, hbar=1.0):
        m, v0 = self._fields(grid, t)
        return self.prop(m, dt / (2 * hbar), v0)


class MatrixPotential:
    def __init__(self, V, time_dependent=False):
        self.V = V
        self.time_dependent = time_dependent or callable(V)
        self.is_matrix = True

    def half_step(self, grid, dt, t=0.0, hbar=1.0):
        V = self.V(grid, t) if callable(self.V) else np.asarray(self.V)
        return expm_hermitian(V, dt / (2 * hbar))
