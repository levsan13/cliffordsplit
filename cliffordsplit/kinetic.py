r"""Termo cinético H_0(k, t) no espaço de momentos.

AlgebraicKinetic : H_0 = eps0(k,t) I + w(k,t).S   (usa um propagador de forma fechada)
MatrixKinetic    : H_0(k,t) dado diretamente como matriz (N, N, *grade)
"""
from __future__ import annotations

import numpy as np

from .propagators import BiquadraticPropagator, expm_hermitian

__all__ = ["AlgebraicKinetic", "MatrixKinetic"]


class AlgebraicKinetic:
    """H_0(k,t) = eps0(k,t) + w(k,t).S.

    propagator     : instância de CliffordPropagator / IsospectralPropagator / ...
    w(K, t)        : função que recebe a lista de meshgrids K=[kx, ky, ...] e o tempo,
                     devolvendo array (n_geradores, *grade)
    eps0(K, t)     : parte escalar (opcional)
    time_dependent : True se w ou eps0 dependem de t (p.ex. k -> k + eA(t))
    """

    def __init__(self, propagator, w, eps0=None, time_dependent=False, name=""):
        self.prop = propagator
        self.w = w
        self.eps0 = eps0
        self.time_dependent = time_dependent
        self.name = name or propagator.name
        self.dim = propagator.dim
        self.mats = propagator.mats

    def propagator(self, K, dt, t=0.0, hbar=1.0):
        e = None if self.eps0 is None else self.eps0(K, t)
        return self.prop(self.w(K, t), dt / hbar, e)

    def hamiltonian(self, K, t=0.0):
        e = None if self.eps0 is None else self.eps0(K, t)
        return self.prop.hamiltonian(self.w(K, t), e)

    def with_propagator(self, propagator):
        """Mesmo Hamiltoniano, outro método de exponenciação (para comparar)."""
        return AlgebraicKinetic(propagator, self.w, self.eps0, self.time_dependent, self.name)

    def __repr__(self):
        return f"AlgebraicKinetic({self.name}, N={self.dim}, metodo={self.prop.name})"


class MatrixKinetic:
    """H_0(k,t) fornecido como matriz. method = 'eigh' ou 'biquadratic'."""

    def __init__(self, h, dim, method="eigh", time_dependent=False, name=""):
        self.h = h
        self.dim = dim
        self.method = method
        self.time_dependent = time_dependent
        self.name = name or "matrix"
        self._bq = BiquadraticPropagator()

    def propagator(self, K, dt, t=0.0, hbar=1.0):
        H = self.h(K, t)
        if self.method == "biquadratic":
            return self._bq(H, dt / hbar)
        return expm_hermitian(H, dt / hbar)

    def hamiltonian(self, K, t=0.0):
        return self.h(K, t)

    def __repr__(self):
        return f"MatrixKinetic({self.name}, N={self.dim}, metodo={self.method})"
