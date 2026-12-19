r"""Split-operator (Strang) para spinores de N componentes:

    psi(t+dt) = e^{-iV dt/2} F^{-1} [ U(k) F [ e^{-iV dt/2} psi(t) ] ] + O(dt^3),

com U(k) = exp(-i dt H_0(k)/hbar) em forma fechada (Clifford, Sylvester, Sym^{2s}...).
Se V = 0 o método é EXATO para qualquer dt (o único erro é o de discretização da grade).
Para H_0 ou V dependentes do tempo usa-se o ponto médio t + dt/2 (continua O(dt^2)).

O backend (NumPy ou CuPy) é o da grade: com Grid(..., backend="cupy"), U(k), e^{-iV dt/2}
e psi ficam na GPU durante toda a evolução.
"""
from __future__ import annotations

import numpy as np

from .propagators import apply
from .potentials import ScalarPotential
from .backend import to_host

__all__ = ["SplitOperator"]


class SplitOperator:
    def __init__(self, grid, kinetic, dt, potential=None, hbar=1.0):
        self.grid = grid
        self.kinetic = kinetic
        self.dt = float(dt)
        self.hbar = float(hbar)
        if potential is not None and not hasattr(potential, "half_step"):
            potential = ScalarPotential(potential)
        self.potential = potential
        self._Uk = None
        self._Vh = None

    # -- operadores (com cache quando estáticos) ----------------------------------
    def kinetic_operator(self, t=0.0):
        if self.kinetic.time_dependent:
            return self.kinetic.propagator(self.grid.K, self.dt, t + self.dt / 2, self.hbar)
        if self._Uk is None:
            self._Uk = self.kinetic.propagator(self.grid.K, self.dt, 0.0, self.hbar)
        return self._Uk

    def potential_half(self, t=0.0):
        if self.potential is None:
            return None
        if self.potential.time_dependent:
            return self.potential.half_step(self.grid, self.dt, t + self.dt / 2, self.hbar)
        if self._Vh is None:
            self._Vh = self.potential.half_step(self.grid, self.dt, 0.0, self.hbar)
        return self._Vh

    @staticmethod
    def _apply_v(Vh, psi):
        if Vh.ndim == psi.ndim - 1:      # escalar
            return Vh * psi
        return apply(Vh, psi)            # matricial (N, N, *grade)

    # -- passo e evolução ----------------------------------------------------------
    def step(self, psi, t=0.0):
        Vh = self.potential_half(t)
        if Vh is not None:
            psi = self._apply_v(Vh, psi)
        phi = self.grid.fft(psi)
        phi = apply(self.kinetic_operator(t), phi)
        psi = self.grid.ifft(phi)
        if Vh is not None:
            psi = self._apply_v(Vh, psi)
        return psi

    def evolve(self, psi0, n_steps, every=1, t0=0.0):
        """Gerador: devolve (t, psi) em t0 e a cada `every` passos. psi fica no backend da
        grade (é copiado para a GPU se a grade for 'cupy')."""
        psi = getattr(self.grid, "xp", np).array(psi0, dtype=complex)
        t = t0
        yield t, psi
        for n in range(1, n_steps + 1):
            psi = self.step(psi, t)
            t = t0 + n * self.dt
            if n % every == 0:
                yield t, psi

    def run(self, psi0, n_steps, observables=None, every=1, t0=0.0, keep=None):
        """Evolui e mede. observables = {nome: f(psi, t)}. keep = lista de instantes
        (índices de amostragem) cujos psi devem ser guardados. Com a grade na GPU,
        psi_final e os psi guardados ficam na GPU (use backend.to_host para trazê-los)."""
        observables = observables or {}
        out = {name: [] for name in observables}
        times, saved = [], {}
        for i, (t, psi) in enumerate(self.evolve(psi0, n_steps, every, t0)):
            times.append(t)
            for name, f in observables.items():
                out[name].append(f(psi, t))
            if keep is not None and i in keep:
                saved[i] = psi.copy()
        out = {k: np.array(to_host(v)) for k, v in out.items()}
        out["t"] = np.array(times)
        out["psi_final"] = psi
        if keep is not None:
            out["saved"] = saved
        return out
