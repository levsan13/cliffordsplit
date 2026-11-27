"""Grade espacial periódica (1D, 2D, ...) e transformadas de Fourier."""
from __future__ import annotations

import numpy as np

__all__ = ["Grid"]


class Grid:
    """Grade retangular periódica centrada em `center`.

    shape   : número de pontos por eixo, p.ex. (512, 512)
    spacing : passo dx por eixo (escalar ou tupla)

    Atributos: x (lista 1D), k (lista 1D, ordem do FFT), X, K (meshgrids 'ij'),
    dV (elemento de volume), axes (eixos espaciais de um spinor (N, *shape)).
    """

    def __init__(self, shape, spacing, center=None):
        self.shape = tuple(int(n) for n in np.atleast_1d(shape))
        self.ndim = len(self.shape)
        sp = np.atleast_1d(spacing).astype(float)
        self.spacing = tuple(np.broadcast_to(sp, (self.ndim,)))
        c = np.zeros(self.ndim) if center is None else np.broadcast_to(np.atleast_1d(center), (self.ndim,))
        self.x = [(np.arange(n) - n // 2) * d + ci for n, d, ci in zip(self.shape, self.spacing, c)]
        self.k = [2 * np.pi * np.fft.fftfreq(n, d) for n, d in zip(self.shape, self.spacing)]
        self.X = np.meshgrid(*self.x, indexing="ij")
        self.K = np.meshgrid(*self.k, indexing="ij")
        self.dV = float(np.prod(self.spacing))
        self.axes = tuple(range(-self.ndim, 0))
        self.size = int(np.prod(self.shape))
        self.L = tuple(n * d for n, d in zip(self.shape, self.spacing))
        self.kmax = tuple(np.pi / d for d in self.spacing)

    def fft(self, psi):
        return np.fft.fftn(psi, axes=self.axes)

    def ifft(self, phi):
        return np.fft.ifftn(phi, axes=self.axes)

    @property
    def extent(self):
        """(xmin, xmax, ymin, ymax) para imshow."""
        ext = []
        for x, d in zip(self.x, self.spacing):
            ext += [x[0] - d / 2, x[-1] + d / 2]
        return tuple(ext)

    def __repr__(self):
        return f"Grid(shape={self.shape}, spacing={self.spacing}, L={self.L})"
