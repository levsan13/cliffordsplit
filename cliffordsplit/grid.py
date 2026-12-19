"""Grade espacial periódica (1D, 2D, ...) e transformadas de Fourier."""
from __future__ import annotations

import numpy as np

from .backend import get_backend, backend_name

__all__ = ["Grid"]


class Grid:
    """Grade retangular periódica centrada em `center`.

    shape   : número de pontos por eixo, p.ex. (512, 512)
    spacing : passo dx por eixo (escalar ou tupla)
    backend : 'numpy' (CPU, padrão) ou 'cupy' (GPU). Com 'cupy', x, k, X, K ficam no
              dispositivo e fft/ifft usam o cuFFT; os spinores devem estar na GPU.

    Atributos: x (lista 1D), k (lista 1D, ordem do FFT), X, K (meshgrids 'ij'),
    dV (elemento de volume), axes (eixos espaciais de um spinor (N, *shape)),
    xp (módulo numpy ou cupy).
    """

    def __init__(self, shape, spacing, center=None, backend="numpy"):
        xp = get_backend(backend)
        self.xp = xp
        self.backend = backend_name(xp)
        self.shape = tuple(int(n) for n in np.atleast_1d(shape))
        self.ndim = len(self.shape)
        sp = np.atleast_1d(spacing).astype(float)
        self.spacing = tuple(np.broadcast_to(sp, (self.ndim,)))
        c = np.zeros(self.ndim) if center is None else np.broadcast_to(np.atleast_1d(center), (self.ndim,))
        # x e k são calculados em NumPy e copiados: CPU e GPU usam exatamente os mesmos valores
        self.x = [xp.asarray((np.arange(n) - n // 2) * d + ci)
                  for n, d, ci in zip(self.shape, self.spacing, c)]
        self.k = [xp.asarray(2 * np.pi * np.fft.fftfreq(n, d)) for n, d in zip(self.shape, self.spacing)]
        self.X = xp.meshgrid(*self.x, indexing="ij")
        self.K = xp.meshgrid(*self.k, indexing="ij")
        self.dV = float(np.prod(self.spacing))
        self.axes = tuple(range(-self.ndim, 0))
        self.size = int(np.prod(self.shape))
        self.L = tuple(n * d for n, d in zip(self.shape, self.spacing))
        self.kmax = tuple(np.pi / d for d in self.spacing)

    def fft(self, psi):
        return self.xp.fft.fftn(psi, axes=self.axes)

    def ifft(self, phi):
        return self.xp.fft.ifftn(phi, axes=self.axes)

    def asarray(self, a, dtype=None):
        """Converte `a` para um array do backend da grade (copia para a GPU se preciso)."""
        return self.xp.asarray(a, dtype=dtype)

    @property
    def extent(self):
        """(xmin, xmax, ymin, ymax) para imshow."""
        ext = []
        for x, d in zip(self.x, self.spacing):
            ext += [float(x[0]) - d / 2, float(x[-1]) + d / 2]
        return tuple(ext)

    def __repr__(self):
        extra = "" if self.backend == "numpy" else f", backend='{self.backend}'"
        return f"Grid(shape={self.shape}, spacing={self.spacing}, L={self.L}{extra})"
