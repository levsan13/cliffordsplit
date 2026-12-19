r"""Backend de arrays: NumPy (CPU) ou CuPy (GPU).

O pacote escreve as contas com um módulo `xp`, que é `numpy` ou `cupy`, escolhido pelo
tipo dos arrays de entrada (`get_xp`). A grade (`Grid(..., backend="cupy")`) põe X, K e as
FFTs no dispositivo; o resto segue os arrays que recebe.

O CuPy é opcional. Se ele não foi importado, nenhum array pode ser do CuPy, e `get_xp`
devolve `numpy` sem importá-lo: quem só usa CPU não paga o custo da importação.
"""
from __future__ import annotations

import sys

import numpy as np

__all__ = ["get_xp", "get_backend", "backend_name", "to_device", "to_host", "cupy_available"]

BACKENDS = ("numpy", "cupy")


def _cupy():
    """Módulo cupy, importando-o se preciso. Lança ImportError com instrução de instalação."""
    cp = sys.modules.get("cupy")
    if cp is not None:
        return cp
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError("backend 'cupy' requer o CuPy: pip install cupy-cuda12x "
                          "(ou cupy-cuda13x, conforme a versão do CUDA)") from exc
    return cp


def cupy_available() -> bool:
    """True se o CuPy importa e enxerga ao menos uma GPU."""
    try:
        cp = _cupy()
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # ImportError, ou CUDA/driver ausente (CUDARuntimeError)
        return False


def get_xp(*arrays):
    """`cupy` se algum argumento for um array do CuPy, senão `numpy`.

    Aceita escalares, None e listas/tuplas de arrays (como `grid.K`)."""
    cp = sys.modules.get("cupy")
    if cp is None:
        return np
    for a in arrays:
        if isinstance(a, cp.ndarray):
            return cp
        if isinstance(a, (list, tuple)) and get_xp(*a) is cp:
            return cp
    return np


def get_backend(backend):
    """Módulo do backend a partir do nome ('numpy' | 'cupy') ou do próprio módulo."""
    if backend is None or backend is np or backend == "numpy":
        return np
    if backend == "cupy" or getattr(backend, "__name__", None) == "cupy":
        return _cupy()
    raise ValueError(f"backend desconhecido: {backend!r} (use 'numpy' ou 'cupy')")


def backend_name(xp) -> str:
    return "cupy" if getattr(xp, "__name__", "") == "cupy" else "numpy"


def to_device(a, backend="cupy"):
    """Copia `a` para o backend pedido (por padrão, a GPU). Listas e tuplas são
    convertidas elemento a elemento."""
    xp = get_backend(backend)
    if isinstance(a, (list, tuple)):
        return type(a)(to_device(x, xp) for x in a)
    return xp.asarray(a)


def to_host(a):
    """Traz um array do CuPy para a CPU (numpy.ndarray). Qualquer outro objeto volta
    inalterado; listas, tuplas e dicionários são percorridos."""
    cp = sys.modules.get("cupy")
    if cp is not None and isinstance(a, cp.ndarray):
        return a.get()
    if isinstance(a, (list, tuple)):
        return type(a)(to_host(x) for x in a)
    if isinstance(a, dict):
        return {k: to_host(v) for k, v in a.items()}
    return a
