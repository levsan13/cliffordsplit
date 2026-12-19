r"""Tempo por passo do split-operator (linha de base para o porte em GPU).

Para cada material e cada grade mede o passo de Strang

    e^{-iV dt/2} -> FFT -> U(k) phi -> IFFT -> e^{-iV dt/2}

com U(k) já em cache (montado uma vez, fora da média). Registra a média, o desvio e o
mínimo de `--steps` passos, depois de `--warmup` passos de aquecimento, além do tempo de
montagem de U(k) e de uma decomposição aproximada do passo (FFT + IFFT e `apply`).

Duas FFTs de CPU são medidas:
  numpy : numpy.fft (pocketfft), que roda numa thread só;
  scipy : scipy.fft com workers=-1 (todas as threads lógicas). É a linha de base justa
          para comparar com a GPU. O resto do passo (`apply`, potencial) é NumPy puro,
          também numa thread só.

Com `--backend cupy` o mesmo passo roda na GPU (Grid(..., backend="cupy"), cuFFT), com
sincronização do dispositivo antes de ler cada tempo; nenhuma cópia CPU <-> GPU entra na
média. Casos que não cabem na memória da GPU são registrados com "erro".

Uso:
    python bench/bench_step.py                          # tudo, grava results/bench_cpu.json
    python bench/bench_step.py --sizes 512 --steps 10   # rodada curta
    python bench/bench_step.py --materials grafeno dice --fft scipy
    python bench/bench_step.py --backend cupy           # GPU, grava results/bench_gpu.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cliffordsplit as cs  # noqa: E402
from cliffordsplit import materials as mat  # noqa: E402

try:
    import scipy
    import scipy.fft as sfft
except ImportError:  # a linha de base multithread é pulada sem SciPy
    scipy = sfft = None

try:  # console do Windows (cp1252)
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Mesmos parâmetros de examples/01_validacao_propagadores.py.
MATERIALS = {
    "grafeno": ("clifford", lambda: mat.graphene()),
    "dice": ("isospectral", lambda: mat.dice()),
    "bhz": ("clifford", lambda: mat.bhz(A=1, B=0.3, D=0.1, M=0.2)),
    "spin-3/2-sym3": ("spin-rotation", lambda: mat.spin_weyl(1.5, mass=0.1, method="spin-rotation")),
    "bicamada": ("biquadratic", lambda: mat.bilayer_graphene(U=0.2)),
}

DX = 0.4      # passo da grade
DT = 0.05     # passo de tempo
V0 = 0.5      # altura do potencial gaussiano escalar (variante "com potencial")


class ScipyFFTGrid(cs.Grid):
    """Grade cujas FFTs usam scipy.fft com todas as threads (workers=-1)."""

    def fft(self, psi):
        return sfft.fftn(psi, axes=self.axes, workers=-1)

    def ifft(self, phi):
        return sfft.ifftn(phi, axes=self.axes, workers=-1)


# ----------------------------------------------------------------------------------
# metadados da máquina
# ----------------------------------------------------------------------------------
def _cpu_name():
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                           text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or None


def _physical_cores():
    try:
        import psutil
        return psutil.cpu_count(logical=False)
    except ImportError:
        pass
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                text=True, timeout=30)
            return int(out.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    if sys.platform.startswith("linux"):
        try:
            cores = set()
            phys = core = None
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("physical id"):
                        phys = line.split(":")[1].strip()
                    elif line.startswith("core id"):
                        core = line.split(":")[1].strip()
                        cores.add((phys, core))
            return len(cores) or None
        except OSError:
            return None
    return None


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def gpu_info():
    import cupy as cp
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    name = props["name"]
    return {
        "gpu": name.decode() if isinstance(name, bytes) else name,
        "memoria_gpu_GB": round(props["totalGlobalMem"] / 2 ** 30, 2),
        "capacidade_computacional": f"{props['major']}.{props['minor']}",
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        "cupy": cp.__version__,
    }


def machine_info(note=None, backend="numpy"):
    info = {
        "data": _dt.datetime.now().isoformat(timespec="seconds"),
        "cpu": _cpu_name(),
        "nucleos_fisicos": _physical_cores(),
        "threads_logicas": os.cpu_count(),
        "threads_numpy_fft": 1,
        "threads_scipy_fft": os.cpu_count() if sfft is not None else None,
        "sistema": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__ if scipy is not None else None,
        "cliffordsplit": cs.__version__,
        "commit": _git_commit(),
        "variaveis_de_threads": {k: os.environ[k] for k in
                                 ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
                                 if k in os.environ},
    }
    if backend == "cupy":
        info.update(gpu_info())
    if note:
        info["nota"] = note
    return info


# ----------------------------------------------------------------------------------
# medição
# ----------------------------------------------------------------------------------
def gaussian_potential(grid):
    r2 = sum(X ** 2 for X in grid.X)
    s = grid.L[0] / 8
    return V0 * grid.xp.exp(-r2 / (2 * s ** 2))


def initial_state(grid, N):
    L = grid.L[0]
    return cs.wavepackets.gaussian(grid, center=(-L / 4, 0.0), width=L / 16, k0=(1.0, 0.0),
                                   spinor=np.ones(N))


def _no_sync():
    pass


def _is_oom(exc):
    """Falta de memória na CPU (MemoryError) ou na GPU (OutOfMemoryError do CuPy, que é um
    MemoryError, ou CUFFT_ALLOC_FAILED do cuFFT)."""
    msg = str(exc)
    return isinstance(exc, MemoryError) or "ALLOC_FAILED" in msg or "out of memory" in msg.lower()


def time_steps(so, psi, n_warmup, n_steps, sync=_no_sync):
    for _ in range(n_warmup):
        psi = so.step(psi)
    sync()
    times = np.empty(n_steps)
    for i in range(n_steps):
        t0 = time.perf_counter()
        psi = so.step(psi)
        sync()
        times[i] = time.perf_counter() - t0
    return times, psi


def time_parts(so, psi, reps, sync=_no_sync):
    """Tempo médio de FFT + IFFT e de apply(U, phi), isolados."""
    Uk = so.kinetic_operator()
    sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        so.grid.ifft(so.grid.fft(psi))
    sync()
    t_fft = (time.perf_counter() - t0) / reps
    phi = so.grid.fft(psi)
    sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        cs.apply(Uk, phi)
    sync()
    t_apply = (time.perf_counter() - t0) / reps
    return t_fft, t_apply


def run_case(name, size, fft_kinds, args, emit, sync=_no_sync):
    method, factory = MATERIALS[name]
    kin = factory()
    N = kin.dim
    if fft_kinds == ["cupy"]:
        grids = {"cupy": cs.Grid((size, size), DX, backend="cupy")}
    else:
        grids = {"numpy": cs.Grid((size, size), DX)}
        if "scipy" in fft_kinds:
            grids["scipy"] = ScipyFFTGrid((size, size), DX)
    g0 = grids[fft_kinds[0]]

    # U(k) é montado uma vez e compartilhado por todas as variantes deste caso
    sync()
    t0 = time.perf_counter()
    Uk = kin.propagator(g0.K, DT)
    sync()
    t_setup = time.perf_counter() - t0
    V = gaussian_potential(g0)
    psi0 = initial_state(g0, N)

    for with_pot in (False, True):
        for fft_kind in fft_kinds:
            grid = grids[fft_kind]
            so = cs.SplitOperator(grid, kin, DT, potential=V if with_pot else None)
            so._Uk = Uk                       # cache compartilhado (mesmo H, mesmo dt)
            times, psi = time_steps(so, psi0, args.warmup, args.steps, sync)
            rec = {
                "material": name, "N": N, "metodo": method, "grade": [size, size],
                "potencial": with_pot, "fft": fft_kind,
                "montagem_U_s": t_setup,
                "passo_s": float(times.mean()), "passo_desvio_s": float(times.std()),
                "passo_min_s": float(times.min()),
                "norma_final": cs.observables.norm(grid, psi),
            }
            if args.breakdown:
                rec["fft_ifft_s"], rec["apply_s"] = time_parts(so, psi, args.breakdown, sync)
            emit(rec)
            del so, psi
            gc.collect()
    del Uk, grids, g0, V, psi0, kin
    gc.collect()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--materials", nargs="+", default=list(MATERIALS), choices=list(MATERIALS))
    p.add_argument("--backend", default="numpy", choices=["numpy", "cupy"])
    p.add_argument("--fft", nargs="+", default=["numpy", "scipy"], choices=["numpy", "scipy"],
                   help="FFTs de CPU (ignorado com --backend cupy, que usa o cuFFT)")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--breakdown", type=int, default=10,
                   help="repetições da decomposição FFT/apply (0 desliga)")
    p.add_argument("--out", default=None,
                   help="padrão: results/bench_cpu.json, ou results/bench_gpu.json com --backend cupy")
    p.add_argument("--note", default=None, help="observação livre gravada nos metadados")
    args = p.parse_args(argv)

    sync = _no_sync
    if args.backend == "cupy":
        import cupy as cp
        fft_kinds = ["cupy"]
        sync = cp.cuda.Device().synchronize

        def free_gpu():
            cp.fft.config.get_plan_cache().clear()
            cp.get_default_memory_pool().free_all_blocks()
    else:
        fft_kinds = list(args.fft)
        if "scipy" in fft_kinds and sfft is None:
            print("SciPy não instalado: a linha de base scipy.fft será pulada.")
            fft_kinds.remove("scipy")

        def free_gpu():
            pass
    if args.out is None:
        args.out = os.path.join(ROOT, "results", f"bench_{'gpu' if args.backend == 'cupy' else 'cpu'}.json")

    data = {
        "maquina": machine_info(args.note, args.backend),
        "config": {"dx": DX, "dt": DT, "passos": args.steps, "aquecimento": args.warmup,
                   "repeticoes_decomposicao": args.breakdown,
                   "potencial": f"escalar gaussiano V0={V0}, largura L/8, centrado na origem",
                   "estado_inicial": "pacote gaussiano, largura L/16, k0=(1, 0)",
                   "dtype": "complex128"},
        "resultados": [],
    }

    def emit(rec):
        data["resultados"].append(rec)
        extra = ""
        if "fft_ifft_s" in rec:
            extra = f"  (FFT+IFFT {1e3 * rec['fft_ifft_s']:8.1f} ms, apply {1e3 * rec['apply_s']:8.1f} ms)"
        if "erro" in rec:
            print(f"{rec['material']:>14} N={rec['N']} {rec['grade'][0]:>4}²  erro: {rec['erro']}", flush=True)
        else:
            print(f"{rec['material']:>14} N={rec['N']} {rec['grade'][0]:>4}² "
                  f"{'V' if rec['potencial'] else '-'} fft={rec['fft']:<5} "
                  f"passo {1e3 * rec['passo_s']:9.2f} ± {1e3 * rec['passo_desvio_s']:6.2f} ms{extra}",
                  flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:   # grava a cada caso
            json.dump(data, f, indent=2, ensure_ascii=False)

    print(json.dumps(data["maquina"], indent=2, ensure_ascii=False))
    for size in args.sizes:
        for name in args.materials:
            try:
                run_case(name, size, fft_kinds, args, emit, sync)
            except Exception as exc:   # caso grande demais para a memória disponível
                if not _is_oom(exc):
                    raise
                gc.collect()
                free_gpu()
                emit({"material": name, "N": MATERIALS[name][1]().dim, "metodo": MATERIALS[name][0],
                      "grade": [size, size], "fft": fft_kinds[0],
                      "erro": f"memória insuficiente ({type(exc).__name__})"})
            free_gpu()
    print(f"gravado em {args.out}")


if __name__ == "__main__":
    main()
