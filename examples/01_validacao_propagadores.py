"""
01 — Validação e custo dos propagadores de forma fechada.

Para cada material, monta U(k) = exp(-i dt H(k)) numa grade 2D por:
  (a) a forma fechada adequada (Clifford / Sylvester / Sym^{2s} / biquadrática)
  (b) diagonalização em lote (np.linalg.eigh) — referência
e mede o erro máximo |U_a - U_b|, o desvio de unitariedade e o tempo (uma thread, melhor de três).
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"          # tempos medidos com uma thread; precisa vir antes do numpy

import numpy as np

from _common import plt, savefig, save_json, Timer, C, maquina
import cliffordsplit as cs
from cliffordsplit import materials as mat

N = 512
grid = cs.Grid((N, N), 0.4)
dt = 0.5


def unit_err(U):
    Ud = np.conj(np.swapaxes(U, 0, 1))
    UU = cs.matmul(Ud, U)
    for i in range(U.shape[0]):
        UU[i, i] -= 1
    return float(np.max(np.abs(UU)))


def bench(kin_fast, kin_ref, label, repeat=3):
    best_f, best_r = np.inf, np.inf
    for _ in range(repeat):
        with Timer() as tf:
            Uf = kin_fast.propagator(grid.K, dt)
        with Timer() as tr:
            Ur = kin_ref.propagator(grid.K, dt)
        best_f, best_r = min(best_f, tf.dt), min(best_r, tr.dt)
    return dict(material=label, N=int(Uf.shape[0]), metodo=kin_fast.prop.name if hasattr(kin_fast, "prop") else kin_fast.method,
                erro_max=float(np.max(np.abs(Uf - Ur))), unitariedade=unit_err(Uf),
                t_forma_fechada=best_f, t_eigh=best_r, aceleracao=best_r / best_f)


rows = []
cases = [
    ("grafeno (Pauli)", mat.graphene(mass=0.1), mat.graphene(mass=0.1, method="eigh")),
    ("grafeno via Sym¹ (rotor)", mat.graphene(mass=0.1, method="spin-rotation"), mat.graphene(mass=0.1, method="eigh")),
    ("alpha-T3, alpha=0.5", mat.alpha_t3(0.5), mat.alpha_t3(0.5, method="eigh")),
    ("dice / spin-1", mat.dice(), mat.dice(method="eigh")),
    ("spin-3/2 (Sylvester)", mat.spin_weyl(1.5, mass=0.1), mat.spin_weyl(1.5, mass=0.1, method="eigh")),
    ("spin-3/2 (Sym³ do rotor)", mat.spin_weyl(1.5, mass=0.1, method="spin-rotation"), mat.spin_weyl(1.5, mass=0.1, method="eigh")),
    ("spin-2 (Sylvester)", mat.spin_weyl(2, mass=0.1), mat.spin_weyl(2, mass=0.1, method="eigh")),
    ("spin-2 (Sym⁴ do rotor)", mat.spin_weyl(2, mass=0.1, method="spin-rotation"), mat.spin_weyl(2, mass=0.1, method="eigh")),
    ("BHZ 4x4 (Clifford)", mat.bhz(A=1, B=0.3, D=0.1, M=0.2), mat.bhz(A=1, B=0.3, D=0.1, M=0.2, method="eigh")),
    ("Luttinger 2D (quadrupolos)", mat.luttinger_2d(), mat.luttinger_2d(method="eigh")),
    ("bicamada (biquadrática)", mat.bilayer_graphene(U=0.2), mat.bilayer_graphene(U=0.2, method="eigh")),
]
for label, fast, ref in cases:
    r = bench(fast, ref, label)
    rows.append(r)
    print(f"{label:30s} N={r['N']}  erro={r['erro_max']:.1e}  unit={r['unitariedade']:.1e}  "
          f"t_fechada={1e3*r['t_forma_fechada']:7.1f} ms  t_eigh={1e3*r['t_eigh']:7.1f} ms  x{r['aceleracao']:.1f}")

save_json(dict(grade=[N, N], dx=0.4, dt=dt, maquina=maquina(), casos=rows), "01_validacao.json")

# tabela markdown
with open(cs.__file__.replace("cliffordsplit\\__init__.py", "results\\01_validacao.md").replace("cliffordsplit/__init__.py", "results/01_validacao.md"), "w", encoding="utf-8") as f:
    f.write(f"Grade {N}x{N}, dt = {dt}, uma thread, {maquina()['cpu']}\n\n| material | N | erro máx. vs eigh | desvio unitário | forma fechada (ms) | eigh (ms) | aceleração |\n|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['material']} | {r['N']} | {r['erro_max']:.1e} | {r['unitariedade']:.1e} | {1e3*r['t_forma_fechada']:.0f} | {1e3*r['t_eigh']:.0f} | {r['aceleracao']:.1f}x |\n")

# figura: tempos
fig, ax = plt.subplots(figsize=(7.2, 3.6))
y = np.arange(len(rows))
ax.barh(y + 0.2, [1e3 * r["t_eigh"] for r in rows], 0.4, color=C["grey"], label="diagonalização (eigh)")
ax.barh(y - 0.2, [1e3 * r["t_forma_fechada"] for r in rows], 0.4, color=C["s12"], label="forma fechada")
ax.set_yticks(y)
ax.set_yticklabels([r["material"] for r in rows])
ax.invert_yaxis()
ax.set_xlabel(f"tempo para montar U(k) numa grade {N}×{N} (ms)")
ax.legend(loc="lower right", frameon=False)
ax.grid(axis="y", alpha=0)
savefig(fig, "01_custo_propagadores.png")
