r"""
04 — Ordem de convergência do split-operator generalizado.

Espalhamento por um potencial gaussiano V(r) = V0 exp(-r^2/R^2). Erro em t = T
(norma L2 relativa a uma referência com dt = T/2048) em função de dt:
esperado O(dt^2) (Strang). Sem potencial o método é exato para qualquer dt.
"""
import numpy as np

from _common import plt, savefig, save_json, C
import cliffordsplit as cs
from cliffordsplit import materials as mat
from cliffordsplit.observables import norm

grid = cs.Grid((128, 128), 0.5)
X, Y = grid.X
V = 1.2 * np.exp(-((X - 3) ** 2 + Y ** 2) / 8)
T = 6.0
dts = T / np.array([8, 16, 32, 64, 128, 256])

models = [
    ("grafeno (Clifford 2x2)", mat.graphene(), C["s12"], "o"),
    ("dice (cúbica)", mat.dice(), C["s1"], "s"),
    ("spin-3/2 (Sym$^3$)", mat.spin_weyl(1.5, method="spin-rotation"), C["s32"], "^"),
    ("BHZ (Clifford 4x4)", mat.bhz(A=1, B=0.4, M=0.3), C["s2"], "D"),
    ("bicamada (biquadrática)", mat.bilayer_graphene(t_perp=0.4), C["at3"], "v"),
]


def evolve(kin, psi0, dt, pot):
    so = cs.SplitOperator(grid, kin, dt, potential=pot)
    psi = psi0
    for _ in range(int(round(T / dt))):
        psi = so.step(psi)
    return psi


out = {}
fig, ax = plt.subplots(figsize=(5.6, 3.8))
for name, kin, col, mk in models:
    chi = np.zeros(kin.dim)
    chi[0] = 1
    psi0 = cs.wavepackets.gaussian(grid, (-6, 0), 3.0, (1.2, 0.0), chi)
    ref = evolve(kin, psi0, T / 2048, V)
    errs = [np.sqrt(norm(grid, evolve(kin, psi0, dt, V) - ref)) for dt in dts]
    free_ref = evolve(kin, psi0, T, None)            # um único passo = exato
    free = [np.sqrt(norm(grid, evolve(kin, psi0, dt, None) - free_ref)) for dt in dts]
    slope = np.polyfit(np.log(dts[2:]), np.log(errs[2:]), 1)[0]
    out[name] = dict(dt=dts.tolist(), erro=errs, erro_livre=free, inclinacao=float(slope))
    print(f"{name:26s} inclinação = {slope:.3f}   erro livre máx = {max(free):.1e}")
    ax.loglog(dts, errs, mk + "-", color=col, ms=4.5, label=f"{name}: ordem {slope:.2f}")
    ax.loglog(dts, np.maximum(free, 1e-16), mk, color=col, ms=3.5, mfc="none", alpha=0.6)
ax.loglog(dts, 0.5 * errs[0] * (dts / dts[0]) ** 2, "--", color=C["ref"], lw=1, label="$\\propto \\Delta t^2$")
ax.text(dts[-1], 3e-12, r"V = 0: exato para qualquer $\Delta t$ (símbolos vazios)", fontsize=8, color=C["grey"])
from matplotlib.ticker import NullFormatter
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks(dts)
ax.set_xticklabels([f"{d:.3g}" for d in dts])
ax.set_xlabel("$\\Delta t$")
ax.set_ylabel("$\\|\\psi_{\\Delta t}(T) - \\psi_{ref}(T)\\|$")
ax.set_ylim(1e-16, 1)
ax.legend(frameon=False, fontsize=7.5, loc="center right")
savefig(fig, "04_convergencia.png")
save_json(out, "04_convergencia.json")
