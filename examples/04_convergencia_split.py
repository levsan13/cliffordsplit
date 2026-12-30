r"""
04 — Ordem de convergência do split-operator generalizado.

Espalhamento por um potencial gaussiano V(r) = V0 exp(-r^2/R^2). Erro em t = T
(norma L2 relativa a uma referência com dt = T/2048) em função de dt:
esperado O(dt^2) (Strang). Sem potencial o método é exato para qualquer dt.
"""
import numpy as np
from matplotlib.ticker import NullLocator

from _common import plt, savefig, save_json, C, COLUNA, PAPER
import cliffordsplit as cs
from cliffordsplit import materials as mat
from cliffordsplit.observables import norm

plt.rcParams.update(PAPER)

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

fig, ax = plt.subplots(figsize=(COLUNA, 2.36))
for name, kin, col, mk in models:
    r = out[name]
    ax.loglog(dts, r["erro"], mk + "-", color=col, ms=3.2, label=name.replace("2x2", "2×2").replace("4x4", "4×4"))
    ax.loglog(dts, np.maximum(r["erro_livre"], 1e-16), mk, color=col, ms=3, mfc="none", mew=0.6)   # V = 0
ax.loglog(dts, 0.5 * r["erro"][0] * (dts / dts[0]) ** 2, "--", color=C["ref"], label="$\\propto \\Delta t^2$")
ax.text(0.02, 0.96, f"ordem medida: {np.mean([r['inclinacao'] for r in out.values()]):.2f}", transform=ax.transAxes, va="top")
ax.text(0.93 * dts[-1], 4e-13, "$V$ = 0", color=C["grey"])
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xticks(dts)
ax.set_xticklabels([f"{d:.2g}" for d in dts])
ax.set_yticks(10.0 ** np.arange(-15, 1, 3))
ax.set_xlabel("$\\Delta t$")
ax.set_ylabel("$\\|\\psi_{\\Delta t}(T) - \\psi_\\mathrm{ref}(T)\\|$")
ax.set_ylim(1e-16, 1)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.44), labelspacing=0.25)
savefig(fig, "04_convergencia.png")
save_json(out, "04_convergencia.json")
