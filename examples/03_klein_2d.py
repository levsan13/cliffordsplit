r"""
03b — Visualização 2D do tunelamento de Klein (E = V0/2, incidência a 30 graus):
grafeno (pseudospin 1/2) x dice (pseudospin 1) x spin-3/2.
"""
import numpy as np

from _common import plt, savefig, save_json, C
import cliffordsplit as cs
from cliffordsplit import materials as mat
from cliffordsplit.observables import density, probability_in

E0, V0, D = 1.0, 2.0, 8.0
grid = cs.Grid((768, 384), 0.5, center=(0.25, 0.0))   # interfaces entre pontos (ver 03_klein_1d.py)
X, Y = grid.X
V = np.where((X > 0) & (X < D), V0, 0.0)
ang = np.deg2rad(30)
k0 = (E0 * np.cos(ang), E0 * np.sin(ang))
r0 = (-70.0, -40.0)
sigma = 15.0
dt, T = 0.1, 130.0
n = int(round(T / dt))
snap = [0, n // 2, n]

models = [
    ("grafeno (1/2)", mat.graphene(), C["s12"]),
    ("dice (1)", mat.dice(), C["s1"]),
    ("spin-3/2", mat.spin_weyl(1.5, v=2.0 / 3.0), C["s32"]),
]

rows, frames = [], {}
for name, kin, col in models:
    psi = cs.wavepackets.band_packet(grid, kin, r0, sigma, k0, kin.dim - 1)
    so = cs.SplitOperator(grid, kin, dt, potential=V)
    frames[name] = {0: density(psi)}
    for i in range(1, n + 1):
        psi = so.step(psi)
        if i in snap:
            frames[name][i] = density(psi)
    Tp = probability_in(grid, psi, X > D)
    Rp = probability_in(grid, psi, X < 0)
    rows.append(dict(material=name, T=Tp, R=Rp))
    print(f"{name:14s} T = {Tp:.4f}  R = {Rp:.4f}", flush=True)

save_json(rows, "03_klein_2d.json")

fig, axs = plt.subplots(len(models), len(snap), figsize=(9.0, 2.15 * len(models)), sharex=True, sharey=True)
ext = grid.extent
for r, (name, kin, col) in enumerate(models):
    vmax = frames[name][0].max()
    for c, i in enumerate(snap):
        ax = axs[r, c]
        ax.imshow(frames[name][i].T, origin="lower", extent=ext, cmap="magma", vmax=vmax * (0.6 if c else 1.0),
                  aspect="equal", interpolation="bilinear")
        ax.axvspan(0, D, color="white", alpha=0.18, lw=0)
        ax.set_xlim(-130, 130)
        ax.set_ylim(-96, 96)
        ax.grid(False)
        if r == 0:
            ax.set_title(f"t = {i * dt:.0f}")
        if c == 0:
            ax.set_ylabel(f"{name}\n$y$")
        if r == len(models) - 1:
            ax.set_xlabel("$x$")
        if c == len(snap) - 1:
            ax.text(0.97, 0.05, f"T={rows[r]['T']:.2f}", transform=ax.transAxes, ha="right", color="w", fontsize=8.5)
fig.suptitle("Densidade $|\\psi|^2$: barreira $0<x<D$ (faixa clara), $E=V_0/2$, incidência 30°", y=1.0, fontsize=10)
fig.tight_layout()
savefig(fig, "03b_klein_2d.png")
